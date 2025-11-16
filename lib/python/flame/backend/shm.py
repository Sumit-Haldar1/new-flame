import asyncio
import logging
import socket
import os
import time
import struct
import threading
from typing import Union, Optional, Dict, List
from multiprocessing import shared_memory
from datetime import datetime
from shared_memory_dict import SharedMemoryDict
import warnings

from flame.backend.abstract import AbstractBackend
from flame.channel import Channel
from flame.common.constants import EMPTY_PAYLOAD, CommType
from flame.common.util import background_thread_loop, run_async
from flame.proto import backend_msg_pb2 as msg_pb2

logger = logging.getLogger(__name__)

logger.setLevel(logging.DEBUG)


# Optional: have shared_memory_dict use a multiprocessing.Lock on writes
os.environ["SHARED_MEMORY_USE_LOCK"] = "1"

# Larger dict size to reduce fragmentation/errors with many peers/long values
SHM_DICT_SIZE = 4096


def _ns_key(channel_name: str, writer_id: str, reader_id: str) -> str:
    """Namespaced SHM buffer key to avoid cross-channel collisions."""
    return f"{channel_name}:{writer_id}->{reader_id}"


class LIFLSharedMemoryBackend(AbstractBackend):
    """SharedMemory backend using TCP for signaling (no eBPF)."""

    def __init__(self):
        self._initialized = False
        self._loop: Optional[asyncio.EventLoop] = None

        # identity / topology
        self._id: Optional[str] = None
        self._job_id: Optional[str] = None
        self._channels: Dict[str, Channel] = {}
        self._broker: Optional[str] = None

        # tasks/cleanup
        self.tx_tasks: Dict[str, List[asyncio.Task]] = {}
        self._cleanup_ready: Dict[str, bool] = {}
        self._handle_task: Optional[asyncio.Task] = None
        self._join_tasks: Dict[str, asyncio.Task] = {}
        self._stop = False   # backend-wide stop (only if we ever want to shut down everything)

        # TCP listener (for protobuf Data frames)
        self.listen_ip = os.environ.get("LIFL_TCP_IP", "127.0.0.1")
        self.listen_port = int(os.environ.get("LIFL_TCP_PORT", "0"))  # 0 = auto-pick
        self.advertise_ip = os.environ.get("LIFL_ADVERTISE_IP", self.listen_ip)

        self._tcp_server_sock: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._closing = False

        # Cached peer sockets: end_id -> socket
        self._tcp_peers: Dict[str, socket.socket] = {}
        self._tcp_peers_lock = threading.Lock()

        if self._initialized:
            return

        with background_thread_loop() as loop:
            self._loop = loop

        async def _setup_rx_queue():
            self._rx_queue = asyncio.Queue()

        _, _ = run_async(_setup_rx_queue(), self._loop)
        self._initialized = True

    # ----------------------------
    # Helpers
    # ----------------------------
    def _dict_name(self, channel: Channel, role: str) -> str:
        """Namespace SharedMemoryDict by job_id to avoid ghost endpoints."""
        # self._job_id is set in configure()
        return f"{self._job_id}:{channel.name()}-{role}"

    # ----------------------------
    # AbstractBackend interface
    # ----------------------------
    def configure(self, broker: str, job_id: str, task_id: str):
        """Configure the backend and start TCP listener."""
        self._broker = broker
        self._job_id = job_id
        self._id = task_id

        self._setup_tcp()

        async def _create_handle_data_task():
            self._handle_task = asyncio.create_task(
                self._handle_data(), name="lifl_shm_handle_data"
            )

        _, success = run_async(_create_handle_data_task(), self._loop)
        if not success:
            raise SystemError("_create_handle_data_task failure")

        logger.debug("Configuration of the TCP+SHM backend is completed.")

    def loop(self):
        return self._loop

    def uid(self):
        return self._id

    def join(self, channel) -> None:
        """Advertise myself & poll for peers via SharedMemoryDict."""
        my_dict_name = self._dict_name(channel, channel.my_role())
        shm_ends = SharedMemoryDict(name=my_dict_name, size=SHM_DICT_SIZE)
        try:
            shm_ends[self._id] = f"{self.advertise_ip}:{self.listen_port}"
            logger.debug(f"{len(shm_ends)} {my_dict_name} shm ends: {shm_ends}")
        finally:
            try:
                shm_ends.shm.close()
            except Exception:
                pass

        async def _join_inner():
            peer_shm_name = self._dict_name(channel, channel.other_role())
            while not self._closing and not self._stop:
                await asyncio.sleep(0.5)
                peer_shm_ends = SharedMemoryDict(name=peer_shm_name, size=SHM_DICT_SIZE)
                try:
                    logger.debug(
                        f"{len(peer_shm_ends)} peer shm ends [{peer_shm_name}]: {peer_shm_ends}"
                    )
                    for peer_end_id in list(peer_shm_ends.keys()):
                        if not channel.has(peer_end_id):
                            print("New shm end detected:", peer_end_id)
                            await channel.add(peer_end_id)
                finally:
                    try:
                        peer_shm_ends.shm.close()
                    except Exception:
                        pass

        async def _create_join_inner_task():
            self._join_tasks[channel.name()] = asyncio.create_task(
                _join_inner(), name=f"lifl_shm_join_{channel.name()}"
            )

        _, success = run_async(_create_join_inner_task(), self._loop)
        if not success:
            raise SystemError("_create_join_inner_task failure")

    def leave(self, channel) -> None:
        """Leave a given channel and clean up local SHM & TCP sockets for that channel."""
        logger.info("Clean up shared memory buffers and TCP sockets for channel %s", channel.name())

        # cancel join watcher for this channel
        jt = self._join_tasks.pop(channel.name(), None)
        if jt:
            try:
                jt.cancel()
            except Exception:
                pass

        # wake TX tasks so their loops break
        _, _ = run_async(self._wake_tx_tasks(channel), self._loop)

        # Remove myself from my-role dict; unlink dict if empty
        try:
            my_dict_name = self._dict_name(channel, channel.my_role())
            shm_ends = SharedMemoryDict(name=my_dict_name, size=SHM_DICT_SIZE)
            try:
                if self._id in shm_ends:
                    del shm_ends[self._id]
                if len(shm_ends) == 0:
                    shm_ends.shm.close()
                    shm_ends.shm.unlink()
                else:
                    shm_ends.shm.close()
            finally:
                try:
                    shm_ends.shm.close()
                except Exception:
                    pass
        except Exception:
            pass

        # Close the other-role dict handle (do not unlink)
        try:
            other_name = self._dict_name(channel, channel.other_role())
            other_ends = SharedMemoryDict(name=other_name, size=SHM_DICT_SIZE)
            try:
                other_ends.shm.close()
            except Exception:
                pass
        except Exception:
            pass

        # NOTE: we intentionally do NOT unlink any per-message/per-link SHM
        # segments here, because they may still be in use by the peer.
        # The SHM segments are reused by the writer and can be cleaned at process exit.

    def create_tx_task(self, channel_name: str, end_id: str, comm_type=CommType.UNICAST) -> bool:
        if channel_name not in self._channels or (
            not self._channels[channel_name].has(end_id)
            and comm_type != CommType.BROADCAST
        ):
            return False

        channel = self._channels[channel_name]
        coro = self._tx_task(channel, end_id, comm_type)
        task = asyncio.create_task(coro)
        if channel_name not in self.tx_tasks:
            self.tx_tasks[channel_name] = []
        self.tx_tasks[channel_name].append(task)
        return True

    def attach_channel(self, channel) -> None:
        self._channels[channel.name()] = channel

    # ----------------------------
    # TCP signaling plumbing
    # ----------------------------
    def _setup_tcp(self):
        """Start a simple TCP server to receive protobuf Data frames."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.listen_ip, self.listen_port))  # 0 -> kernel assigns a free port
        self.listen_port = srv.getsockname()[1]
        srv.listen(128)
        self._tcp_server_sock = srv
        logger.info(f"LIFL TCP listening on {self.listen_ip}:{self.listen_port}")

        self._accept_thread = threading.Thread(target=self._tcp_accept_loop, daemon=True)
        self._accept_thread.start()

    def _tcp_accept_loop(self):
        """Accept connections and spawn readers."""
        while not self._closing:
            try:
                conn, addr = self._tcp_server_sock.accept()
            except OSError:
                # Socket closed while leaving
                break
            except Exception as e:
                if not self._closing:
                    logger.warning(f"accept failed: {e}")
                    time.sleep(0.1)
                continue
            th = threading.Thread(target=self._tcp_reader, args=(conn, addr), daemon=True)
            th.start()

    def _tcp_reader(self, conn: socket.socket, addr):
        """Read messages: [uint32 little-endian length][protobuf Data bytes]."""
        with conn:
            while not self._closing:
                hdr = self._recv_exact(conn, 4)
                if not hdr:
                    return
                (nbytes,) = struct.unpack("<I", hdr)
                payload = self._recv_exact(conn, nbytes)
                if not payload:
                    return
                try:
                    msg = msg_pb2.Data.FromString(payload)
                except Exception as e:
                    logger.warning(f"protobuf parse error from {addr}: {e}")
                    continue

                # Enqueue for async handling
                _, _ = run_async(self._rx_queue.put(msg), self._loop)

    def _recv_exact(self, conn: socket.socket, n: int) -> bytes:
        """Receive exactly n bytes or return b'' if EOF."""
        buf = bytearray()
        while len(buf) < n:
            try:
                chunk = conn.recv(n - len(buf))
            except Exception:
                return b""
            if not chunk:
                return b""
            buf += chunk
        return bytes(buf)

    def _get_or_connect_peer(self, other: str, ch_name: str) -> socket.socket:
        """Resolve other end_id -> ip:port from peer SHM dict and cache a TCP socket."""
        with self._tcp_peers_lock:
            if other in self._tcp_peers:
                return self._tcp_peers[other]

        channel = self._channels[ch_name]
        peer_dict_name = self._dict_name(channel, channel.other_role())

        last_exc = None
        for _ in range(6):  # ~3s total (6 * 0.5s)
            try:
                peer_shm = SharedMemoryDict(name=peer_dict_name, size=SHM_DICT_SIZE)
                try:
                    if other not in peer_shm:
                        raise KeyError(f"peer {other} not found in {peer_dict_name}")
                    hostport = peer_shm[other]
                finally:
                    try:
                        peer_shm.shm.close()
                    except Exception:
                        pass

                host, port = hostport.split(":")
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.connect((host, int(port)))

                with self._tcp_peers_lock:
                    self._tcp_peers[other] = sock
                return sock
            except Exception as e:
                last_exc = e
                time.sleep(0.5)

        raise RuntimeError(f"peer connect failed for {other} on {peer_dict_name}: {last_exc}")

    # ----------------------------
    # TX tasks
    # ----------------------------
    async def _tx_task(self, channel, end_id, comm_type: CommType):
        if comm_type == CommType.BROADCAST:
            await self._broadcast_task(channel)
        else:
            await self._unicast_task(channel, end_id)
        logger.debug("_tx_task is done")

    async def _broadcast_task(self, channel):
        txq = channel.broadcast_q()
        while True:
            data = await txq.get()
            if data == EMPTY_PAYLOAD:
                txq.task_done()
                logger.debug("broadcast task got an empty msg from queue")
                break

            end_ids = list(channel._ends.keys())
            logger.debug(f"end ids for {channel.name()} bcast = {end_ids}")
            for end_id in end_ids:
                try:
                    self.send_data(end_id, channel.name(), data)
                except Exception as ex:
                    ex_name = type(ex).__name__
                    logger.debug(f"An exception of type {ex_name} occurred")
                    await self._cleanup_end(end_id)

            txq.task_done()
        logger.debug(f"broadcast task for {channel.name()} terminated")

    async def _unicast_task(self, channel, end_id):
        txq = channel.get_txq(end_id)
        while True:
            data = await txq.get()
            if data == EMPTY_PAYLOAD:
                txq.task_done()
                logger.debug("unicast task got an empty msg from queue")
                break

            try:
                self.send_data(end_id, channel.name(), data)
            except Exception as ex:
                ex_name = type(ex).__name__
                logger.debug(f"An exception of type {ex_name} occurred: {ex}")
                await self._cleanup_end(end_id)

            txq.task_done()
        logger.debug(f"unicast task for {end_id} terminated")

    async def _wake_tx_tasks(self, channel: Channel):
        """Push EMPTY_PAYLOAD to all TX queues so loops break cleanly for this channel."""
        try:
            await channel.broadcast_q().put(EMPTY_PAYLOAD)
        except Exception:
            pass
        for end_id in list(channel._ends.keys()):
            try:
                q = channel.get_txq(end_id)
                if q:
                    await q.put(EMPTY_PAYLOAD)
            except Exception:
                pass

    # ----------------------------
    # Data path: SHM + TCP signaling
    # ----------------------------
    def send_data(self, other: str, ch_name: str, data: bytes) -> None:
        """
        Write bytes to SHM buffer '{ch}:{self._id}->{other}' and send
        a tiny protobuf over TCP with ONLY metadata (no payload).
        seqno = len(data).
        """
        # Write payload into SHM buffer namespaced by channel
        self.set_data(data, other, ch_name)

        # Send only metadata via protobuf; seqno carries byte length
        msg = msg_pb2.Data(
            end_id=self._id,          # writer id; receiver reads from '{ch}:{writer}->{reader}'
            channel_name=ch_name,
            payload=b"",              # signal only, no payload bytes
            seqno=len(data),
            eom=True,
        )

        blob = msg.SerializeToString()
        frame = struct.pack("<I", len(blob)) + blob

        sock = self._get_or_connect_peer(other, ch_name)
        try:
            sock.sendall(frame)
        except Exception as ex:
            logger.debug(f"send failed to {other}: {ex}; resetting socket")
            with self._tcp_peers_lock:
                try:
                    self._tcp_peers[other].close()
                except Exception:
                    pass
                self._tcp_peers.pop(other, None)
            # one retry
            sock = self._get_or_connect_peer(other, ch_name)
            sock.sendall(frame)

    def get_data(self, other: str, ch_name: str, msg_size: int) -> Union[bytes, None]:
        """Read bytes from SHM buffer '{ch}:{other}->{self._id}'."""
        key = _ns_key(ch_name, other, self._id)
        try:
            shm = shared_memory.SharedMemory(name=key)
        except FileNotFoundError:
            # If SHM segment vanished (e.g., race or cleanup), log and return empty
            logger.warning(f"SHM segment not found for key {key}; returning empty payload")
            return b""
        except Exception as e:
            logger.warning(f"SHM open error for key {key}: {e}; returning empty payload")
            return b""

        try:
            return bytes(shm.buf[:msg_size])
        finally:
            try:
                shm.close()
            except Exception:
                pass
            # DO NOT unlink here; writer owns the segment lifetime (so re-use works).

    def set_data(self, data: bytes, other: str, ch_name: str) -> None:
        """Write bytes to SHM buffer '{ch}:{self._id}->{other}', resizing if needed."""
        key = _ns_key(ch_name, self._id, other)
        need = len(data)
        shm = None
        try:
            # Try open existing
            shm = shared_memory.SharedMemory(name=key)
            if shm.size < need:
                # Recreate larger
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    tmp = shared_memory.SharedMemory(name=key)
                    tmp.close()
                    tmp.unlink()
                except Exception:
                    pass
                shm = shared_memory.SharedMemory(name=key, create=True, size=need)
        except FileNotFoundError:
            shm = shared_memory.SharedMemory(name=key, create=True, size=max(need, 1))
        except Exception:
            # Best-effort recreate
            try:
                if shm:
                    shm.close()
            except Exception:
                pass
            try:
                tmp = shared_memory.SharedMemory(name=key)
                tmp.close()
                tmp.unlink()
            except Exception:
                pass
            shm = shared_memory.SharedMemory(name=key, create=True, size=max(need, 1))

        try:
            if need:
                shm.buf[:need] = data
        finally:
            try:
                shm.close()
            except Exception:
                pass

    async def _handle_data(self) -> None:
        """Consume protobuf 'Data' messages and deliver SHM payload to channel rxq."""
        logger.debug("Starting _handle_data loop")
        while not self._closing and not self._stop:
            msg = await self._rx_queue.get()
            if msg is None:  # sentinel to stop (not used right now)
                break

            # Ignore self-loop
            if msg.end_id == self._id:
                logger.debug("message sent to self; do nothing")
                continue

            ch_name = msg.channel_name
            if ch_name in self._channels:
                channel = self._channels[ch_name]
                try:
                    await self.handle(msg, channel)
                except Exception as e:
                    # Never let an exception kill the RX loop silently
                    logger.error(f"Error handling message on channel {ch_name}: {e}", exc_info=True)

    async def set_cleanup_ready_async(self, end_id: str) -> None:
        """Placeholder for cleanup-ready signaling."""
        pass

    def set_cleanup_ready(self, end_id: str) -> None:
        """Placeholder for cleanup-ready signaling."""
        pass

    async def _cleanup_end(self, end_id: str):
        """Clean up resources in the backend related to end_id."""
        logger.debug(f"SHM cleanup start for end_id={end_id}")

        # 1) Close and drop cached TCP socket
        with self._tcp_peers_lock:
            s = self._tcp_peers.pop(end_id, None)
            if s:
                try:
                    s.close()
                except Exception:
                    pass

        # 2) Remove end_id from all channels (mirror p2p behavior)
        for ch_name, channel in list(self._channels.items()):
            if channel.has(end_id):
                try:
                    logger.debug(f"SHM: removing end_id={end_id} from channel={ch_name}")
                    await channel.remove(end_id)
                except Exception as e:
                    logger.warning(
                        f"SHM: failed to remove end_id={end_id} from channel={ch_name}: {e}"
                    )

        logger.debug(f"SHM cleanup done for end_id={end_id}")

    async def handle(self, msg: msg_pb2.Data, channel: Channel) -> None:
        """Fetch SHM payload and push to the channel's rxq."""
        payload = self.get_data(msg.end_id, msg.channel_name, msg.seqno)
        timestamp = datetime.now()

        rxq = channel.get_rxq(msg.end_id)
        if rxq is None:
            logger.debug(f"rxq not found for {msg.end_id}; adding end")
            await channel.add(msg.end_id)
            rxq = channel.get_rxq(msg.end_id)

        await rxq.put((payload, timestamp))


# Ignore noisy resource_tracker warnings (we explicitly manage our SHM)
warnings.filterwarnings("ignore", message="resource_tracker")
