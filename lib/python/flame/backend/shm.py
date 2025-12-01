# Copyright 2024 Cisco Systems, Inc. and its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
"""LIFL's Shared Memory Backend (TCP-signaled, no eBPF)."""

import asyncio
import logging
import socket
import os
import sys
import time
import struct
import threading
from typing import Union, Optional, Dict, List
from multiprocessing import shared_memory
from datetime import datetime

from shared_memory_dict import SharedMemoryDict

from flame.backend.abstract import AbstractBackend
from flame.channel import Channel
from flame.common.constants import EMPTY_PAYLOAD, CommType
from flame.common.util import background_thread_loop, run_async
from flame.proto import backend_msg_pb2 as msg_pb2

logger = logging.getLogger(__name__)

# Use multiprocessing.Lock inside shared_memory_dict writes
os.environ["SHARED_MEMORY_USE_LOCK"] = "1"

# Size for SharedMemoryDict that tracks endpoints per channel/role
SHM_DICT_SIZE = 1024


class LIFLSharedMemoryBackend(AbstractBackend):
    """SharedMemory backend using TCP for signaling (no eBPF)."""

    def __init__(self):
        """Initialize an instance."""
        self._instance = None
        self._initialized = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # identity / topology
        self._id: Optional[str] = None
        self._job_id: Optional[str] = None
        self._channels: Dict[str, Channel] = {}
        self._broker: Optional[str] = None

        # task bookkeeping
        self.tx_tasks: Dict[str, List[asyncio.Task]] = {}
        self._cleanup_ready: Dict[str, bool] = {}

        # shared-memory buffer bookkeeping
        # key: f"{self_id}-{other_id}" -> bool
        self._is_shm_buf_created: Dict[str, bool] = {}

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

        # Create background asyncio loop for backend
        with background_thread_loop() as loop:
            self._loop = loop

        async def _setup_rx_queue():
            self._rx_queue = asyncio.Queue()

        _, _ = run_async(_setup_rx_queue(), self._loop)

        self._initialized = True

    # --------------------------------------------------------------------------
    # AbstractBackend interface
    # --------------------------------------------------------------------------
    def configure(self, broker: str, job_id: str, task_id: str):
        """Configure the backend and start TCP listener."""
        self._broker = broker
        self._job_id = job_id
        self._id = task_id

        self._setup_tcp()

        async def _create_handle_data_task():
            _ = asyncio.create_task(self._handle_data(), name="lifl_shm_handle_data")

        _, success = run_async(_create_handle_data_task(), self._loop)
        if not success:
            raise SystemError("_create_handle_data_task failure")

        logger.debug("Configuration of the TCP+SHM backend is completed.")

    def loop(self):
        """Return loop instance of asyncio."""
        return self._loop

    def uid(self):
        """Return backend id."""
        return self._id

    # --------------------------------------------------------------------------
    # Channel join/leave
    # --------------------------------------------------------------------------
    def join(self, channel: Channel) -> None:
        """Join a channel and advertise our TCP endpoint in SharedMemoryDict."""
        my_name = f"{channel.name()}-{channel.my_role()}"
        shm_ends = SharedMemoryDict(name=my_name, size=SHM_DICT_SIZE)
        try:
            # store ip:port as value (keys are end_ids)
            shm_ends[self._id] = f"{self.advertise_ip}:{self.listen_port}"
            logger.debug(f"{len(shm_ends)} {my_name} shm ends: {shm_ends}")
        finally:
            try:
                shm_ends.shm.close()
            except Exception:
                pass

        async def _join_inner():
            """Poll other-role dict and add any new peers to the channel."""
            peer_name = f"{channel.name()}-{channel.other_role()}"
            while not self._closing:
                await asyncio.sleep(0.5)

                try:
                    peer_shm_ends = SharedMemoryDict(name=peer_name, size=SHM_DICT_SIZE)
                except FileNotFoundError:
                    # other role has not joined yet
                    logger.debug(f"peer shm dict {peer_name} not found yet")
                    continue
                except Exception as e:
                    logger.warning(f"error opening peer shm dict {peer_name}: {e}")
                    continue

                try:
                    logger.debug(
                        f"{len(peer_shm_ends)} peer shm ends [{peer_name}]: {peer_shm_ends}"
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
            _ = asyncio.create_task(
                _join_inner(), name=f"lifl_shm_join_{channel.name()}"
            )

        _, success = run_async(_create_join_inner_task(), self._loop)
        if not success:
            raise SystemError("_create_join_inner_task failure")

    def leave(self, channel: Channel) -> None:
        """Leave a given channel.

        Mirrors the original eBPF backend behavior as much as possible.
        """
        logger.info("Clean up shared memory buffers for channel %s.", channel.name())

        # Clean up per-end SHM buffers
        for end in channel.all_ends():
            try:
                shm_buf = shared_memory.SharedMemory(name=end)
                shm_buf.close()
                if end == self._id:
                    shm_buf.unlink()
            except Exception:
                pass

        # Remove ourselves from my-role dict
        try:
            my_name = f"{channel.name()}-{channel.my_role()}"
            shm_ends = SharedMemoryDict(name=my_name, size=SHM_DICT_SIZE)
            try:
                if self._id in shm_ends:
                    del shm_ends[self._id]
                if len(shm_ends) == 0:
                    shm_ends.shm.close()
                    shm_ends.shm.unlink()
            finally:
                try:
                    shm_ends.shm.close()
                except Exception:
                    pass
        except Exception:
            pass

        # Close other-role dict handle
        try:
            other_name = f"{channel.name()}-{channel.other_role()}"
            other_ends = SharedMemoryDict(name=other_name, size=SHM_DICT_SIZE)
            try:
                other_ends.shm.close()
            except Exception:
                pass
        except Exception:
            pass

    # --------------------------------------------------------------------------
    # TX task creation
    # --------------------------------------------------------------------------
    def create_tx_task(
        self, channel_name: str, end_id: str, comm_type=CommType.UNICAST
    ) -> bool:
        """Create asyncio task for transmission.

        IMPORTANT: create_tx_task is called from inside the backend loop thread
        (via Channel._setup()), so we can safely use asyncio.create_task here.
        """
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

    def attach_channel(self, channel: Channel) -> None:
        """Attach a channel to backend."""
        self._channels[channel.name()] = channel

    # --------------------------------------------------------------------------
    # TCP plumbing (instead of sockmap/eBPF)
    # --------------------------------------------------------------------------
    def _setup_tcp(self):
        """Start a simple TCP server to receive protobuf Data frames."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind((self.listen_ip, self.listen_port))
        except socket.error as msg:
            logger.error(
                "Failed to bind TCP socket. Error: %s", msg
            )
            sys.exit(1)

        self.listen_port = srv.getsockname()[1]
        srv.listen(128)
        self._tcp_server_sock = srv

        logger.info(f"LIFL TCP listening on {self.listen_ip}:{self.listen_port}")

        self._accept_thread = threading.Thread(
            target=self._tcp_accept_loop, daemon=True
        )
        self._accept_thread.start()

    def _tcp_accept_loop(self):
        """Accept connections and spawn per-connection reader threads."""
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

            th = threading.Thread(
                target=self._tcp_reader, args=(conn, addr), daemon=True
            )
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

                # Enqueue for async handling on backend loop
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
        """Resolve other end_id -> ip:port from SHM dict and cache a TCP socket."""
        with self._tcp_peers_lock:
            if other in self._tcp_peers:
                return self._tcp_peers[other]

        # peer SHM dict uses "channel-other_role" naming
        # values are "ip:port"
        # We don't need role here; any channel's dict will give us host:port for that end.
        # Use the same dict as join() uses.
        chan = self._channels[ch_name]
        peer_dict_name = f"{chan.name()}-{chan.other_role()}"

        last_exc = None
        for _ in range(6):  # ~3 seconds total
            try:
                shm_ends = SharedMemoryDict(name=peer_dict_name, size=SHM_DICT_SIZE)
                try:
                    if other not in shm_ends:
                        raise KeyError(f"peer {other} not found in {peer_dict_name}")
                    hostport = shm_ends[other]
                finally:
                    try:
                        shm_ends.shm.close()
                    except Exception:
                        pass

                host, port_str = hostport.split(":")
                port = int(port_str)

                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.connect((host, port))

                with self._tcp_peers_lock:
                    self._tcp_peers[other] = sock
                return sock
            except Exception as e:
                last_exc = e
                time.sleep(0.5)

        raise RuntimeError(f"peer connect failed for {other} on {peer_dict_name}: {last_exc}")

    # --------------------------------------------------------------------------
    # TX tasks
    # --------------------------------------------------------------------------
    async def _tx_task(self, channel: Channel, end_id: str, comm_type: CommType):
        """Main TX dispatcher for a channel/end."""
        if comm_type == CommType.BROADCAST:
            await self._broadcast_task(channel)
        else:
            await self._unicast_task(channel, end_id)

        logger.debug("_tx_task is done")

    async def _broadcast_task(self, channel: Channel):
        """Broadcast messages as a collection of unicasts."""
        txq = channel.broadcast_q()
        loop = asyncio.get_running_loop()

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
                    logger.debug(
                        f"broadcast sending to {end_id} on {channel.name()} ({len(data)} bytes)"
                    )
                    # Offload blocking send_data to a thread
                    await loop.run_in_executor(
                        None, self.send_data, end_id, channel.name(), data
                    )
                except Exception as ex:
                    ex_name = type(ex).__name__
                    logger.debug(f"An exception of type {ex_name} occurred: {ex}")
                    await self._cleanup_end(end_id)

            txq.task_done()

        logger.debug(f"broadcast task for {channel.name()} terminated")

    async def _unicast_task(self, channel: Channel, end_id: str):
        """Unicast TX loop for a single peer."""
        txq = channel.get_txq(end_id)
        loop = asyncio.get_running_loop()

        while True:
            data = await txq.get()
            if data == EMPTY_PAYLOAD:
                txq.task_done()
                logger.debug("unicast task got an empty msg from queue")
                break

            try:
                logger.debug(
                    f"unicast sending to {end_id} on {channel.name()} ({len(data)} bytes)"
                )
                # Offload blocking send_data to a thread
                await loop.run_in_executor(
                    None, self.send_data, end_id, channel.name(), data
                )
            except Exception as ex:
                ex_name = type(ex).__name__
                logger.debug(f"An exception of type {ex_name} occurred: {ex}")
                await self._cleanup_end(end_id)

            txq.task_done()

        logger.debug(f"unicast task for {end_id} terminated")

    async def _wake_tx_tasks(self, channel: Channel):
        """Push EMPTY_PAYLOAD to all TX queues so loops break cleanly."""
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

    # --------------------------------------------------------------------------
    # Data path: SHM + TCP signaling
    # --------------------------------------------------------------------------
    def send_data(self, other: str, ch_name: str, data: bytes) -> None:
        """Send data reference to an end: write to SHM, send tiny protobuf via TCP."""
        msg = self._generate_data_message(ch_name, other, data)

        sock = self._get_or_connect_peer(other, ch_name)

        blob = msg.SerializeToString()
        frame = struct.pack("<I", len(blob)) + blob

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

    def _generate_data_message(self, ch_name: str, other: str, data: bytes) -> msg_pb2.Data:
        """Write data into SHM and build a Data protobuf with metadata only."""
        self.set_data(data, other)

        msg = msg_pb2.Data(
            end_id=self._id,          # writer id == buf owner
            channel_name=ch_name,
            payload=b"",              # we use SHM, so no payload bytes
            seqno=len(data),          # length of data instead of seqno
            eom=True,
        )
        return msg

    # --------------------------------------------------------------------------
    # RX handling
    # --------------------------------------------------------------------------
    async def _handle_data(self) -> None:
        """Consume protobuf 'Data' messages and deliver SHM payload to channel rxq."""
        logger.debug("Starting _handle_data loop")

        while True:
            logger.debug("Awaiting for msg from rx queue")
            msg = await self._rx_queue.get()

            # Ignore self-loop (e.g., distributed topologies)
            if msg.end_id == self._id:
                logger.debug("message sent to self; do nothing")
                continue

            if msg.channel_name in self._channels:
                channel = self._channels[msg.channel_name]
                try:
                    await self.handle(msg, channel)
                except Exception as e:
                    logger.error(
                        f"Error handling message on channel {msg.channel_name}: {e}",
                        exc_info=True,
                    )

    async def set_cleanup_ready_async(self, end_id: str) -> None:
        """Not implemented (kept for API compatibility)."""
        pass

    def set_cleanup_ready(self, end_id: str) -> None:
        """Not implemented (kept for API compatibility)."""
        pass

    async def _cleanup_end(self, end_id):
        """Clean up resources in the backend related to end_id."""
        # Close cached TCP socket
        with self._tcp_peers_lock:
            s = self._tcp_peers.pop(end_id, None)
            if s:
                try:
                    s.close()
                except Exception:
                    pass

        # Remove end_id from all channels
        for ch_name, channel in list(self._channels.items()):
            if channel.has(end_id):
                try:
                    await channel.remove(end_id)
                except Exception as e:
                    logger.warning(
                        f"SHM: failed to remove end_id={end_id} from channel={ch_name}: {e}"
                    )

    # --------------------------------------------------------------------------
    # Shared memory data read/write
    # --------------------------------------------------------------------------
    def get_data(self, other: str, msg_size: int) -> Union[bytes, None]:
        """Return the data buffer from shared memory.

        We follow the original Cisco naming:
            write buffer name:  self_id + "-" + other
            read buffer name:   other + "-" + self_id
        """
        key = other + "-" + self._id
        try:
            read_buf = shared_memory.SharedMemory(key)
        except FileNotFoundError:
            logger.warning(f"SHM segment not found for key {key}; returning empty")
            return b""
        except Exception as e:
            logger.warning(f"SHM open error for key {key}: {e}; returning empty")
            return b""

        try:
            data = bytes(read_buf.buf[:msg_size])
        finally:
            try:
                read_buf.close()
            except Exception:
                pass

        return data

    def set_data(self, data: bytes, other: str) -> None:
        """Write data to shared memory buffer.

        Buffer name: self_id + "-" + other
        """
        key = self._id + "-" + other
        need = len(data)

        wrt_buf = None
        try:
            if key not in self._is_shm_buf_created:
                wrt_buf = shared_memory.SharedMemory(name=key, create=True, size=max(need, 1))
                self._is_shm_buf_created[key] = True
            else:
                wrt_buf = shared_memory.SharedMemory(name=key)
                if wrt_buf.size < need:
                    # Need to recreate larger
                    try:
                        wrt_buf.close()
                    except Exception:
                        pass
                    try:
                        tmp = shared_memory.SharedMemory(name=key)
                        tmp.close()
                        tmp.unlink()
                    except Exception:
                        pass
                    wrt_buf = shared_memory.SharedMemory(name=key, create=True, size=max(need, 1))
        except Exception as e:
            logger.error(f"Error creating/opening SHM {key}: {e}")
            raise

        try:
            if need:
                wrt_buf.buf[:need] = data
        finally:
            try:
                wrt_buf.close()
            except Exception:
                pass

    # --------------------------------------------------------------------------
    # High-level handler
    # --------------------------------------------------------------------------
    async def handle(self, msg: msg_pb2.Data, channel: Channel) -> None:
        """Process msg: fetch from SHM and push to channel rx queue."""
        payload = self.get_data(msg.end_id, msg.seqno)
        timestamp = datetime.now()

        rxq = channel.get_rxq(msg.end_id)
        if rxq is None:
            logger.debug(f"rxq not found for {msg.end_id}")

            # Piggyback handshake: add end on first message
            await channel.add(msg.end_id)
            rxq = channel.get_rxq(msg.end_id)

        await rxq.put((payload, timestamp))
