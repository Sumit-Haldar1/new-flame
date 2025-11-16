# Copyright 2025 Cisco Systems, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Leaf Aggregator (tensor-only) for Hierarchical MNIST FL."""

import logging
import time

from flame.config import Config
from flame.mode.horizontal.coord_syncfl.leaf_aggregator import LeafAggregator  # <- framework base

logger = logging.getLogger(__name__)


class TensorOnlyLeafAggregator(LeafAggregator):
    """Leaf aggregator that only aggregates tensors and relays them."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.config = config

        # Optional per-role file log
        try:
            fh = logging.FileHandler(f"/mydata/leaf_aggregator-{config.task_id}.log")
            logger.addHandler(fh)
        except Exception:
            pass

    # No local model / dataset / training
    def initialize(self):
        logger.info("LeafAgg initialized (tensor-only, no model).")

    def load_data(self):
        pass

    def train(self):
        pass

    def evaluate(self):
        pass

    def update_round(self):
        """Round-close logging (helpful for debugging)."""
        logger.info(
            f"[LeafAgg {self.config.task_id}] "
            f"Round={self._round} N_ENDS={self.N_ENDS} "
            f"Agg={self.agg_delay:.4f}s Fetch={self.fetch_delay:.4f}s "
            f"Dist={self.dist_delay:.4f}s Recv={self.recv_delay:.4f}s "
            f"Send={self.send_delay:.4f}s Queue={self.queue_delay:.4f}s"
        )
        logger.info(
            f"Timestamps: "
            f"CACHE({self.CACHE_START_T}->{self.CACHE_END_T}) "
            f"AGG({self.AGG_START_T}->{self.AGG_END_T}) "
            f"FETCH({self.FETCH_START_T}->{self.FETCH_END_T}) "
            f"SEND({self.SEND_START_T}->{self.SEND_END_T}) "
            f"DIST({self.DIST_START_T}->{self.DIST_END_T}) "
            f"RECV({self.RECV_START_T}->{self.RECV_END_T})"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Tensor-only Leaf Aggregator")
    parser.add_argument("config", nargs="?", default="./config.json")
    args = parser.parse_args()

    config = Config(args.config)
    logger.info(f"Starting Leaf Aggregator (tensor-only), taskid={config.task_id}")

    a = TensorOnlyLeafAggregator(config)
    a.compose()
    a.run()
