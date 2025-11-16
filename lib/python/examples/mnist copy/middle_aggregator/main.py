# middle_aggregator/main.py
# Copyright 2025 ...
# SPDX-License-Identifier: Apache-2.0
"""Middle Aggregator (tensor-only) for Hierarchical MNIST FL."""

import logging
import time

from flame.config import Config
from flame.mode.horizontal.coord_syncfl.middle_aggregator import MiddleAggregator

logger = logging.getLogger(__name__)


class TensorOnlyMiddleAggregator(MiddleAggregator):
    """Middle Aggregator that only aggregates tensors and relays them."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.config = config

        # Optional: file logger per task
        log_file = f"/mydata/mid_aggregator-{config.task_id}.log"
        fh = logging.FileHandler(log_file)
        logger.addHandler(fh)

    # No local model / dataset
    def initialize(self):
        """No device/model here (pure tensor aggregation)."""
        logger.info("MiddleAgg initialized (tensor-only).")

    def load_data(self) -> None:
        """No local data for middle aggregator."""
        pass

    def train(self) -> None:
        """No training at middle aggregator."""
        pass

    def evaluate(self) -> None:
        """No evaluation at middle aggregator (top agg evaluates)."""
        pass

    def update_round(self):
        """Round-close logging (optional, helpful for timing)."""
        logger.info(
            f"[MidAgg {self.config.task_id}] "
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

    parser = argparse.ArgumentParser(description="Tensor-only Middle Aggregator")
    parser.add_argument("config", nargs="?", default="./config.json")
    args = parser.parse_args()

    config = Config(args.config)
    logger.info(f"Starting Middle Aggregator (tensor-only), taskid={config.task_id}")

    a = TensorOnlyMiddleAggregator(config)
    a.compose()
    a.run()
