# Copyright 2024 Cisco Systems...

import logging

# ======== FORCE DEBUG LOGGING FOR THIS PROCESS ========
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(name)s:%(lineno)d | %(levelname)s | %(threadName)s | %(message)s",
    force=True,  # <-- THIS IS CRITICAL
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
# =======================================================

from flame.config import Config
from flame.mode.horizontal.lifl_coord_syncfl.middle_aggregator import MiddleAggregator

# the following needs to be imported to let the flame know
# this aggregator works on pytorch model
import torch


class KerasMnistMiddleAggregator(MiddleAggregator):
    """Keras Mnist Middle Level Aggregator."""

    def __init__(self, config: Config) -> None:
        """Initialize a class instance."""
        self.config = config

    def initialize(self):
        """Initialize role."""
        pass

    def load_data(self) -> None:
        """Load a test dataset."""
        pass

    def train(self) -> None:
        """Train a model."""
        pass

    def evaluate(self) -> None:
        """Evaluate (test) a model."""
        pass


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="")
    parser.add_argument("config", nargs="?", default="./config.json")

    args = parser.parse_args()

    config = Config(args.config)

    a = KerasMnistMiddleAggregator(config)
    a.compose()
    a.run()
