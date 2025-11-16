# Copyright 2024 Cisco Systems...

import logging

# FORCE DEBUG LOGGING GLOBALLY
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(name)s:%(lineno)d | %(levelname)s | %(threadName)s | %(message)s",
    force=True,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

from flame.config import Config
from flame.mode.horizontal.lifl_coord_syncfl.coordinator import Coordinator

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="")
    parser.add_argument("config", nargs="?", default="./config.json")

    args = parser.parse_args()

    config = Config(args.config)

    t = Coordinator(config)
    t.compose()
    t.run()
