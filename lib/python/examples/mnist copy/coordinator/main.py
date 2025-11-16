# Copyright 2025 Cisco Systems, Inc. and its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# You may not use this file except in compliance with the License.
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
"""Coordinator for hierarchical MNIST FL (Trainer → Leaf → Middle → Top → Coordinator)."""

import logging
from flame.config import Config
from flame.mode.horizontal.coord_syncfl.coordinator import Coordinator

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Coordinator for Hierarchical FL")
    parser.add_argument("config", nargs="?", default="./config.json")
    args = parser.parse_args()

    # Load configuration
    config = Config(args.config)

    logger.info(f"Starting Coordinator with taskid: {config.task_id}")

    # Create and run the coordinator
    c = Coordinator(config)
    c.compose()
    c.run()
