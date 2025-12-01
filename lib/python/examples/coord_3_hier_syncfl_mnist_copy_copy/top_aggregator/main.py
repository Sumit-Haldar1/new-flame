# Copyright 2025 Cisco Systems, Inc. and its affiliates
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
"""Coordinated horizontal hierarchical FL top-level aggregator for PyTorch."""

import logging

# ======== FORCE DEBUG LOGGING FOR THIS PROCESS ========
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(name)s:%(lineno)d | %(levelname)s | %(threadName)s | %(message)s",
    force=True,  # override any previous config
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
# =======================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

from flame.config import Config
from flame.dataset import Dataset
from flame.mode.horizontal.lifl_coord_syncfl.top_aggregator import TopAggregator


# -------------------------------
# CNN model (same as trainer)
# -------------------------------
class Net(nn.Module):
    """Simple CNN for MNIST."""

    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        """Forward pass."""
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


# -------------------------------
# Top-level aggregator class
# -------------------------------
class PyTorchMnistTopAggregator(TopAggregator):
    """PyTorch MNIST Top-Level Aggregator."""

    def __init__(self, config: Config) -> None:
        """Initialize a class instance."""
        self.config = config
        self.model = None
        self.device = None
        self.dataset: Dataset = None
        self.test_loader = None

    def initialize(self):
        """Initialize role and model."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Net().to(self.device)
        logger.info("Top Aggregator initialized with PyTorch CNN model.")

    def load_data(self) -> None:
        """Load MNIST test dataset."""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)
        self.test_loader = torch.utils.data.DataLoader(dataset, batch_size=64)
        self.dataset = Dataset(dataloader=self.test_loader)

    def train(self) -> None:
        """No local training at top aggregator."""
        logger.debug("Top aggregator train() called — skipped (no training).")

    def evaluate(self) -> None:
        """Evaluate aggregated model on global test set."""
        if self.test_loader is None:
            logger.warning("No test data loaded. Skipping evaluation.")
            return

        self.model.eval()
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                test_loss += F.nll_loss(output, target, reduction='sum').item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        total = len(self.test_loader.dataset)
        test_loss /= total
        accuracy = correct / total

        logger.info(f"Test Loss: {test_loss:.4f}")
        logger.info(f"Test Accuracy: {correct}/{total} ({100.0 * accuracy:.2f}%)")
        with open("results.txt", "a") as f:
            f.write(f"Test Loss: {test_loss:.4f}\n")
            f.write(f"Test Accuracy: {correct}/{total} ({100.0 * accuracy:.2f}%)\n")


        # Update metrics for registry logging
        self.update_metrics({
            "test-loss": test_loss,
            "test-accuracy": accuracy
        })


# -------------------------------
# Entry point
# -------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PyTorch MNIST Top Aggregator")
    parser.add_argument("config", nargs="?", default="./config.json")

    args = parser.parse_args()
    config = Config(args.config)

    a = PyTorchMnistTopAggregator(config)
    a.compose()
    a.run()
