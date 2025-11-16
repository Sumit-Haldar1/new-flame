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
"""Top Aggregator for Hierarchical MNIST FL (Trainer → Leaf → Middle → Top)."""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

from flame.config import Config
from flame.dataset import Dataset
from flame.mode.horizontal.coord_syncfl.top_aggregator import TopAggregator

logger = logging.getLogger(__name__)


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
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


class PyTorchMnistTopAggregator(TopAggregator):
    """Top Aggregator for MNIST."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.config = config
        self.model = None
        self.dataset: Dataset = None
        self.device = None
        self.test_loader = None

    def initialize(self):
        """Initialize model and device."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Net().to(self.device)
        logger.info("Top Aggregator initialized model and device.")

    def load_data(self) -> None:
        """Load test data for evaluation."""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)
        self.test_loader = torch.utils.data.DataLoader(dataset)
        self.dataset = Dataset(dataloader=self.test_loader)
        logger.info("Top Aggregator loaded MNIST test dataset.")

    def train(self) -> None:
        """Top aggregator does not train."""
        pass

    def evaluate(self) -> None:
        """Evaluate the global model."""
        self.model.eval()
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                test_loss += F.nll_loss(output, target, reduction="sum").item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        total = len(self.test_loader.dataset)
        test_loss /= total
        accuracy = correct / total

        logger.info(f"Test loss: {test_loss:.4f}")
        logger.info(f"Test accuracy: {correct}/{total} ({100. * accuracy:.2f}%)")

        self.update_metrics({
            "test-loss": test_loss,
            "test-accuracy": accuracy
        })


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Top Aggregator for Hierarchical MNIST FL")
    parser.add_argument("config", nargs="?", default="./config.json")
    args = parser.parse_args()

    config = Config(args.config)
    logger.info(f"Starting Top Aggregator with taskid: {config.task_id}")

    a = PyTorchMnistTopAggregator(config)
    a.compose()
    a.run()
