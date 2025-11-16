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
"""HIRE_MNIST horizontal hierarchical FL trainer for PyTorch."""

import logging

# ======== FORCE DEBUG LOGGING FOR THIS TRAINER PROCESS ========
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(name)s:%(lineno)d | %(levelname)s | %(threadName)s | %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
# ===============================================================

from random import randrange
from statistics import mean

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as data_utils
from torchvision import datasets, transforms

from flame.config import Config
from flame.mode.horizontal.lifl_coord_syncfl.trainer import Trainer


# -------------------------------
# CNN model (same as your Trainer/Aggregator)
# -------------------------------
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)  # 64 * 12 * 12 after conv/conv/pool
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x); x = F.relu(x)
        x = self.conv2(x); x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x); x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


class PyTorchMnistTrainer(Trainer):
    """PyTorch MNIST Trainer compatible with lifl_coord_syncfl."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.dataset_size = 0
        self.model: nn.Module | None = None

        self.device = None
        self.train_loader = None
        self.val_loader = None  # optional; we’ll evaluate on held-out test split

        # keep parity with keras config names the frontend expects
        self.epochs = self.config.hyperparameters.epochs
        self.batch_size = self.config.hyperparameters.batch_size or 128

        # for metric reporting (to mirror the keras trainer)
        self._epoch_losses: list[float] = []
        self._epoch_accs: list[float] = []

    # -------------------------------
    # FL role hooks
    # -------------------------------
    def initialize(self) -> None:
        """Create model and choose device."""
        logger.debug("initialize() called")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Net().to(self.device)

        # Optimizer; match your other trainers (Adadelta commonly used in examples)
        self.optimizer = optim.Adadelta(self.model.parameters())

        logger.info("Initialized PyTorch MNIST trainer (device=%s)", self.device)

    def load_data(self) -> None:
        """Load MNIST and simulate per-trainer partition like the Keras split."""
        logger.debug("load_data() called")
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        # Full MNIST train/test
        full_train = datasets.MNIST("./data", train=True, download=True, transform=transform)
        full_test = datasets.MNIST("./data", train=False, download=True, transform=transform)

        # Emulate Keras version’s partitioning: choose one slice out of split_n
        split_n = 10
        idx = randrange(split_n)

        # Even split indices
        n = len(full_train)
        chunk = n // split_n
        start = idx * chunk
        end = (idx + 1) * chunk if idx < split_n - 1 else n
        train_subset = data_utils.Subset(full_train, list(range(start, end)))

        # Also slice test set similarly to keep symmetry with the Keras demo
        ntest = len(full_test)
        chunk_t = ntest // split_n
        start_t = idx * chunk_t
        end_t = (idx + 1) * chunk_t if idx < split_n - 1 else ntest
        test_subset = data_utils.Subset(full_test, list(range(start_t, end_t)))

        self.train_loader = torch.utils.data.DataLoader(
            train_subset, batch_size=self.batch_size, shuffle=True, drop_last=False
        )
        self.val_loader = torch.utils.data.DataLoader(
            test_subset, batch_size=self.batch_size, shuffle=False, drop_last=False
        )

        self.dataset_size = len(train_subset)
        logger.info("Loaded MNIST partition idx=%d (train=%d, test=%d)",
                    idx, len(train_subset), len(test_subset))

    def _train_one_epoch(self, epoch: int) -> tuple[float, float]:
        """Single epoch over local partition; returns (avg_loss, avg_accuracy)."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * data.size(0)

            # accuracy
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += data.size(0)

            if batch_idx % 10 == 0:
                logger.info("epoch %d | %d/%d (%.0f%%) | loss=%.6f",
                            epoch,
                            batch_idx * self.train_loader.batch_size,
                            len(self.train_loader.dataset),
                            100. * batch_idx / max(1, len(self.train_loader)),
                            loss.item())

        avg_loss = running_loss / max(1, total)
        avg_acc = correct / max(1, total)
        return avg_loss, avg_acc

    def train(self) -> None:
        """Local training on the partition; record mean loss/acc like Keras history."""
        logger.debug("train() called")
        per_epoch_losses = []
        per_epoch_accs = []

        for ep in range(1, self.epochs + 1):
            avg_loss, avg_acc = self._train_one_epoch(ep)
            per_epoch_losses.append(avg_loss)
            per_epoch_accs.append(avg_acc)

        # “history-like” means across-epoch averages, to mirror your Keras code
        mean_loss = mean(per_epoch_losses) if per_epoch_losses else 0.0
        mean_acc = mean(per_epoch_accs) if per_epoch_accs else 0.0

        # expose to FL registry/metrics
        self.update_metrics({"loss": mean_loss, "accuracy": mean_acc})

        # keep around, if you want to log later too
        self._epoch_losses = per_epoch_losses
        self._epoch_accs = per_epoch_accs

        logger.info("Local train done | mean loss=%.6f | mean acc=%.4f", mean_loss, mean_acc)

    def evaluate(self) -> None:
        """Evaluate locally on the sliced test partition to match Keras flow."""
        logger.debug("evaluate() called")
        if self.val_loader is None:
            logger.warning("No validation loader set; skipping evaluate()")
            return

        self.model.eval()
        total = 0
        correct = 0
        loss_sum = 0.0

        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = F.nll_loss(output, target, reduction='sum')
                loss_sum += loss.item()

                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += data.size(0)

        test_loss = loss_sum / max(1, total)
        test_acc = correct / max(1, total)

        logger.info("Test loss: %.6f", test_loss)
        logger.info("Test accuracy: %.4f", test_acc)

        # match keys from your Keras trainer
        self.update_metrics({"test-loss": test_loss, "test-accuracy": test_acc})


# -------------------------------
# Entry point
# -------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PyTorch MNIST Trainer (HIRE)")
    parser.add_argument("config", nargs="?", default="./config.json")
    args = parser.parse_args()

    config = Config(args.config)

    t = PyTorchMnistTrainer(config)
    t.compose()
    t.run()
