"""Train a text classifier on batches from a packed support dataset."""

import argparse
import re
from zlib import crc32

import torch
from litdata import StreamingDataLoader
from torch import nn

from b2_dataset_chunks import open_dataset

FEATURES = 128


def word_counts(texts: list[str]) -> torch.Tensor:
    """Use stable feature columns without building a vocabulary."""
    counts = torch.zeros(len(texts), FEATURES)
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            counts[row, crc32(word.encode()) % FEATURES] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Packed support dataset name.")
    parser.add_argument("version", nargs="?", help="Packed version (default: newest ready version).")
    args = parser.parse_args()

    torch.manual_seed(0)
    dataset = open_dataset(args.dataset, args.version)
    loader = StreamingDataLoader(dataset, batch_size=6, num_workers=2, persistent_workers=True)
    model = nn.Linear(FEATURES, 3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, 5):
        loss_sum = 0.0
        samples = 0
        for batch in loader:
            labels = batch["label"]
            loss = criterion(model(word_counts(batch["text"])), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            samples += len(labels)
        print(f"Epoch {epoch} loss {loss_sum / samples:.4f}")


if __name__ == "__main__":
    main()
