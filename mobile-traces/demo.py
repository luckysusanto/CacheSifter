"""Run the saved stage-1 model on the report's four-operation example."""

from pathlib import Path

import torch

from evaluate_attention import load_model


def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    model, checkpoint = load_model(root / "checkpoints/attention/stage1.pt")
    # candycrush2h.txt, inode 29304, true label BAR.
    # Columns: is_write, offset, io_size, time_gap_ms.
    operations = torch.tensor([
        [1, 0, 408, 0],
        [0, 0, 408, 14],
        [0, 0, 408, 1],
        [1, 0, 363, 0],
    ], dtype=torch.float32)
    shifted = operations.clone()
    shifted[:, 1] += 4504
    with torch.no_grad():
        for name, rows in [("Original", operations), ("All offsets shifted", shifted)]:
            scores, _ = model(rows)
            probabilities = torch.softmax(scores, dim=-1)
            print(name)
            for label, probability in zip(checkpoint["class_names"], probabilities):
                print(f"  P({label})={probability.item():.4f}")
            print(f"  Prediction: {checkpoint['class_names'][scores.argmax().item()]}")


if __name__ == "__main__":
    main()
