import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from attention import Attention
from train_attention import load_examples


def repeated_reads(operations):
    seen = set()
    repeated = []

    for i, (is_write, offset, size, gap) in enumerate(operations.tolist()):
        if is_write == 0 and size > 0:
            region = (offset, size)
            if region in seen:
                repeated.append(i)
            seen.add(region)

    return repeated


def choose_example(checkpoint, index):
    config = checkpoint["config"]
    validation_ids = {
        tuple(file_id)
        for file_id in checkpoint["split_ids"]["validation"]
    }

    for trace in config["traces"]:
        examples = load_examples(
            [trace], config["stage"], config["max_operations"]
        )

        for file_id, operations, label in examples:
            if (
                file_id in validation_ids
                and 2 <= len(operations) <= 20
                and repeated_reads(operations)
            ):
                if index == 0:
                    return file_id, operations, label
                index -= 1

    raise ValueError("No matching example. Try a smaller --example-index.")


parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("--example-index", type=int, default=0)
parser.add_argument("--output", default="attention-inspection.png")
args = parser.parse_args()

if args.example_index < 0:
    parser.error("example-index must be nonnegative")

torch.set_num_threads(1)

checkpoint = torch.load(
    args.checkpoint, map_location="cpu", weights_only=True
)
config = checkpoint["config"]

model = Attention(
    hidden_size=checkpoint["model_state"]["query.weight"].shape[0],
    classifier_size=config["classifier_size"],
    batch_norm=config.get("batch_norm", False),
)
model.load_state_dict(checkpoint["model_state"])
model.eval()

file_id, original, label = choose_example(
    checkpoint, args.example_index
)
repeated = repeated_reads(original)
names = checkpoint["class_names"]

print(f"Checkpoint epoch: {checkpoint['best_epoch']}")
print(f"File: {file_id}")
print(f"Original label: {names[label]}")
print(f"Later repeated reads: {repeated}")

# Move later repeated reads to separate, previously unused regions.
base = float((original[:, 1] + original[:, 2]).max()) + 4096
stride = float(original[:, 2].max()) + 4096

changed = original.clone()
for number, i in enumerate(repeated):
    changed[i, 1] = base + number * stride

shifted = original.clone()
shifted[:, 1] += base

variants = {
    "Original": original,
    "Repeated reads moved": changed,
    "All offsets shifted": shifted,
}

with torch.no_grad():
    for name, operations in variants.items():
        scores, weights = model(operations)
        probabilities = torch.softmax(scores, dim=-1)

        print(
            f"{name}: "
            f"P({names[0]})={probabilities[0].item():.4f}, "
            f"P({names[1]})={probabilities[1].item():.4f}"
        )

        if name == "Original":
            original_weights = weights.cpu().numpy()

times = original[:, 3].cumsum(0) / 1000
labels = []

for i, row in enumerate(original.tolist()):
    kind = "W" if row[0] else "R"
    labels.append(f"{i}: {kind} @{int(row[1])}")

    print(
        f"{i}: time={times[i].item():.3f}s, "
        f"{kind}, offset={int(row[1])}, size={int(row[2])}"
    )

fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
image = ax.imshow(
    original_weights, vmin=0, vmax=1, cmap="viridis"
)

ax.set_xticks(range(len(labels)), labels, rotation=90)
ax.set_yticks(range(len(labels)), labels)
ax.set_xlabel("Operation supplying information (key)")
ax.set_ylabel("Operation receiving information (query)")
ax.set_title("Original file: attention weights")
fig.colorbar(image, ax=ax, label="Attention weight")

output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=180)
plt.close(fig)

print(f"Saved {output}")