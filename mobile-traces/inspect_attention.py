import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from attention import Attention
from train_attention import load_examples

# find reads that access the same byte range as an earlier read
def repeated_reads(operations):
    # stores (offset, size) pairs from reads encounted so far
    seen = set()
    # stores the indices of later reads that repeat those pairs
    repeated = []

    for i, (is_write, offset, size, gap) in enumerate(operations.tolist()):
        if is_write == 0 and size > 0:
            region = (offset, size)
            if region in seen:
                repeated.append(i)
            seen.add(region)

    return repeated

# select a file history to inspect
def choose_example(checkpoint, index):
    # saved checkpoint contains the training config and the IDs of files
    # assigned to validation
    config = checkpoint["config"]
    # each file ID is a pair: (trace_path, inode)
    validation_ids = {
        tuple(file_id)
        for file_id in checkpoint["split_ids"]["validation"]
    }
    # we use these IDs to select a file from the validation set

    # config["traces"] contains the paths of the trace files used during training
    # e.g.,  "../Sources/traces/candycrush2h.txt",
    # we need this because checkpoints only store the learned weights and validation ids
    # not the actual operation sequences
    # we therefore read the original traces to recover those sequences
    for trace in config["traces"]:
        # load_examples() groups operations by inode within each traces
        # so operations belonging to the same file become one example
        # determine the label, keep input operations within the observation window
        # convert those operations into rows
        # exclude bad operations
        examples = load_examples(
            [trace], config["stage"], config["max_operations"]
        )

        for file_id, operations, label in examples:
            if (
                # the file must belong to the validation set
                file_id in validation_ids
                # its history must contain between 2 and 20 operations
                # keeping the example easy to inspect
                and 2 <= len(operations) <= 20
                # it must contain a repeated read (empty list means no repeated reads)
                and repeated_reads(operations)
            ):
                # so that we can inspect different files
                if index == 0:
                    return file_id, operations, label
                index -= 1

    raise ValueError("No matching example. Try a smaller --example-index.")


parser = argparse.ArgumentParser()
# e.g., args.checkpoint = "results/attention/stage1-class-weights/20261207-150036/model.pt"
# specify which trained model to load
# which matching file to inspect
# and where to save the plot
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
# replace the randomly initialized weights with the trained ones 
model.load_state_dict(checkpoint["model_state"])
# switch to eval mode
model.eval()

file_id, original, label = choose_example(
    checkpoint, args.example_index
)
# get the indices of the reads we will move
repeated = repeated_reads(original)
names = checkpoint["class_names"]

print(f"Checkpoint epoch: {checkpoint['best_epoch']}")
print(f"File: {file_id}")
print(f"Original label: {names[label]}")
print(f"Later repeated reads: {repeated}")

# original is the selected file's operations tensor
# its columns are: is_write, offset, io_size, time_gap_ms
# original[:, 1] gives every operation's offset
# original[:, 2] gives every operation's size
# adding them gives the end position of th eaccessed region
# .max() selects the furthest end position (the latest read)
# + 4096 adds a gap of 4,096 bytes

# base is basically the starting offset where we place the first moved read
# we calculate it to place the moved read beyond every region accessed in the original history
# we move it that far to make sure the read no longer overlaps any previously accessed region
# so that we REMOVE the repeated access and check whether the prediction changes
base = float((original[:, 1] + original[:, 2]).max()) + 4096
# determines how far apart to place moved reads
stride = float(original[:, 2].max()) + 4096

# create a copy of the operations so we can modify offsets without changing original
changed = original.clone()
for number, i in enumerate(repeated):
    # change the offset
    # this breaks the repeated-access pattern
    # but the change in prediction might still be attributed mainly to the change in offset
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
        # the model adds the position feature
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