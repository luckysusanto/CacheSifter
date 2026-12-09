"""Evaluate a saved attention model without training or creating new splits."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix

from attention import Attention
from train_attention import evaluate, load_examples


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = Attention(
        hidden_size=checkpoint["model_state"]["query.weight"].shape[0],
        classifier_size=config["classifier_size"],
        batch_norm=config.get("batch_norm", False),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def portable_id(file_id):
    trace, inode = file_id
    return Path(trace).name, inode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--traces-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test", "both"], default="test")
    parser.add_argument("--output", type=Path, help="Optional JSON results file")
    args = parser.parse_args()
    torch.set_num_threads(1)

    model, checkpoint = load_model(args.checkpoint)
    config = checkpoint["config"]
    trace_names = [Path(path).name for path in config["traces"]]
    if len(set(trace_names)) != len(trace_names):
        parser.error("Trace filenames must be unique to relocate the saved paths")
    for name in trace_names:
        if not (args.traces_dir / name).is_file():
            parser.error(f"Missing trace: {args.traces_dir / name}")

    saved_ids = {}
    for split, ids in checkpoint["split_ids"].items():
        saved_ids[split] = {portable_id(file_id) for file_id in ids}
        if len(saved_ids[split]) != len(ids):
            parser.error(f"Duplicate file IDs in {split}")
    if any(saved_ids[a] & saved_ids[b]
           for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]):
        parser.error("Saved splits overlap")

    splits = ["validation", "test"] if args.split == "both" else [args.split]
    collected = {split: {"loss_sum": 0.0, "labels": [], "predictions": [], "seen": set()}
                 for split in splits}
    loss_function = torch.nn.CrossEntropyLoss()
    print(f"Stage {config['stage']}, checkpoint epoch {checkpoint['best_epoch']}")

    for name in trace_names:
        print(f"Loading {name}", flush=True)
        examples = load_examples(
            [args.traces_dir / name], config["stage"], config["max_operations"]
        )
        for split in splits:
            selected = [example for example in examples
                        if portable_id(example[0]) in saved_ids[split]]
            if not selected:
                continue
            loss, labels, predictions = evaluate(model, selected, loss_function)
            result = collected[split]
            result["loss_sum"] += loss * len(selected)
            result["labels"].extend(labels)
            result["predictions"].extend(predictions)
            result["seen"].update(portable_id(example[0]) for example in selected)
        del selected, examples

    results = {}
    names = checkpoint["class_names"]
    for split, result in collected.items():
        missing = saved_ids[split] - result["seen"]
        if missing:
            raise ValueError(f"{split}: {len(missing)} saved files missing after preprocessing")
        count = len(result["labels"])
        if not count:
            raise ValueError(f"{split} is empty")
        loss = result["loss_sum"] / count
        report = classification_report(
            result["labels"], result["predictions"], labels=[0, 1],
            target_names=names, output_dict=True, zero_division=0,
        )
        print(f"\n{split}: {count} files, unweighted loss={loss:.4f}")
        print(classification_report(
            result["labels"], result["predictions"], labels=[0, 1],
            target_names=names, digits=4, zero_division=0,
        ))
        results[split] = {
            "count": count, "loss": loss, "classification_report": report,
            "confusion_matrix": confusion_matrix(
                result["labels"], result["predictions"], labels=[0, 1]
            ).tolist(),
        }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "stage": config["stage"], "epoch": checkpoint["best_epoch"],
            "class_names": names, "results": results,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
