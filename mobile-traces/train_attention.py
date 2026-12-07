import argparse
import copy
import random
from pathlib import Path

import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from attention import Attention
from traces import CACHE_DIRECTORIES, group_by_inode, parse_lines

def load_examples(paths, stage, max_operations):
    # the stage argument determines which classifier this training run builds
    window_ms = 20000 if stage == 1 else 60000
    examples = []

    # counter for excluded (skipped) files
    skipped = {
        "duration_less_than_90_after_first_operation": 0,
        "is_BAR": 0, 
        "too_many_operations": 0
    }

    for path in dict.fromkeys(str(Path(p).resolve()) for p in paths):
        entries = []
        trace_end = 0

        with open(path) as stream:
            for entry in parse_lines(stream):
                trace_end = max(trace_end, entry.timestamp)

                if entry.path.startswith(CACHE_DIRECTORIES):
                    entries.append(entry)

        for inode, history in group_by_inode(entries).items():
            # sort each file's operations by time
            history.sort(key=lambda entry: entry.timestamp)
            first = history[0].timestamp

            # exclude a file if the recording ends 90 seconds
            # or less after its first recorded operation
            if trace_end - first <= 90000:
                skipped['duration_less_than_90_after_first_operation'] += 1
                continue

            lifetime_ms = history[-1].timestamp - first

            if stage == 2 and lifetime_ms < 30000:
                skipped['is_BAR'] += 1
                continue

            # assign a label using its full observed history
            if stage == 1:
                label = int(lifetime_ms >= 30000)
            else:
                label = int(lifetime_ms > 90000)

            # build the input from only the 
            observed = [
                entry for entry in history
                if entry.timestamp - first < window_ms
            ]

            if len(observed) > max_operations:
                skipped["too_many_operations"] += 1
                continue

            rows = []
            previous = first

            # convert each observed operation into a row of four features
            # [is_write, offset, io_size, time_gap_ms]
            for entry in observed:
                rows.append([
                    int(entry.vfs_kind == "vfs_w"),
                    entry.offset,
                    entry.io_size,
                    entry.timestamp - previous
                ])
                previous = entry.timestamp

            operations = torch.tensor(rows, dtype=torch.float32)

            if not torch.isfinite(operations).all() or (operations < 0).any():
                raise ValueError(f"somethig wrong")

            examples.append(((path, inode), operations, label))

    print(f"Kept {len(examples)} files. Excluded: {skipped}")
    return examples

def split_examples(examples, seed):
    labels = [example[2] for example in examples]

    if set(labels) != {0, 1}:
        raise ValueError("Need examples from both classes")

    # stratify to preserve class proportions
    try:
        train, remaining = train_test_split(
            examples,
            test_size=0.3,
            random_state=seed,
            stratify=labels,
        )

        validation, test = train_test_split(
            remaining,
            test_size=0.5,
            random_state=seed,
            stratify=[example[2] for example in remaining],
        )

    except ValueError as error:
        raise ValueError(
            "Need more files for the 70/15/15 split"
        ) from error

    return train, validation, test

# torch.no_grad() tells PyTorch not to record operations for backprop
# predictions and losses are calculated normally
# but without building the computation graph
@torch.no_grad()
def evaluate(model, examples, loss_function):
    model.eval()
    total_loss = 0.0
    predictions = []
    labels = []

    for _, operations, label in examples:
        scores, _ = model(operations)
        target = torch.tensor([label], dtype=torch.long)

        total_loss += loss_function(scores.unsqueeze(0), target).item()
        predictions.append(scores.argmax().item())
        labels.append(label)

    return total_loss / len(examples), labels, predictions

def main():
    parser = argparse.ArgumentParser()
    # accept one or more values
    parser.add_argument("traces", nargs="+")
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    # limits how many recorded file operations an example can contain 
    # within its observation window
    # 2048 is good
    parser.add_argument("--max-operations", type=int, default=512)
    parser.add_argument("--output", default=None)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--classifier-size", type=int, default=32)
    parser.add_argument("--fit-subset", type=int, default=0)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--lr-decay", action="store_true")
    parser.add_argument("--decay-step", type=int, default=5)
    parser.add_argument("--decay-gamma", type=float, default=0.5)
    parser.add_argument("--batch-norm", action="store_true")
    # prevents the learning rate from becoming too small
    parser.add_argument("--min-lr", type=float, default=0.0)
    # how many unsuccessful epochs we allow before stopping
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--class-weights", action="store_true")
    
    args = parser.parse_args()

    if args.batch_norm and args.batch_size < 2:
        parser.error("batch normalization requires batch-size >= 2")

    if args.batch_size < 1:
        parser.error("batch-size must be positive!")

    if args.classifier_size < 1:
        parser.error("classifier-size must be positive")

    if args.fit_subset < 0:
        parser.error("fit-subset must be > 0")

    if not 0 <= args.momentum < 1:
        parser.error("momentum must be >= 0 & < 1")

    if not 0 < args.decay_gamma < 1:
        parser.error("decay-gamma must be between 0 and 1")

    if not 0 <= args.min_lr <= args.lr:
        parser.error("min-lr must be between 0 and lr")

    if args.patience < 0:
        parser.error("patience must be nonnegative")

    if args.decay_step < 1:
        parser.error("decay-step must be positive")

    print("Configuration:", vars(args))

    # check that certain values are positive
    if args.epochs < 1 or args.max_operations < 1 or args.lr <= 0:
        parser.error("epochs, max-operations and lr must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    examples = load_examples(args.traces, args.stage, args.max_operations)
    train, validation, test = split_examples(examples, args.split_seed)

    if args.fit_subset:
        if args.fit_subset > len(train):
            raise ValueError("fit-subset exceeds the training-set")
        
        rng = random.Random(args.split_seed)
        train = rng.sample(train, args.fit_subset)

        groups = {}

        for _, operations, label in train:
            key = (
                tuple(operations.shape),
                operations.numpy().tobytes()
            )
            counts = groups.setdefault(key, [0, 0])
            counts[label] += 1

        unavoidable_errors = sum(
            min(counts) for counts in groups.values()
        )

        ceiling = 1 - unavoidable_errors / len(train)

        print(f"Diagnostic subset: {len(train)} files")
        print(
            "Accuracy ceiling from identical-input conflicts: "
            f"{ceiling:.2%}"
        )
        print(
            "Selecting checkpoints by training loss. "
            "No held-out evaluation."
        )

    splits = {
        "train": train,
        "validation": validation,
        "test": test
    }

    # print how many examples belong
    # to each class in each dataset split
    # each example looks like this: (file_id, operations, label)
    # example[2] accesses its label
    for name, data in splits.items():
        print(name, {
            label: sum(example[2] == label for example in data)
            for label in (0, 1)
        })

    # hidden size by default is 16
    if args.batch_norm and len(train) < 2:
        raise ValueError(
            "Batch normalization needs at least two training files"
        )

    model = Attention(
        classifier_size=args.classifier_size,
        batch_norm=args.batch_norm,
    )
    
    # my batch size is 1 file lol, try full-batch and mini-batch later 
    if args.optimizer == "adam":    
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum
        )

    scheduler = None
    if args.lr_decay:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, 
            step_size=args.decay_step,
            gamma=args.decay_gamma,
        )
    # we pass the raw scores to CEloss, which applies softmax to calculate probabilities
    class_weights = None

    if args.class_weights:
        counts = torch.tensor([
            sum(label == class_id for _, _, label in train)
            for class_id in (0, 1)
        ], dtype=torch.float32)

        if (counts == 0).any():
            raise ValueError(
                "Class weighting requires both training classes"
            )

        class_weights = len(train) / (2 * counts)

        print("Training class counts:", counts.tolist())
        print("Class weights:", class_weights.tolist())
    
    loss_function = torch.nn.CrossEntropyLoss(
        weight=class_weights
    )

    evaluation_loss = torch.nn.CrossEntropyLoss()

    best_loss = float("inf")
    best_state = None
    best_epoch = None

    epochs_without_improvement = 0

    output = args.output or f"attention-stage{args.stage}.pt"
    Path(output).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        # .train(), .eval() and .parameters() are inherited
        # by Attention class from nn.Module
        # model.train() sets the training mode
        # (for example, we want to enable dropout for training but disable for inference)
        model.train()
        # a fixed order of training examples can repeatedly push the model
        # in the same cycle (processing all examples from one class and then
        # all examples from another can produce alternating pressure toward the two classes)
        random.shuffle(train)
        total_loss = 0.0

        """for start in range(0, len(train), args.batch_size):
            # divide the training set into batches 
            batch = train[start:start + args.batch_size]
            # reset gradient for each batch
            optimizer.zero_grad()

            for _, operations, label in batch:
                scores, _ = model(operations)
                target = torch.tensor([label], dtype=torch.long)
                loss = loss_function(scores.unsqueeze(0), target)

                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")

                # we want to minimize the average batch loss!    
                (loss / len(batch)).backward()

                # Accumulate unscaled losses for reporting.
                total_loss += loss.item()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()"""

        batches = [
            train[start:start+args.batch_size]
            for start in range(0, len(train), args.batch_size)
        ]

        # BN can't train on a single file, so if there is one 
        # merge a final one-file batch into the preceding batch
        if (
            args.batch_size > 1
            and len(batches) > 1
            and len(batches[-1]) == 1
        ):
            batches[-2].extend(batches[-1])
            batches.pop()

        for batch in batches:
            optimizer.zero_grad()

            histories = [
                operations for _, operations, _ in batch
            ]

            targets = torch.tensor(
                [label for _, _, label in batch],
                dtype=torch.long,
            )

            scores = model.forward_batch(histories)
            loss = loss_function(scores, targets)

            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")

            # CELoss already averages over the batch so no need
            # to divide by n
            loss.backward()

            total_loss += loss.item() * len(batch)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )
            optimizer.step()

        # evaluate training loss at the end of each epoch
        train_eval_loss, labels, predictions = evaluate(
            model, train, evaluation_loss
        )

        train_accuracy = sum(
            actual == predicted
            for actual, predicted in zip(labels, predictions) 
        ) / len(labels)

        message = (
            f"Epoch {epoch}: "
            f"lr={optimizer.param_groups[0]['lr']:.6g}, "
            f"train_online={total_loss / len(train):.4f}, "
            f"train_eval={train_eval_loss:.4f}, "
            f"train_accuracy={train_accuracy:.4f}"
        )

        if args.fit_subset:
            # this is just a diagnostic experiment to see if model CAN fit closely
            selection_loss = train_eval_loss
        else:
            # Normal experiment: select using validation performance
            validation_loss, _, _ = evaluate(
                model, validation, evaluation_loss
            )
            selection_loss = validation_loss
            message += f", validation={validation_loss:.4f}"

        print(message)

        # train_online is the average loss while parameters are changing
        # train_eval is the training loss at the end of epoch
        # validation is the validation loss
        # for detecting overfitting, we should use train_eval vs validation

        if selection_loss < best_loss:
            best_loss = selection_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0

            # save immediately so an interrupted run retains the best model
            torch.save({
                "model_state": best_state,
                "config": vars(args),
                "best_epoch": best_epoch,
                "best_loss": best_loss,
                "selection_metric": (
                    "train_loss" if args.fit_subset else "validation_loss"
                ),
                "class_names": (
                    ["BAR", "non-BAR"] if args.stage == 1
                    else ["transient", "long-lived"]
                ),
                "split_ids": {
                    name: [example[0] for example in data]
                    for name, data in splits.items()
                },
            }, output)

        else:
            epochs_without_improvement += 1

        if scheduler is not None:
            scheduler.step()

            # prevent further decay below the chosen minimum
            for group in optimizer.param_groups:
                group["lr"] = max(group["lr"], args.min_lr)

        if (
            args.patience
            and epochs_without_improvement >= args.patience
        ):
            print(
                f"Early stopping at epoch {epoch}. "
                f"Best epoch: {best_epoch}, loss: {best_loss:.4f}"
            )
            break
       
    if best_state is None:
        raise RuntimeError("No finite validation loss")

    model.load_state_dict(best_state)

    names = (
        ["BAR", "non-BAR"]
        if args.stage == 1
        else ["transient", "long-lived"]
    )

    # compare experiments using training and validation results.
    # evaluate the test set only when explicitly requested.
    report_splits = {"train": train}

    if not args.fit_subset:
        report_splits["validation"] = validation

        if args.evaluate_test:
            report_splits["test"] = test

    for split_name, data in report_splits.items():
        loss_value, labels, predictions = evaluate(
            model, data, evaluation_loss
        )

        print(
            f"{split_name} results, selected epoch {best_epoch}, "
            f"loss={loss_value:.4f}:"
        )
        print(classification_report(
            labels,
            predictions,
            labels=[0, 1],
            target_names=names,
            digits=4,
            zero_division=0,
        ))

    output = args.output or f"attention-stage{args.stage}.pt"
    Path(output).parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state": best_state,
        "config": vars(args),
        "best_epoch": best_epoch,
        "selection_metric": (
            "train_loss" if args.fit_subset else "validation_loss"
        ),
        "best_loss": best_loss,
        "class_names": names,
        "split_ids": {
            name: [example[0] for example in data]
            for name, data in splits.items()
        },
    }, output)

    print(f"Saved {output}")
    

if __name__ == "__main__":
    main()