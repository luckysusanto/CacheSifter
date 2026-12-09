# AI Usage Disclosure

ChatGPT assisted with implementing the self-attention model and refining the report text.

# Attention experiments

Run the commands from the repository root in Bash or Zsh, with the original traces in `../Sources/traces/` and the project's Python environment at `.venv`.


## Initial attention experiment

```text
Configuration:
- Stage: 1
- Traces: ../Sources/traces/*.txt
- Observation window: 20 seconds
- Maximum operations: 2048
- Epochs: 10
- Seed: 42
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: one file
- Hidden size: 16

Dataset:
- Retained files: 29725
- Insufficient follow-up: 304
- Too many operations: 33
- Training: 20807
- Validation: 4459
- Test: 4459

Test results, rounded from the original output:
- Accuracy: 0.81
- BAR precision / recall / F1: 0.82 / 0.91 / 0.86
- Non-BAR precision / recall / F1: 0.76 / 0.59 / 0.67
- Macro F1: 0.77

```

Observations:

- Training loss decreased slightly, from 0.8241 to 0.7833 (possibly slow optimization)
- Validation loss fluctuated and never improved beyond epoch 2 (don't know why, maybe overfitting?)
- Non-BAR recall was substantially lower than BAR recall (could the hidden size be too small?)
- These results do not identify the cause of the errors.

**First hypothesis:**

Updates may be too large (might be bouncing forth and back) or noisy (we compute a gradient from a single file, and different files might produce very different gradients) when processing one file per update.
Compare learning rates 0.001 and 0.0001 with everything else fixed.
Use validation loss as the primary comparison metric.

## Learning-rate experiment

Compared learning rates **0.001** and **0.0001**, keeping the model, file splits, seed, batch size, and ten-epoch budget unchanged.

| Metric                       | LR = 0.001 | LR = 0.0001 |
| ---------------------------- | ---------: | ----------: |
| Selected epoch               |          2 |           1 |
| Selected-model training loss |     0.6982 |      0.7962 |
| Validation loss              |     0.7100 |      0.8097 |
| Validation accuracy          |     80.02% |      77.12% |
| Validation macro F1          |     0.7547 |      0.6896 |
| Validation non-BAR recall    |     56.98% |      39.83% |

To rerun the comparison:

```bash
git switch experiment/attention-learning-rate
set -o pipefail

for learning_rate in 0.001 0.0001
do
  run_dir="results/attention/reruns/learning-rate/lr${learning_rate}/$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$run_dir"
  git rev-parse HEAD > "$run_dir/source-commit.txt"
  git diff HEAD -- mobile-traces > "$run_dir/local-changes.patch"

  .venv/bin/python -u -B mobile-traces/train_attention.py \
    ../Sources/traces/*.txt \
    --stage 1 --epochs 10 --seed 42 --max-operations 2048 \
    --lr "$learning_rate" --output "$run_dir/model.pt" \
    2>&1 | tee "$run_dir/run.log" || break
done
```

This branch keeps the initial linear classifier but makes test evaluation optional. The original initial run above also evaluated the test set. Leave `--evaluate-test` off while comparing configurations.

Training loss isn't decreasing much, which might point to insufficient network capacity. So we replace this (the classifier is just one linear transformation):

```python
self.classifier = nn.Linear(hidden_size, 2)
```

with this:

```python
self.classifier = nn.Sequential(
    nn.Linear(hidden_size, 32),
    nn.ReLU(),
    nn.Linear(32, 2),
)
```

We're basically adding a hidden layer with ReLU to the classifier.

This lets the classifier learn nonlinear combinations of the information in the file vector.

```bash
git switch experiment/attention-mlp-head

run_dir="results/attention/reruns/mlp-head/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"
git rev-parse HEAD > "$run_dir/source-commit.txt"
git diff HEAD -- mobile-traces > "$run_dir/local-changes.patch"

set -o pipefail

.venv/bin/python -u -B mobile-traces/train_attention.py \
  ../Sources/traces/*.txt \
  --stage 1 \
  --epochs 10 \
  --seed 42 \
  --max-operations 2048 \
  --lr 0.001 \
  --output "$run_dir/model.pt" \
  2>&1 | tee "$run_dir/run.log"
```

## Increased classifier capacity

Added a hidden layer with 32 units and ReLU to the classifier, keeping the attention hidden size, features, file splits, seed, batch size, learning rate 0.001, and ten-epoch budget unchanged.

| Metric                        | Linear classifier | Classifier with ReLU |
| ----------------------------- | ----------------: | -------------------: |
| Training loss during epoch 1  |            0.8241 |               0.8065 |
| Training loss during epoch 10 |            0.7833 |               0.7480 |
| Decrease across epochs        |            0.0408 |               0.0585 |
| Selected epoch                |                 2 |                    2 |
| Selected-model training loss  |            0.6982 |               0.6890 |
| Validation loss               |            0.7100 |               0.7022 |
| Validation accuracy           |            80.02% |               80.51% |
| Validation macro F1           |            0.7547 |               0.7562 |
| Validation non-BAR recall     |            56.98% |               55.05% |

Training loss decreased more across the epochs with the larger classifier, so we’ll keep it for now and try minibatches to see whether averaging gradients across several files makes training less noisy and improves performance. Noisy gradients are a possible explanation, but we haven’t established that they’re the main issue yet.

How do we know our classifier is enough? The representation and classifier learn together. The weights of the query, key, and value projections are learned alongside the classifier’s weights to reduce classification loss, which in our case is cross-entropy.

Now we’ll try minibatch training to see whether averaging gradients across several files reduces training loss fluctuations and improves performance.

## Minibatch

```bash
git switch experiment/attention-minibatches

set -o pipefail

for batch_size in 1 8 32
do
  run_dir="results/attention/reruns/batch-search/b${batch_size}/$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$run_dir"

  git rev-parse HEAD > "$run_dir/source-commit.txt"
  git diff HEAD -- mobile-traces > "$run_dir/local-changes.patch"

  .venv/bin/python -u -B mobile-traces/train_attention.py \
    ../Sources/traces/*.txt \
    --stage 1 \
    --epochs 10 \
    --seed 42 \
    --split-seed 42 \
    --max-operations 2048 \
    --lr 0.001 \
    --batch-size "$batch_size" \
    --output "$run_dir/model.pt" \
    2>&1 | tee "$run_dir/run.log" || break
done
```

What changed:

- Training loss is decreasing more steadily now, which supports our hypothesis that single-file gradients might have been too noisy.
- Training loss decreased substantially. How does that translate into changes in classification metrics? Smaller cross-entropy loss means better probabilities for the correct classes on average, but not necessarily better accuracy.
- There’s no clear sign of overfitting at the selected checkpoint, so would increasing network capacity again be a reasonable next experiment? Maybe add more layers, or separately test whether new input features help?

## Configurable classifier width + longer training (more epochs)

```bash
git switch experiment/attention-capacity-larger-duration

set -o pipefail

for epoch_budget in 10 20
do
  run_dir="results/attention/reruns/capacity-search/h64-e${epoch_budget}/$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$run_dir"

  git rev-parse HEAD > "$run_dir/source-commit.txt"
  git diff HEAD -- mobile-traces > "$run_dir/local-changes.patch"

  .venv/bin/python -u -B mobile-traces/train_attention.py \
    ../Sources/traces/*.txt \
    --stage 1 \
    --classifier-size 64 \
    --epochs "$epoch_budget" \
    --seed 42 \
    --split-seed 42 \
    --max-operations 2048 \
    --lr 0.001 \
    --batch-size 32 \
    --output "$run_dir/model.pt" \
    2>&1 | tee "$run_dir/run.log" || break
done
```

| Configuration       | Selected training loss | Validation loss | Validation macro F1 |
| ------------------- | ---------------------: | --------------: | ------------------: |
| 32 units, 10 epochs |                 0.4398 |          0.4426 |          **0.7722** |
| 64 units, 10 epochs |                 0.4382 |          0.4431 |              0.7680 |
| 64 units, 20 epochs |             **0.4302** |      **0.4327** |              0.7711 |

Still no clear sign of overfitting!

So the question is: is our model even capable of fitting a small set of training examples very closely? If it isn't, insufficient capacity is one possible explanation, but optimization difficulties or identical inputs with conflicting labels could also be responsible.

So we reduce the number of training examples to make the experiment faster and train for more epochs to see whether the model can achieve very low training loss on that subset. We should be able to determine whether it can fit *both* classes closely!

This will inform our next step: investigate capacity and optimization if it struggles, or investigate why fitting the full dataset is harder if it succeeds.

## Small Random Subset

256 randomly selected files for 200 epochs. For the 2,000-epoch run, change `--epochs 200` to `--epochs 2000` and `random256-h64-e200` to `random256-h64-e2000`. This is a training-only diagnostic, not a validation or test result.

```bash
git switch experiment/attention-small-fit

run_dir="results/attention/reruns/small-fit/random256-h64-e200/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"

git rev-parse HEAD > "$run_dir/source-commit.txt"
git diff HEAD -- mobile-traces > "$run_dir/local-changes.patch"

set -o pipefail

.venv/bin/python -u -B mobile-traces/train_attention.py \
  ../Sources/traces/*.txt \
  --stage 1 \
  --classifier-size 64 \
  --fit-subset 256 \
  --epochs 200 \
  --seed 42 \
  --split-seed 42 \
  --max-operations 2048 \
  --lr 0.001 \
  --batch-size 32 \
  --output "$run_dir/model.pt" \
  2>&1 | tee "$run_dir/run.log"
```

|Epoch|Training loss|Training accuracy|
|---|--:|--:|
|1|0.6017|68.36%|
|50|0.4131|82.03%|
|100|0.3920|82.03%|
|195|**0.3698**|**84.38%**|

Still struggling to fit the subset closely. The loss decreased from 0.6017 to 0.3698, but progress became slow.

|Metric|200 epochs|2,000 epochs|
|---|--:|--:|
|Selected epoch|195|1,986|
|Training loss|0.3698|**0.2103**|
|Training accuracy|84.38%|**93.36%**|
|Non-BAR recall|56.79%|**82.72%**|
|Misclassified training files|40|**17**|

The loss continued decreasing over the longer run:

```text
Epoch 200:   0.3704
Epoch 600:   0.3242
Epoch 1000:  0.2849
Epoch 1800:  0.2362
Epoch 2000:  0.2147
```

The training duration seems to be an issue.

## Can we reach this loss decrease faster?

We now have evidence that training loss is decreasing slowly under the current setup. Maybe using SGD with momentum and learning-rate decay would help us reach a lower training loss within the same epoch budget?

SGD with momentum and learning-rate decay maybe?

Reproduction note: the saved source commit `7237ffd1` on `experiment/attention-small-fit` does not contain the optimizer and scheduler options. The command below uses `experiment/attention-batchnorm` with BN disabled. Its batch implementation is newer, so this reruns the comparison but does not exactly reproduce the historical scores below.

```bash
git switch experiment/attention-batchnorm

set -o pipefail

for mode in adam-fixed adam-decay sgd-decay
do
  optimizer_name="adam"
  learning_rates=(0.0003 0.001 0.003)
  decay_args=()

  if [ "$mode" != "adam-fixed" ]
  then
    decay_args=(--lr-decay)
  fi

  if [ "$mode" = "sgd-decay" ]
  then
    optimizer_name="sgd"
    learning_rates=(0.001 0.01 0.1)
  fi

  for learning_rate in "${learning_rates[@]}"
  do
    run_dir="results/attention/reruns/optimizer-full/${mode}-lr${learning_rate}/$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$run_dir"

    git rev-parse HEAD > "$run_dir/source-commit.txt"
    git diff HEAD -- mobile-traces > "$run_dir/local-changes.patch"

    .venv/bin/python -u -B mobile-traces/train_attention.py \
      ../Sources/traces/*.txt \
      --stage 1 \
      --classifier-size 64 \
      --epochs 20 \
      --seed 42 \
      --split-seed 42 \
      --max-operations 2048 \
      --batch-size 32 \
      --optimizer "$optimizer_name" \
      --momentum 0.9 \
      --lr "$learning_rate" \
      "${decay_args[@]}" \
      --decay-step 5 \
      --decay-gamma 0.5 \
      --output "$run_dir/model.pt" \
      2>&1 | tee "$run_dir/run.log" || break 2
  done
done
```

|Setup|Initial LR|Training evaluation loss|Validation loss|Validation accuracy|Macro F1|
|---|--:|--:|--:|--:|--:|
|Adam, fixed LR|0.001|0.4302|0.4327|81.59%|0.7711|
|**Adam + decay**|**0.003**|**0.4226**|**0.4296**|**81.92%**|**0.7723**|
|SGD + momentum + decay|0.1|0.4544|0.4616|79.75%|0.7503|

Adam with learning-rate decay performed best among the configurations tested under our 20-epoch budget. We therefore use it in subsequent experiments.

## Batch Normalization

Data flow path:

```text
operations -> Q/K/V layers -> attention -> averaging -> Linear -> BN -> ReLU -> Linear
```

During training, both the attention weights and the first classifier layer change. Therefore, the values reaching BN can change even for the same file.

For example, after an update, attention might give more weight to repeated reads. That changes the file vector, which changes the first linear layer’s output.

Maybe BN can help make optimization smoother here.

```bash
git switch experiment/attention-batchnorm

set -o pipefail

for mode in no-bn bn
do
  bn_args=()

  if [ "$mode" = "bn" ]
  then
    bn_args=(--batch-norm)
  fi

  run_dir="results/attention/reruns/batchnorm/${mode}/$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$run_dir"

  git rev-parse HEAD > "$run_dir/source-commit.txt"
  git diff HEAD -- mobile-traces > "$run_dir/local-changes.patch"

  .venv/bin/python -u -B mobile-traces/train_attention.py \
    ../Sources/traces/*.txt \
    --stage 1 \
    --classifier-size 64 \
    --epochs 20 \
    --seed 42 \
    --split-seed 42 \
    --max-operations 2048 \
    --batch-size 32 \
    --optimizer adam \
    --lr 0.003 \
    --lr-decay \
    --decay-step 5 \
    --decay-gamma 0.5 \
    "${bn_args[@]}" \
    --output "$run_dir/model.pt" \
    2>&1 | tee "$run_dir/run.log" || break
done
```

|Metric|Without BN|With BN|
|---|--:|--:|
|Selected epoch|19|20|
|Training evaluation loss at epoch 20|**0.4247**|0.4358|
|Best validation loss|**0.4304**|0.4452|
|Validation accuracy|**81.90%**|81.72%|
|Validation macro F1|**0.7716**|0.7671|
|Validation non-BAR recall|**56.02%**|54.50%|

## Stage 1 long run with class weights

BN did not improve validation loss in this comparison, so we leave it disabled and allow more training time. We train for up to 100 epochs, stop after 10 epochs without improvement in validation loss, and keep the checkpoint with the lowest validation loss.

For the final configuration, we also use class weights to give more weight to the less frequent class during training. The weights are calculated from the training split. Evaluation and checkpoint selection still use unweighted cross-entropy.

Stage 1 predicts BAR versus non-BAR using the first 20 seconds.

```bash
git switch experiment/attention-class-weights

set -o pipefail

run_dir="results/attention/stage1-class-weights/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"

git rev-parse HEAD > "$run_dir/source-commit.txt"
git diff HEAD -- mobile-traces > "$run_dir/local-changes.patch"

caffeinate -i .venv/bin/python -u -B mobile-traces/train_attention.py \
  ../Sources/traces/*.txt \
  --stage 1 \
  --classifier-size 64 \
  --epochs 100 \
  --seed 42 \
  --split-seed 42 \
  --max-operations 2048 \
  --batch-size 32 \
  --optimizer adam \
  --lr 0.003 \
  --lr-decay \
  --decay-step 5 \
  --decay-gamma 0.5 \
  --min-lr 0.000375 \
  --patience 10 \
  --class-weights \
  --output "$run_dir/model.pt" \
  2>&1 | tee "$run_dir/run.log"
```

## Stage 2 long run with class weights

Now we use the same setup for stage 2: transient versus long-lived, using the first 60 seconds. This is a separate model trained on files labeled non-BAR, not on stage-1 predictions. Class weights are calculated from the stage-2 training split.

```bash
git switch experiment/attention-class-weights

set -o pipefail

run_dir="results/attention/stage2-class-weights/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"

git rev-parse HEAD > "$run_dir/source-commit.txt"
git diff HEAD -- mobile-traces > "$run_dir/local-changes.patch"

caffeinate -i .venv/bin/python -u -B mobile-traces/train_attention.py \
  ../Sources/traces/*.txt \
  --stage 2 \
  --classifier-size 64 \
  --epochs 100 \
  --seed 42 \
  --split-seed 42 \
  --max-operations 2048 \
  --batch-size 32 \
  --optimizer adam \
  --lr 0.003 \
  --lr-decay \
  --decay-step 5 \
  --decay-gamma 0.5 \
  --min-lr 0.000375 \
  --patience 10 \
  --class-weights \
  --output "$run_dir/model.pt" \
  2>&1 | tee "$run_dir/run.log"
```

The logs and source-commit files are under [results/attention](../results/attention) on `experiment/attention-class-weights`. Historical checkpoints under `results/attention` remain ignored by Git. Both final class-weighted checkpoints are now included under [checkpoints/attention](../checkpoints/attention/README.md), with a small demo and commands to reproduce validation results or evaluate the saved test split without retraining.
