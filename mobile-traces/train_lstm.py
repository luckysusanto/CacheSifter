import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

STAGES = {
    1: {'K': 20, 'target': 'is_BAR'}, 
    2: {'K': 60, 'target': 'is_LL'}
}
COLS = [
    'read_size',
    'read_count',
    'write_size',
    'write_count'
]
SPLITS = [
    'train', 'val', 'test'
]
FILE_KEY = ['inode']
eps = 1e-6

# [TO NICK]: Change this to MLP
class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, n_static, output_size = 1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.classifier = nn.Linear(hidden_size + n_static, output_size) 

    def forward(self, x, static):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        last = out[:, -1, :]
        z = torch.cat([last, static], dim = 1)
        return self.classifier(z).squeeze(1)

def metric(pred, y, cls):
    tp = ((pred == cls) & (y == cls)).sum().item()
    fp = ((pred == cls) & (y != cls)).sum().item()
    fn = ((pred != cls) & (y == cls)).sum().item()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1

def get_metric(logits, y):
    pred = (logits > 0).float()
    precision, recall, f1 = metric(pred, y, 1)
    neg_precision, neg_recall, neg_f1 = metric(pred, y, 0)

    return {
        'acc': (pred == y).float().mean().item(),
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'neg_precision': neg_precision,
        'neg_recall': neg_recall,
        'neg_f1': neg_f1,
        'macro_f1': (f1 + neg_f1)/2
    }

def load_traces(data_dir, K):
    # cut to first K seconds
    paths = sorted(Path(data_dir).glob('*.csv'))
    frames = []
    for path in paths:
        df = pd.read_csv(path, dtype={'is_BAR': bool, 'is_LL': bool})
        df = df[df['k'] < K]
        df.insert(0, 'trace', path.stem)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

# [TO NICK]: I needed the variable 'static' because that's an additional feature
# For you, it probably should be changed to the '+6' part of the 'K+6'
def handle_data(stage, strat, data_dir):
    K, target = STAGES[stage]['K'], STAGES[stage]['target']
    df = load_traces(data_dir, K)
    if stage == 2:
        df = df[~df['is_BAR']]
    df = df.sort_values(['trace', 'inode', 'k'])

    rows_per_file = df.groupby(['trace', 'inode']).size()

    if strat == 'delta':
        feats = df[COLS]
    elif strat == 'cumulative':
        feats = df.groupby(['trace', 'inode'])[COLS].cumsum()
    n_files = len(rows_per_file)
    # log(1+x)
    X = np.log1p(feats.to_numpy(np.float32)).reshape(n_files, K, len(COLS))

    per_file = df.groupby(['trace', 'inode'], sort=True).agg(
        file_size=('file_size', 'max'),
        y=(target, 'first')
    )
    static = np.log1p(per_file[['file_size']].to_numpy(np.float32))
    y = per_file['y'].to_numpy(np.float32)

    return X, static, y, per_file

# take from Ali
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

def make_split(per_file, y, seed):
    examples = list(zip(range(len(per_file)), per_file.index, y.astype(int).tolist()))
    train, val, test = split_examples(examples, seed)

    split = np.zeros(len(per_file), dtype=object)
    for split_name, part in zip(SPLITS, (train, val, test)):
        split[[i for i, _, _ in part]] = split_name
    return split

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--data-dir', required=True, help='folder with the trace .csv files'
    )
    ap.add_argument(
        '--stage', type=int, choices=[1, 2]
    )
    ap.add_argument(
        '--epochs', type=int
    )
    ap.add_argument(
        '--hidden', type=int
    )
    ap.add_argument(
        '--layers', type=int
    )
    ap.add_argument(
        '--lr', type=float
    )
    ap.add_argument(
        '--seed', type=int
    )
    ap.add_argument(
        '--batch-size', type=int, default=16
    )
    # [TO NICK]: you may need to add some arguments for weight decay and stuff
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    X, static, y, per_file = handle_data(
        stage = args.stage,
        strat = 'delta',
        data_dir = args.data_dir
    )
    split = make_split(per_file, y, args.seed)
    idx = {
        s: split == s for s in SPLITS
    }

    # normalize with train statistiics
    x_mean = X[idx['train']].reshape(-1, X.shape[2]).mean(0)
    x_std = X[idx['train']].reshape(-1, X.shape[2]).std(0) + eps
    X = (X - x_mean)/x_std
    s_mean = static[idx['train']].mean(0)
    s_std = static[idx['train']].std(0) + eps
    static = (static - s_mean)/s_std

    t = {
        s: TensorDataset(torch.tensor(X[idx[s]]), torch.tensor(static[idx[s]]), torch.tensor(y[idx[s]]))
            for s in SPLITS
    }
    # already grouped per inode, so, shuffle
    train_dl = DataLoader(
        t['train'],
        batch_size=args.batch_size,
        shuffle=True
    )
    eval_dl = {
        s: DataLoader(t[s], batch_size=1024) for s in SPLITS
    }

    model = LSTMClassifier(
        input_size = X.shape[2],
        hidden_size = args.hidden,
        num_layers = args.layers,
        n_static = static.shape[1]
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Class imbalance... let's just use pos_weight
    n_pos = y[idx['train']].sum()
    pos_weight = torch.tensor(
        (len(y[idx['train']]) - n_pos)/max(n_pos, 1),
        device=device
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def evaluate(split_name):
        model.eval()
        logits, ys = [], []
        with torch.no_grad():
            for xb, sb, yb in eval_dl[split_name]:
                logits.append(model(xb.to(device), sb.to(device)))
                ys.append(yb.to(device))
            logits, ys = torch.cat(logits), torch.cat(ys)
            return loss_fn(logits, ys).item(), get_metric(logits, ys)

    best_loss, best_state = float("inf"), None
    for epoch in range(1, args.epochs+1):
        model.train()
        for xb, sb, yb in train_dl:
            xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb, sb), yb)
            loss.backward()
            # only handling exploding gradient
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # will add residual stream if vanishing gradient happen

            opt.step()

        val_loss, val_metric = evaluate('val')
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
        if epoch % 10 == 0:
            print(f"Epoch {epoch} | train loss = {evaluate('train')[0]:.3f} | eval loss = {val_loss:.3f}")

    model.load_state_dict(best_state)
    _, test_m = evaluate('test')
    majority_acc = max(y[idx['test']].mean(), 1 - y[idx['test']].mean())

    print(f"""\
Test             : {test_m}
Majority Accuracy: {majority_acc:.3f}
""")

if __name__ == '__main__':
    # sample use: 
    # Stage 1: BAR vs not BAR (first 20 s)
    # python train_lstm.py --data-dir ./traces --stage 1 --epochs 100 --hidden 64 --layers 1 --lr 1e-3 --seed 42

    # Stage 2: long-living vs transient (first 60 s, non-BAR files only)
    # python train_lstm.py --data-dir ./traces --stage 2 --epochs 100 --hidden 64 --layers 1 --lr 1e-3 --seed 42
    main()
