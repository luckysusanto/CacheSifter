# To train LSTM

## Stage 1: BAR vs not BAR (first 20s)

```
python train_lstm.py --data-dir ./traces --stage 1 --epochs 100 --hidden 64 --layers 1 --lr 1e-3 --seed 42
```

## Stage 2: long-living vs transient (first 60s, non-BAR files only)


```
python train_lstm.py --data-dir ./traces --stage 2 --epochs 100 --hidden 64 --layers 1 --lr 1e-3 --seed 42
```
