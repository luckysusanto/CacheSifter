# Final attention checkpoints


| Checkpoint  | Task                   |
| ----------- | ---------------------- |
| `stage1.pt` | BAR / non-BAR          |
| `stage2.pt` | transient / long-lived |
## Setup and demo

Run these commands from the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r mobile-traces/requirements-attention.txt
.venv/bin/python mobile-traces/demo.py
```

## Reproduce the reported scores

The commands below assume the`.txt` files are in `../Sources/traces/`. Change `--traces-dir` if needed

The directory must contain `candycrush2h.txt`, `chrome2h.txt`, `earth2h.txt`,
`facebook2h.txt`, `firefox2h.txt`, `map2h.txt`, `tiktok2h.txt`, `twitter2h.txt`,
`youtube2h.txt` and `zombie2h.txt`.

```bash
.venv/bin/python -u mobile-traces/evaluate_attention.py \
  checkpoints/attention/stage1.pt \
  --traces-dir ../Sources/traces --split validation

.venv/bin/python -u mobile-traces/evaluate_attention.py \
  checkpoints/attention/stage2.pt \
  --traces-dir ../Sources/traces --split validation
```

