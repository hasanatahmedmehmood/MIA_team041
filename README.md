# Reproducing the Best Leaderboard Result

The best submission was produced by `attack_rmia.py`.

## Requirements

```
torch
torchvision
scikit-learn
pandas
numpy
```

## How to run

Make sure `pub.pt`, `priv.pt`, and `model.pt` are in the same directory as the script, then run:

```bash
python attack_rmia.py
```

This trains 64 reference models (100 epochs each, ResNet-18) on random 50% subsets of the public data, computes offline likelihood-ratio scores for the private points, and writes the result to `submission.csv`.

## Key settings

| Parameter | Value |
|-----------|-------|
| `N_SHADOW` | 64 |
| `SHADOW_EPOCHS` | 100 |
| `SHADOW_FRAC` | 0.5 |
| `GAMMA` | 1.0 |
| `SEED` | 42 |

