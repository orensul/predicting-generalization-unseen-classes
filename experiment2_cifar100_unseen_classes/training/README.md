# Training the vision encoders

| File | What it does |
|---|---|
| `common.py` | Shared pieces: the list of architectures, recipes, seeds and splits; creation of the class splits; loading the images of a set of classes onto the GPU; building a model with a new classification head. Model definitions come from `../../external/ood-generalization-geometry/models` (run `../../setup_external.sh`). |
| `splits.json` | The three class splits (seen and unseen class ids) and the fine-to-superclass map. Fixed; `common.make_splits()` only recreates it if the file is missing. |
| `train_subset.py` | Trains one encoder on the seen classes of one split, then caches its penultimate features for the seen and unseen classes. |
| `launch.py` | Runs all 108 training jobs, 2 at a time on each of 8 GPUs. Finished runs are skipped. Logs go to `../logs/`. |
| `launch_grid.py` | Follow-up design, trained but not analysed yet: ResNet18 with AdamW on a learning-rate x weight-decay grid (4 x 4 x 3 seeds x 3 splits, 200 epochs), so that source accuracy is nearly equal across encoders. Features go to `../runs_grid/`. |

## Training recipes

All runs: 100 epochs, batch 128, random crop (padding 4) and horizontal flip, cosine learning-rate
schedule, mixed precision. The data stays on the GPU and augmentation is done there.

| Recipe | Details |
|---|---|
| R1 (basic) | SGD, momentum 0.9, learning rate 0.1, weight decay 5e-4, cross-entropy |
| R2 (strong) | R1 plus label smoothing 0.1 and, per batch, mixup (alpha 0.2) or cutmix (alpha 1.0) with equal probability |
| G (grid, `launch_grid.py`) | AdamW with the given learning rate and weight decay, plain cross-entropy, 200 epochs, no checkpoint saved |

```bash
python train_subset.py --split S1 --arch ResNet18 --recipe R1 --seed 0
```

## Output of one run: `../runs/<split>_<arch>_<recipe>_s<seed>/`

| File | Content |
|---|---|
| `final.pt` | model weights |
| `train_log.json` | arguments, loss and seen-class test accuracy every 10 epochs, final seen-class train and test accuracy |
| `features.npz` | penultimate features (input of the last linear layer, no augmentation) and labels for: seen-class train, seen-class test (plus logits), unseen-class train, unseen-class test |

Everything downstream (probes, markers) reads `features.npz` only.
