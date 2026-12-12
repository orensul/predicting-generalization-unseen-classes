# Analysis

Both scripts read `../results/` and need no GPU.

| File | What it does |
|---|---|
| `analyze_pretrained.py` | For every marker and sampling setting: over the (architecture, dataset) pairs, how often the weight version with the larger marker has the higher probe accuracy. Prints the table and writes `../results/selection_<target>.csv`. `--target paper_mean` (default) or `--target std` chooses the probe recipe. |
| `sanity_accuracy.py` | Checks the premise: V2 has higher ImageNet accuracy in every architecture, yet how often does it transfer better? Reports this per dataset and per architecture, and for pairs whose gap exceeds probe-seed noise. |

Reading the table of `analyze_pretrained.py`: `selection_acc` is the pairwise selection accuracy in
percent, `n` the number of pairs where the marker differs between versions, `frac_V2_larger` how often
the marker prefers V2. `imagenet_top1` is the source-accuracy baseline. For NC1 the opposite direction
(lower = better) scores 100 minus the value shown.
