# Linear probing on the downstream datasets

| File | What it does |
|---|---|
| `download_data.py` | Downloads the 7 datasets into `../../data/pretrained/`: Flowers-102, Stanford Cars, Oxford Pets, Food-101, DTD and HAM10000 from Hugging Face parquet mirrors, FGVC-Aircraft through torchvision. |
| `pt_data.py` | Loads each dataset with its official train / test split and returns image sources and labels. HAM10000 is re-split 80 / 20 by lesion, because the mirror's own splits share images. |
| `extract_probe.py` | For one architecture and one weight version: extracts frozen penultimate features on every dataset, trains the linear probes, and writes `../results/<arch>__<version>.json`. |
| `run_all_probes.sh` | Runs `extract_probe.py` for all 50 encoders, spread over 8 GPUs. Logs go to `../logs/`. |

## The probes

A linear classifier on frozen features, trained on the train split and scored on the test split.

| Recipe | Details | Key in the JSON |
|---|---|---|
| paper | raw features, Adam, learning rate 0.1, 50 epochs, batch 256, mean of 3 seeds. Follows the description in Chou et al.; this is the ground truth used in the main results. | `paper_mean`, `paper_seeds` |
| std | standardised features, Adam, learning rate 1e-3, cosine schedule, 50 epochs, batch 256, 1 seed. The probe of experiment 2, used as a robustness check. | `std` |

```bash
python extract_probe.py --arch resnet50 --version V1 --gpu 0
```

Datasets already present in the output JSON are skipped, so the script can be resumed.
