# Results of experiment 1

| Files | Written by | Content |
|---|---|---|
| `<arch>__<V1 or V2>.json` (50) | `linear_probing/extract_probe.py` | weight name, input size, feature width, torchvision ImageNet top-1, and probe accuracy on each of the 7 datasets (`paper_mean`, `paper_seeds`, `std`, sample counts) |
| `<arch>__<V>.imnet.json` (50) | `markers/imagenet_markers.py` | markers in the three sampling settings, and ImageNet top-1 measured with this preprocessing |
| `<arch>__<V>.imnet2.json` (50) | `markers/imagenet_markers_extra.py` | the same markers plus NC1 and numerical rank at 10% |
| `selection_paper_mean.csv`, `selection_std.csv` | `analysis/analyze_pretrained.py` | selection accuracy of every marker, overall and per dataset, for the two probe recipes |
| `analysis_paper_mean.txt`, `analysis_std.txt` | `analysis/analyze_pretrained.py` | its printed output |
