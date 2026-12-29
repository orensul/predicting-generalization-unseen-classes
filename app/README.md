# Results app

A Streamlit app that shows the stored results of the three experiments interactively. No GPU needed.

```bash
pip install streamlit altair
streamlit run streamlit_app.py --server.port 8503      # or: ./run.sh
```

| File | Content |
|---|---|
| `streamlit_app.py` | Entry point; sets up the navigation between the pages. |
| `page_experiment1.py` | Experiment 1: how often ImageNet accuracy picks the better weights, per dataset and architecture, and the selection accuracy of every marker. Reads `../experiment1_pretrained_imagenet/results/`. |
| `page_experiment2.py` | Experiment 2: selection accuracy of every marker by ground truth, class split and pair set, and the per-encoder table. Reads `../experiment2_cifar100_unseen_classes/results/`. |
| `page_experiment3.py` | Experiment 3: versions of one architecture on driving data. Switch between nuImages and nuScenes, architecture, class split and k (labelled crops per unseen class); selection accuracy of every selector, its dependence on k, unseen-class accuracy against k with the untrained and raw-pixel controls, and the per-version table. Reads `../experiment3_nuimages_unseen_classes/results/` and `results_nuscenes/`. |
| `page_datasets.py` | Image browser for the datasets of both experiments. Needs the datasets downloaded into `../data/` (see `../data/README.md`). |
| `page_datasets_driving.py` | Crop browser for experiment 3, for nuImages and nuScenes: crops per class for each class split (seen / unseen), a grid of the 64 x 64 crops with filters, and a before / after comparison (camera image with the box, the cut-out box, the 64 x 64 input). Needs the crops in `../data/nuimages_crops/` and `../data/nuscenes_crops/`; the camera view also needs the original images. |
| `run.sh` | Starts the app on port 8503. |
