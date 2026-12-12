# Results app

A Streamlit app that shows the stored results of both experiments interactively. No GPU needed.

```bash
pip install streamlit altair
streamlit run streamlit_app.py --server.port 8503      # or: ./run.sh
```

| File | Content |
|---|---|
| `streamlit_app.py` | Entry point; sets up the navigation between the three pages. |
| `page_experiment1.py` | Experiment 1: how often ImageNet accuracy picks the better weights, per dataset and architecture, and the selection accuracy of every marker. Reads `../experiment1_pretrained_imagenet/results/`. |
| `page_experiment2.py` | Experiment 2: selection accuracy of every marker by ground truth, class split and pair set, and the per-encoder table. Reads `../experiment2_cifar100_unseen_classes/results/`. |
| `page_datasets.py` | Image browser for the datasets of both experiments. Needs the datasets downloaded into `../data/` (see `../data/README.md`). |
| `run.sh` | Starts the app on port 8503. |
