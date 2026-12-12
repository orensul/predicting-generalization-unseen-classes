"""Entry point: results of both experiments and a dataset viewer.
  streamlit run streamlit_app.py --server.port 8503"""
import os
import streamlit as st
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
st.set_page_config(page_title="Predicting generalization to unseen classes", layout="wide")
pg = st.navigation({
    "Results": [st.Page(os.path.join(HERE, "page_experiment1.py"), title="Experiment 1: pretrained ImageNet models", url_path="experiment-1", default=True),
                st.Page(os.path.join(HERE, "page_experiment2.py"), title="Experiment 2: our CIFAR-100 encoders", url_path="experiment-2")],
    "Data": [st.Page(os.path.join(HERE, "page_datasets.py"), title="Dataset viewer", url_path="datasets")],
})
pg.run()
