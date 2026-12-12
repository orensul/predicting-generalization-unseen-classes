#!/bin/bash
# Start the results app on port 8503 (localhost only).
cd "$(dirname "$0")" && exec streamlit run streamlit_app.py --server.port 8503
