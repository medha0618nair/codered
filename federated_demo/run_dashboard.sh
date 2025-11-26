#!/bin/bash

# Dashboard Runner Script

cd /Users/apple/Desktop/CODERED/federated_demo

echo "=========================================="
echo "📊 Starting Federated Learning Dashboard"
echo "=========================================="
echo ""
echo "Dashboard will open at: http://localhost:8501"
echo "Press Ctrl+C to stop"
echo ""

/Users/apple/Desktop/CODERED/.venv/bin/streamlit run dashboard.py
