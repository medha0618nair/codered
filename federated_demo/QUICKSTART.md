# 🔐 Quick Start Guide - Federated Learning System

## **Option 1: Run Everything in Terminal (Simplest)**

### Copy & Paste This:
```bash
cd /Users/apple/Desktop/CODERED/federated_demo && /Users/apple/Desktop/CODERED/.venv/bin/python run_all.py
```

That's it! The script will:
- ✅ Generate synthetic training data
- ✅ Initialize 3 clients
- ✅ Run 5 federated learning rounds
- ✅ Apply differential privacy
- ✅ Display results in console
- ✅ Save to `fl_history.json`

---

## **Option 2: Use Shell Scripts (Even Easier)**

### Run Federated Learning:
```bash
bash /Users/apple/Desktop/CODERED/federated_demo/run_fl.sh
```

### Then View Dashboard:
```bash
bash /Users/apple/Desktop/CODERED/federated_demo/run_dashboard.sh
```

---

## **Option 3: VS Code Terminal**

Open VS Code and press `` Ctrl+` `` to open terminal, then:

```bash
cd /Users/apple/Desktop/CODERED/federated_demo
/Users/apple/Desktop/CODERED/.venv/bin/python run_all.py
```

---

## **What You'll See**

```
============================================================
🔐 Federated Learning Prototype
Based on Health-FedNet & Differential Privacy FL
============================================================

📊 Configuration:
   Device: cpu
   Clients: 3
   Rounds: 5
   Privacy (ε): 1.0
   Clipping norm (C): 1.0

[Setup] Preparing non-IID data...
[Data] Generating synthetic data...
[Setup] Initializing global model...
[Setup] Initializing server...
[Setup] Initializing 3 clients...
   ✓ Client 0 initialized
   ✓ Client 1 initialized
   ✓ Client 2 initialized

============================================================
Federated Learning Round 1
============================================================
[Round 1] Clients training locally...
  Client 0: Loss = 2.2224
  Client 1: Loss = 2.2048
  Client 2: Loss = 2.2133
[Round 1] Clients evaluating and generating DP updates...
  Client 0: Accuracy = 0.0800
  Client 1: Accuracy = 0.0850
  Client 2: Accuracy = 0.1200
[Round 1] Server aggregating updates...
[Round 1] Adaptive weights: ['0.3283', '0.3300', '0.3417']
[Round 1] Server evaluating global model...
  Global Model Accuracy: 0.0860

... (more rounds) ...

============================================================
✅ Federated Learning Complete
============================================================
Final Global Accuracy: 0.1000
Final Client Accuracies: ['0.0950', '0.0550', '0.1050']
Final Adaptive Weights: ['0.3366', '0.3234', '0.3400']

📁 Results saved to: fl_history.json

============================================================
🎉 Ready to visualize! Run dashboard.py to see results
============================================================
```

---

## **View Results in Dashboard**

After running federated learning, open another terminal and run:

```bash
cd /Users/apple/Desktop/CODERED/federated_demo
/Users/apple/Desktop/CODERED/.venv/bin/streamlit run dashboard.py
```

This opens an interactive dashboard at `http://localhost:8501` with:
- 📊 Global accuracy trends
- 👥 Client performance metrics
- 🎯 Adaptive weight visualization
- 🔐 Privacy analysis

---

## **Modify Parameters**

Edit `run_all.py` at the bottom (line ~450):

```python
if __name__ == "__main__":
    server, clients, history = main(
        num_rounds=10,          # Change number of rounds
        num_clients=5,          # Change number of clients
        epsilon=2.0,            # Higher = weaker privacy, better accuracy
        clipping_norm=1.5,      # Gradient clipping threshold
        batch_size=64           # Training batch size
    )
```

Then run: `/Users/apple/Desktop/CODERED/.venv/bin/python run_all.py`

---

## **All Files Included**

```
federated_demo/
├── run_all.py           ⭐ MAIN: All-in-one runner
├── run_fl.sh            ⭐ Shell script to run
├── run_dashboard.sh     ⭐ Shell script for dashboard
├── fed_main.py          (Original modular version)
├── client.py            (Client implementation)
├── server.py            (Server with aggregation)
├── model.py             (Neural network)
├── dp_utils.py          (Privacy utilities)
├── dashboard.py         (Streamlit dashboard)
├── fl_history.json      (Results)
├── requirements.txt     (Dependencies)
└── README.md            (Documentation)
```

---

## **Easiest One-Liner**

```bash
cd /Users/apple/Desktop/CODERED/federated_demo && /Users/apple/Desktop/CODERED/.venv/bin/python run_all.py && echo "✅ Done! Run: /Users/apple/Desktop/CODERED/.venv/bin/streamlit run dashboard.py"
```

---

## **Troubleshooting**

If you get "command not found":
- Make sure you use the full path: `/Users/apple/Desktop/CODERED/.venv/bin/python`
- Don't use just `python` (it won't work)

---

**That's it! You're ready to go! 🚀**
