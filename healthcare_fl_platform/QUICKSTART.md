═════════════════════════════════════════════════════════════════════════════
                     🏥 HEALTHCARE FL PLATFORM
                  Privacy-Preserving Federated Learning
═════════════════════════════════════════════════════════════════════════════

✨ QUICK START GUIDE

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 PREREQUISITES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✓ Python 3.9+
✓ Node.js 16+
✓ npm or yarn

Check installation:
  python3 --version
  node --version
  npm --version

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🚀 SETUP (First Time Only)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Run the automated setup script:

  chmod +x setup.sh
  ./setup.sh

This will:
  ✓ Create Python virtual environment
  ✓ Install backend dependencies (PyTorch, FastAPI, etc.)
  ✓ Install frontend dependencies (React, Recharts, Vite)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚡ RUN THE PLATFORM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

You need TWO terminals (or use tmux/screen):

TERMINAL 1 - Backend Server:
─────────────────────────────
  cd backend
  source venv/bin/activate
  python app.py

  Expected output:
    INFO:     Uvicorn running on http://0.0.0.0:8000
    Press CTRL+C to quit

TERMINAL 2 - Frontend Development Server:
──────────────────────────────────────────
  cd frontend
  npm run dev

  Expected output:
    ➜  Local:   http://localhost:5173/
    ➜  Press q + enter to quit


TERMINAL 3 (Optional) - Quick Tests:
────────────────────────────────────
  # Test backend API
  curl http://localhost:8000/health

  # Upload model
  curl -X POST http://localhost:8000/upload-model \
    -F "file=@model.pt" \
    -F "hospital_name=Mayo Clinic" \
    -F "accuracy=0.85" \
    -F "dataset_size=5000"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🌐 OPEN IN BROWSER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Once both servers are running, open:

  🖥️  Frontend:        http://localhost:5173
  📖 API Docs:        http://localhost:8000/docs
  ❤️  Health Check:   http://localhost:8000/health

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎯 WHAT YOU CAN DO
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1️⃣  🏥 Hospital Upload Page
    → Upload locally trained models from hospitals
    → Provide accuracy and dataset size
    → View upload history

2️⃣  📊 Global Model Dashboard
    → Monitor global model accuracy
    → See adaptive weights per hospital (pie chart)
    → View client performance (bar chart)
    → Trigger model aggregation round
    → Track privacy budget (ε, σ, C)

3️⃣  🩺 Doctor Assistant
    → Enter patient vitals (BP, glucose, heart rate, etc.)
    → Get AI risk predictions:
       - Heart Disease Risk (Low/Medium/High)
       - Diabetes Risk (%)
       - Sepsis Risk (%)
    → View risk comparison charts

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🔐 KEY FEATURES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✅ Differential Privacy
   • Gradient clipping: ||g|| ≤ C
   • Gaussian noise: σ = √(2ln(1.25/δ)) × C / ε
   • Configurable privacy budget

✅ Adaptive Aggregation (Health-FedNet)
   • Quality-based weighting: w_i = exp(accuracy_i) / Σ exp(accuracy_j)
   • Better hospitals contribute more

✅ Multi-Task Prediction
   • Heart Disease Risk
   • Diabetes Risk
   • Sepsis Risk

✅ Hospital-Grade UI
   • Professional medical design
   • Deep blue + teal color scheme
   • Real-time dashboards
   • Interactive charts

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📁 PROJECT STRUCTURE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

healthcare_fl_platform/
├── backend/
│   ├── app.py                    # FastAPI server
│   ├── dp_utils.py               # Differential Privacy
│   ├── federated_server.py       # Server aggregation
│   ├── federated_client.py       # Client training
│   ├── models/
│   │   └── healthcare_model.py   # Neural network
│   ├── requirements.txt
│   └── venv/                     # Virtual environment
├── frontend/
│   ├── src/
│   │   ├── pages/                # React pages
│   │   ├── styles/               # Theme & styling
│   │   └── App.jsx
│   ├── index.html
│   ├── package.json
│   └── node_modules/
├── setup.sh                      # Automated setup
├── run_backend.sh
├── run_frontend.sh
└── README.md

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🐛 TROUBLESHOOTING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

❌ "Address already in use :8000"
   → Kill the process: lsof -i :8000 | grep LISTEN | awk '{print $2}' | xargs kill -9

❌ "ModuleNotFoundError: No module named 'torch'"
   → Install: pip install torch torchvision

❌ "npm: command not found"
   → Install Node.js from https://nodejs.org

❌ Blank page in browser
   → Check browser console (F12)
   → Ensure both backend and frontend are running
   → Check http://localhost:8000/health

❌ CORS errors
   → Backend has CORS enabled, should work automatically
   → Try incognito mode / clear browser cache

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📚 RESEARCH PAPERS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Health-FedNet (Ali et al., 2025)
   → Adaptive client weighting mechanism
   → Implementation: FederatedServer.compute_adaptive_weights()

2. Differential Privacy in Federated Learning (Tayyeh & Al-Jumaili, 2024)
   → Gradient clipping + Gaussian noise
   → Implementation: DifferentialPrivacyMechanism class

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📞 SUPPORT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📖 API Documentation:
   http://localhost:8000/docs (Interactive Swagger UI)

💬 Check README.md for:
   → Full API reference
   → Configuration details
   → Deployment instructions
   → Detailed features overview

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

That's it! You're ready to use the Healthcare FL Platform. 🎉

Questions? Check README.md or API docs at http://localhost:8000/docs

═════════════════════════════════════════════════════════════════════════════
