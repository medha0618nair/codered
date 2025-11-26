# Healthcare Federated Learning Platform

A complete full-stack web application for **Privacy-Preserving Federated Learning** in healthcare.

Based on:
- **Health-FedNet (Ali et al., 2025)** — adaptive client weighting, healthcare FL pipeline
- **Differential Privacy in FL (Tayyeh & Al-Jumaili, 2024)** — gradient clipping, Gaussian noise, ε privacy budget

---

## 🎯 Features

### 1. Hospital Portal — Model Upload
- Upload locally trained model files (.pt, .h5, JSON weights)
- Submit local accuracy metrics and dataset size
- Track upload history
- Contribute to global federated learning

### 2. Global Model Dashboard
- Real-time global model statistics
- Global accuracy tracking
- Adaptive weights per hospital (softmax-based)
- Privacy budget visualization (ε, σ, C)
- Contribution charts (pie charts showing hospital weights)
- Training round logs
- Global model download capability

### 3. Doctor Assistant & Patient Prediction
- Upload patient lab reports or enter vitals manually
- Input patient data:
  - Age, Blood Pressure (Systolic/Diastolic)
  - Glucose, Heart Rate, Oxygen Saturation
  - Cholesterol, BMI, HbA1c, Creatinine
- AI predictions for:
  - **Heart Disease Risk** (Low/Medium/High + %)
  - **Diabetes Risk** (%)
  - **Sepsis Risk** (%)
- Results visualization with bar charts
- Risk level indicators with color coding

### 4. Backend Federated Learning Logic
- Simulated federated learning pipeline
- Three simulated hospital clients
- Server-side model aggregation with:
  - Gradient clipping (||g|| ≤ C)
  - Gaussian noise addition (DP)
  - Adaptive weighting (softmax over accuracy)
  - Weighted model averaging

---

## 🏗️ Architecture

### Backend (FastAPI + PyTorch)
```
/backend
  ├── app.py                 # FastAPI server
  ├── dp_utils.py            # Differential Privacy mechanisms
  ├── federated_server.py    # Server aggregation logic
  ├── federated_client.py    # Client training logic
  ├── models/
  │   └── healthcare_model.py # Multi-task neural network
  └── requirements.txt
```

**Key Endpoints:**
- `POST /upload-model` — Hospital model upload
- `GET /global-model` — Global model stats
- `POST /predict` — Patient risk prediction
- `POST /aggregate` — Trigger model aggregation
- `GET /clients` — List hospital clients
- `GET /privacy-settings` — Privacy parameters

### Frontend (React + TailwindCSS + Recharts)
```
/frontend
  ├── src/
  │   ├── pages/
  │   │   ├── HospitalUploadPage.jsx
  │   │   ├── GlobalDashboardPage.jsx
  │   │   └── DoctorAssistantPage.jsx
  │   ├── components/
  │   │   ├── MetricCard.jsx
  │   │   ├── ChartCard.jsx
  │   │   └── ChatBubble.jsx
  │   ├── styles/
  │   │   └── theme.js        # Hospital-grade color scheme
  │   ├── App.jsx
  │   └── main.jsx
  ├── index.html
  ├── package.json
  ├── vite.config.js
  └── requirements for npm dependencies
```

---

## 🎨 Design System

**Professional Hospital-Grade UI**

**Colors:**
- Deep Blue: `#0A3D62` (Primary, Trust)
- Teal: `#1ABC9C` (Accent, Health)
- White: `#FFFFFF` (Background)
- Light Gray: `#F2F4F8` (Subtle backgrounds)
- Alert Red: `#E74C3C` (High-risk indicator)

**Typography:**
- Font: Inter / Roboto / Nunito Sans
- Spacing: 8px, 12px, 16px, 24px, 32px baseline
- Clean, modern hospital dashboard feel (Apollo/Stanford/Mayo Clinic style)

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.9+
- Node.js 16+
- npm or yarn

### Backend Setup

1. **Install Python dependencies:**
   ```bash
   cd backend
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Run FastAPI server:**
   ```bash
   python app.py
   ```
   Server will run at `http://localhost:8000`

3. **API Documentation:**
   Visit `http://localhost:8000/docs` for interactive API docs (Swagger UI)

### Frontend Setup

1. **Install Node dependencies:**
   ```bash
   cd frontend
   npm install
   ```

2. **Run development server:**
   ```bash
   npm run dev
   ```
   Frontend will run at `http://localhost:5173`

3. **Build for production:**
   ```bash
   npm run build
   ```

---

## 🚀 How to Use

### 1. Hospital Upload (Model Contribution)
1. Go to **🏥 Hospital Upload** page
2. Enter hospital name, model accuracy, dataset size
3. Upload model file (.pt, .h5, .json)
4. View upload history

### 2. Global Dashboard (Monitor FL)
1. Go to **📊 Global Dashboard**
2. View global accuracy, contributing hospitals
3. See adaptive weights per hospital (pie chart)
4. Click **🔄 Trigger Model Aggregation** to run FL round
5. Monitor privacy parameters (ε, σ, C)

### 3. Doctor Assistant (Make Predictions)
1. Go to **🩺 Doctor Assistant**
2. Enter patient vitals (age, BP, glucose, etc.)
3. Click **🔍 Get Risk Prediction**
4. View results:
   - Heart Disease Risk (Low/Medium/High)
   - Diabetes Risk percentage
   - Sepsis Risk percentage
5. See risk comparison chart

---

## 🔐 Privacy & Security

### Differential Privacy Implementation

**Gradient Clipping:**
```
total_norm = sqrt(sum(||g_i||^2))
clip_ratio = min(1.0, C / (total_norm + ε))
clipped_g = g * clip_ratio
```

**Gaussian Noise Addition:**
```
σ = sqrt(2 * ln(1.25/δ)) * C / ε
noise = N(0, σ)
private_g = clipped_g + noise
```

**Privacy Parameters:**
- **ε (epsilon)**: Privacy budget (default 1.0, lower = more private)
- **δ (delta)**: Failure probability (fixed at 10^-5)
- **C (clipping_norm)**: Gradient norm threshold (default 1.0)

### Adaptive Weighting (Health-FedNet)

Hospital contributions are weighted by their model quality:
```
w_i = exp(accuracy_i) / Σ exp(accuracy_j)
```

This ensures high-performing hospitals contribute more to the global model, improving overall accuracy while respecting privacy.

---

## 📊 Data Flow

```
Hospital 1 ──┐
Hospital 2 ──┼──> [Server] ──> Global Model ──> Predictions
Hospital 3 ──┘     • Clip
              • DP Noise
              • Adaptive Weight
              • Aggregate
```

1. **Local Training**: Each hospital trains on its own data
2. **Privacy Protection**: Gradients clipped and noised
3. **Adaptive Weighting**: Better hospitals weighted higher
4. **Server Aggregation**: Global model updated
5. **Distribution**: New global model sent to hospitals

---

## 🧪 Testing

### Backend Tests
```bash
# Run tests (if test suite exists)
pytest tests/
```

### Manual Testing
1. **Upload Model**: Upload .pt file with metrics
2. **Trigger Aggregation**: Should return weights, accuracies
3. **Predict**: Send patient data, receive risk percentages
4. **Dashboard**: Should update in real-time

---

## 🔧 Configuration

### Modify Privacy Settings
Edit `backend/app.py`, line ~30:
```python
dp_mechanism = DifferentialPrivacyMechanism(epsilon=1.0, clipping_norm=1.0)
```

### Modify FL Parameters
Edit `backend/app.py`, line ~180 in `aggregate_models()`:
```python
acc = client.train_local(train_data, train_labels, epochs=1)
```

### Modify Model Architecture
Edit `backend/models/healthcare_model.py`:
```python
HealthcareMLPClassifier(input_dim=10, hidden_dims=[64, 32])
```

---

## 📚 Research Papers Implemented

### 1. Health-FedNet (Ali et al., 2025)
- Adaptive node weighting mechanism
- Quality-based aggregation strategy
- Healthcare-specific FL pipeline

**Implementation:** `FederatedServer.compute_adaptive_weights()` and `aggregate_updates()`

### 2. Differential Privacy in Federated Learning (Tayyeh & Al-Jumaili, 2024)
- Gradient clipping technique
- Gaussian noise calibration
- Non-IID data handling in healthcare

**Implementation:** `DifferentialPrivacyMechanism` class in `dp_utils.py`

---

## 📝 API Reference

### Hospital Model Upload
```
POST /upload-model
Content-Type: multipart/form-data

Parameters:
- file: Binary model file
- hospital_name: String
- accuracy: Float [0-1]
- dataset_size: Integer

Response:
{
  "status": "success",
  "client_id": "hospital_0",
  "accuracy": 0.85,
  "dataset_size": 1000
}
```

### Get Global Model Info
```
GET /global-model

Response:
{
  "accuracy": 0.82,
  "num_clients": 3,
  "aggregation_rounds": 5,
  "privacy_params": {
    "epsilon": 1.0,
    "sigma": 1.414,
    "clipping_norm": 1.0
  },
  "client_weights": [0.33, 0.33, 0.34],
  "client_accuracies": [0.80, 0.82, 0.84]
}
```

### Make Prediction
```
POST /predict
Content-Type: application/json

Body:
{
  "age": 65,
  "systolic_bp": 140,
  "diastolic_bp": 90,
  "glucose": 180,
  "heart_rate": 78,
  "oxygen_saturation": 98,
  "cholesterol": 220,
  "bmi": 28,
  "hemoglobin_a1c": 7.5,
  "creatinine": 1.2
}

Response:
{
  "heart_risk_percent": 72.5,
  "heart_risk_level": "High",
  "diabetes_risk_percent": 68.3,
  "diabetes_risk_level": "Medium",
  "sepsis_risk_percent": 35.1,
  "sepsis_risk_level": "Low",
  "timestamp": "2025-11-26T..."
}
```

### Trigger Aggregation
```
POST /aggregate

Response:
{
  "status": "success",
  "round": 6,
  "num_clients": 3,
  "adaptive_weights": [0.32, 0.34, 0.34],
  "client_accuracies": [0.81, 0.85, 0.83]
}
```

### Get Hospital Clients
```
GET /clients

Response:
[
  {
    "client_id": "hospital_0",
    "hospital_name": "Mayo Clinic",
    "local_accuracy": 0.85,
    "dataset_size": 5000,
    "privacy_budget": 1.0
  },
  ...
]
```

### Get Privacy Settings
```
GET /privacy-settings

Response:
{
  "epsilon": 1.0,
  "delta": 1e-5,
  "clipping_norm": 1.0,
  "sigma": 1.4142,
  "description": "DP parameters: gradient clipping + Gaussian noise"
}
```

---

## 🐛 Troubleshooting

### Backend Issues

**Problem:** `ModuleNotFoundError: No module named 'torch'`
- **Solution:** Install PyTorch: `pip install torch torchvision`

**Problem:** `Address already in use :8000`
- **Solution:** Kill process: `lsof -i :8000` → `kill -9 <PID>`

**Problem:** CORS errors in frontend
- **Solution:** Backend has CORS enabled, ensure frontend is on different port

### Frontend Issues

**Problem:** `npm: command not found`
- **Solution:** Install Node.js from nodejs.org

**Problem:** `Cannot find module 'recharts'`
- **Solution:** Run `npm install` in frontend directory

**Problem:** Blank page on localhost:5173
- **Solution:** Check browser console for errors, ensure backend is running on :8000

---

## 🚀 Deployment

### Backend Deployment (Heroku/Cloud)
```bash
pip freeze > requirements.txt
# Deploy with: gunicorn app:app
```

### Frontend Deployment (Vercel/Netlify)
```bash
npm run build
# Deploy 'dist' folder
```

---

## 📄 License

This project is for educational and research purposes.

---

## 👥 Authors

Built as a Privacy-Preserving Federated Learning Healthcare Platform
Based on cutting-edge research in FL and DP.

---

## 📞 Support

For issues or questions:
1. Check API docs: `http://localhost:8000/docs`
2. Review console logs in browser DevTools
3. Check FastAPI server terminal for backend errors

---

**Ready to use!** 🎉

Start the backend and frontend, then navigate to `http://localhost:5173` to get started.
