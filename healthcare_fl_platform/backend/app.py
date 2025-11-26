"""
FastAPI Backend for Healthcare Federated Learning Platform
Endpoints: /upload-model, /global-model, /predict, /aggregate, /clients, /privacy-settings
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional
import numpy as np
import torch
import json
import os
from datetime import datetime

from models.healthcare_model import HealthcareMLPClassifier
from federated_server import FederatedServer
from federated_client import FederatedClient
from dp_utils import DifferentialPrivacyMechanism

app = FastAPI(title="Healthcare Federated Learning Platform", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
global_model = HealthcareMLPClassifier(input_dim=10)
server = FederatedServer(global_model)
clients: Dict[str, FederatedClient] = {}
dp_mechanism = DifferentialPrivacyMechanism(epsilon=1.0)

# Storage
STORAGE_DIR = "storage"
os.makedirs(STORAGE_DIR, exist_ok=True)


# ============================================================================
# Request/Response Models
# ============================================================================

class PatientData(BaseModel):
    """Patient vitals for prediction"""
    age: float
    systolic_bp: float
    diastolic_bp: float
    glucose: float
    heart_rate: float
    oxygen_saturation: float
    cholesterol: float
    bmi: float
    hemoglobin_a1c: float
    creatinine: float


class PredictionResponse(BaseModel):
    """Prediction results"""
    heart_risk_percent: float
    heart_risk_level: str
    diabetes_risk_percent: float
    diabetes_risk_level: str
    sepsis_risk_percent: float
    sepsis_risk_level: str
    timestamp: str


class ClientMetadata(BaseModel):
    """Hospital client metadata"""
    client_id: str
    hospital_name: str
    local_accuracy: float
    dataset_size: int
    privacy_budget: float


class GlobalModelInfo(BaseModel):
    """Global model information"""
    accuracy: float
    num_clients: int
    aggregation_rounds: int
    privacy_params: Dict
    last_update: Optional[str]
    client_weights: List[float]
    client_accuracies: List[float]


# ============================================================================
# Hospital Model Upload
# ============================================================================

@app.post("/upload-model")
async def upload_model(
    file: UploadFile = File(...),
    hospital_name: str = "Unknown Hospital",
    accuracy: float = 0.5,
    dataset_size: int = 100
):
    """
    Upload hospital's locally trained model
    Hospital can upload:
    - PyTorch model (.pt)
    - JSON weights
    - With accuracy metrics
    """
    try:
        # Save uploaded file
        filename = f"{len(clients)}_{hospital_name.replace(' ', '_')}_{datetime.now().timestamp()}"
        filepath = os.path.join(STORAGE_DIR, filename)

        content = await file.read()
        with open(filepath, "wb") as f:
            f.write(content)

        # Create client
        client_id = f"hospital_{len(clients)}"
        client = FederatedClient(client_id, HealthcareMLPClassifier())
        clients[client_id] = client

        return {
            "status": "success",
            "message": f"Model uploaded from {hospital_name}",
            "client_id": client_id,
            "accuracy": accuracy,
            "dataset_size": dataset_size,
            "file_path": filepath
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# Global Model Dashboard
# ============================================================================

@app.get("/global-model")
async def get_global_model() -> GlobalModelInfo:
    """
    Get global model stats:
    - Global accuracy
    - Number of clients
    - Adaptive weights
    - Privacy budget
    - Aggregation history
    """
    history = server.aggregation_history

    if len(history) == 0:
        return GlobalModelInfo(
            accuracy=0.0,
            num_clients=len(clients),
            aggregation_rounds=0,
            privacy_params=dp_mechanism.get_privacy_params(),
            last_update=None,
            client_weights=[1.0 / max(len(clients), 1)] * max(len(clients), 1),
            client_accuracies=[0.5] * max(len(clients), 1)
        )

    latest = history[-1]
    return GlobalModelInfo(
        accuracy=np.mean(latest["client_accuracies"]),
        num_clients=len(clients),
        aggregation_rounds=len(history),
        privacy_params=dp_mechanism.get_privacy_params(),
        last_update=latest["timestamp"],
        client_weights=latest["adaptive_weights"],
        client_accuracies=latest["client_accuracies"]
    )


@app.post("/aggregate")
async def aggregate_models():
    """
    Aggregate client models into global model
    This triggers federated learning round
    """
    if len(clients) == 0:
        raise HTTPException(status_code=400, detail="No clients registered")

    try:
        # Simulate training on each client
        client_updates = []
        client_accuracies = []

        for client in clients.values():
            # Simulate local training with synthetic data
            train_data = np.random.randn(100, 10)
            train_labels = np.random.randint(0, 2, (100, 3))

            acc = client.train_local(train_data, train_labels, epochs=1)
            client_accuracies.append(acc)

            # Get DP-protected update
            update = client.get_model_update_with_dp(server.global_model)
            client_updates.append(update)

        # Aggregate on server
        server.update_global_model(client_updates, client_accuracies)

        return {
            "status": "success",
            "message": "Models aggregated successfully",
            "round": server.round,
            "num_clients": len(clients),
            "adaptive_weights": server.aggregation_history[-1]["adaptive_weights"],
            "client_accuracies": client_accuracies
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Doctor Assistant - Patient Prediction
# ============================================================================

@app.post("/predict")
async def predict(patient_data: PatientData) -> PredictionResponse:
    """
    Make prediction on patient data using global model
    Returns: Heart disease, diabetes, sepsis risk
    """
    try:
        # Prepare input
        x = np.array([
            patient_data.age / 100,  # Normalize
            patient_data.systolic_bp / 200,
            patient_data.diastolic_bp / 120,
            patient_data.glucose / 300,
            patient_data.heart_rate / 150,
            patient_data.oxygen_saturation / 100,
            patient_data.cholesterol / 300,
            patient_data.bmi / 50,
            patient_data.hemoglobin_a1c / 14,
            patient_data.creatinine / 10
        ])

        # Predict
        predictions = global_model.predict(x)

        # Determine risk levels
        def get_risk_level(percent: float) -> str:
            if percent < 30:
                return "Low"
            elif percent < 70:
                return "Medium"
            else:
                return "High"

        return PredictionResponse(
            heart_risk_percent=predictions["heart_risk_percent"],
            heart_risk_level=get_risk_level(predictions["heart_risk_percent"]),
            diabetes_risk_percent=predictions["diabetes_risk_percent"],
            diabetes_risk_level=get_risk_level(predictions["diabetes_risk_percent"]),
            sepsis_risk_percent=predictions["sepsis_risk_percent"],
            sepsis_risk_level=get_risk_level(predictions["sepsis_risk_percent"]),
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# Client Management
# ============================================================================

@app.get("/clients")
async def get_clients() -> List[ClientMetadata]:
    """Get metadata of all connected clients (hospitals)"""
    return [client.get_client_metadata() for client in clients.values()]


@app.get("/clients/{client_id}")
async def get_client(client_id: str) -> ClientMetadata:
    """Get metadata of specific client"""
    if client_id not in clients:
        raise HTTPException(status_code=404, detail="Client not found")
    return clients[client_id].get_client_metadata()


# ============================================================================
# Privacy Settings
# ============================================================================

@app.get("/privacy-settings")
async def get_privacy_settings() -> Dict:
    """Get current privacy settings"""
    params = dp_mechanism.get_privacy_params()
    return {
        "epsilon": params["epsilon"],
        "delta": params["delta"],
        "clipping_norm": params["clipping_norm"],
        "sigma": params["sigma"],
        "description": "DP parameters: gradient clipping + Gaussian noise"
    }


@app.post("/privacy-settings")
async def update_privacy_settings(epsilon: float, clipping_norm: float):
    """Update privacy settings"""
    global dp_mechanism
    dp_mechanism = DifferentialPrivacyMechanism(epsilon=epsilon, clipping_norm=clipping_norm)
    return {"status": "success", "new_params": dp_mechanism.get_privacy_params()}


# ============================================================================
# Health Check
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "num_clients": len(clients),
        "aggregation_rounds": len(server.aggregation_history)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
