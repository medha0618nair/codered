"""
Federated Learning Client - Hospital Model Handler
"""

import numpy as np
import torch
from models.healthcare_model import HealthcareMLPClassifier
from dp_utils import DifferentialPrivacyMechanism
from typing import Dict, Tuple


class FederatedClient:
    """
    Hospital client that:
    - Trains on local data
    - Applies differential privacy
    - Sends updates to server
    """

    def __init__(self, client_id: str, model: HealthcareMLPClassifier, epsilon: float = 1.0):
        self.client_id = client_id
        self.local_model = model
        self.dp = DifferentialPrivacyMechanism(epsilon=epsilon)
        self.local_accuracy = 0.0
        self.dataset_size = 0
        self.hospital_name = f"Hospital_{client_id}"

    def train_local(self, train_data: np.ndarray, train_labels: np.ndarray, epochs: int = 1) -> float:
        """
        Train local model on hospital's data
        Returns: local training accuracy
        """
        self.local_model.train()
        self.dataset_size = len(train_data)

        criterion = torch.nn.BCELoss()
        optimizer = torch.optim.Adam(self.local_model.parameters(), lr=0.001)

        for epoch in range(epochs):
            total_loss = 0.0
            for i in range(0, len(train_data), 32):
                batch_x = torch.from_numpy(train_data[i : i + 32]).float()
                batch_y = torch.from_numpy(train_labels[i : i + 32]).float()

                optimizer.zero_grad()
                outputs = self.local_model(batch_x)

                # Dummy multi-task loss
                loss = criterion(outputs["heart"].squeeze(), batch_y[:, 0])
                loss += criterion(outputs["diabetes"].squeeze(), batch_y[:, 1])
                loss += criterion(outputs["sepsis"].squeeze(), batch_y[:, 2])

                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        # Evaluate local accuracy
        self.local_accuracy = self.evaluate_local(train_data, train_labels)
        return self.local_accuracy

    def evaluate_local(self, test_data: np.ndarray, test_labels: np.ndarray) -> float:
        """Evaluate local model accuracy"""
        self.local_model.eval()
        with torch.no_grad():
            x_tensor = torch.from_numpy(test_data).float()
            outputs = self.local_model(x_tensor)

        # Mean accuracy across tasks
        accuracies = []
        for i, task_key in enumerate(["heart", "diabetes", "sepsis"]):
            predictions = (outputs[task_key].numpy() > 0.5).astype(int)
            acc = np.mean(predictions == test_labels[:, i].reshape(-1, 1))
            accuracies.append(acc)

        return float(np.mean(accuracies))

    def get_model_update_with_dp(self, global_model: HealthcareMLPClassifier) -> Dict[str, np.ndarray]:
        """
        Compute model update: local_weights - global_weights
        Apply differential privacy (clipping + noise)
        """
        local_weights = self.local_model.get_weights()
        global_weights = global_model.get_weights()

        # Compute gradient (delta)
        gradients = {}
        for key in local_weights.keys():
            gradients[key] = local_weights[key] - global_weights[key]

        # Apply differential privacy
        dp_gradients = self.dp.apply_dp_mechanism(gradients)
        return dp_gradients

    def apply_global_model(self, global_weights: Dict[str, np.ndarray]):
        """Load global model weights"""
        self.local_model.set_weights(global_weights)

    def get_client_metadata(self) -> Dict:
        """Return client info for dashboard"""
        return {
            "client_id": self.client_id,
            "hospital_name": self.hospital_name,
            "local_accuracy": float(self.local_accuracy),
            "dataset_size": int(self.dataset_size),
            "privacy_budget": self.dp.epsilon
        }
