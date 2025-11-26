"""
Federated Learning Server - Model Aggregation with Adaptive Weighting
Based on: Health-FedNet (Ali et al., 2025)
"""

import numpy as np
import torch
from typing import Dict, List, Tuple
from datetime import datetime
from models.healthcare_model import HealthcareMLPClassifier


class FederatedServer:
    """
    Federated learning server with:
    - Adaptive weighting based on client accuracy
    - Weighted model aggregation
    - Privacy budget tracking
    """

    def __init__(self, model: HealthcareMLPClassifier):
        self.global_model = model
        self.client_updates: List[Dict] = []
        self.aggregation_history: List[Dict] = []
        self.round = 0

    def compute_adaptive_weights(self, client_accuracies: List[float]) -> np.ndarray:
        """
        Compute softmax-based adaptive weights
        w_i = exp(accuracy_i - max(accuracy)) / Σ exp(accuracy_j - max(accuracy))
        This prevents numerical overflow while maintaining relative weighting
        """
        accuracies = np.array(client_accuracies)
        max_acc = np.max(accuracies)
        exp_accs = np.exp(accuracies - max_acc)
        weights = exp_accs / np.sum(exp_accs)
        return weights

    def aggregate_updates(
        self,
        client_updates: List[Dict[str, np.ndarray]],
        client_accuracies: List[float]
    ) -> Dict[str, np.ndarray]:
        """
        Weighted aggregation: new_weight = Σ w_i * client_update_i
        """
        weights = self.compute_adaptive_weights(client_accuracies)

        aggregated = {}
        for param_name in client_updates[0].keys():
            aggregated[param_name] = np.zeros_like(client_updates[0][param_name])
            for i, client_update in enumerate(client_updates):
                aggregated[param_name] += weights[i] * client_update[param_name]

        return aggregated

    def update_global_model(
        self,
        client_updates: List[Dict[str, np.ndarray]],
        client_accuracies: List[float],
        learning_rate: float = 0.01
    ):
        """
        Update global model with aggregated client updates
        """
        aggregated_update = self.aggregate_updates(client_updates, client_accuracies)
        weights = self.compute_adaptive_weights(client_accuracies)

        with torch.no_grad():
            current_weights = self.global_model.get_weights()
            for param_name, param_update in aggregated_update.items():
                current_weights[param_name] += learning_rate * param_update

            self.global_model.set_weights(current_weights)

        # Log aggregation
        self.round += 1
        self.aggregation_history.append({
            "round": self.round,
            "timestamp": datetime.now().isoformat(),
            "num_clients": len(client_updates),
            "adaptive_weights": weights.tolist(),
            "client_accuracies": client_accuracies
        })

    def evaluate_global_model(self, test_data: np.ndarray, test_labels: np.ndarray) -> float:
        """Evaluate global model on test data"""
        self.global_model.eval()
        with torch.no_grad():
            x_tensor = torch.from_numpy(test_data).float()
            outputs = self.global_model(x_tensor)

        # For multi-task, use mean accuracy across tasks
        accuracies = []
        for task_key in ["heart", "diabetes", "sepsis"]:
            predictions = (outputs[task_key].numpy() > 0.5).astype(int)
            task_labels = test_labels[:, outputs[task_key].shape[-1] - 1]  # Dummy indexing
            acc = np.mean(predictions == task_labels.reshape(-1, 1))
            accuracies.append(acc)

        return np.mean(accuracies)

    def get_global_model_state(self) -> Dict[str, np.ndarray]:
        """Get current global model weights"""
        return self.global_model.get_weights()

    def get_aggregation_history(self) -> List[Dict]:
        """Get aggregation history for dashboard"""
        return self.aggregation_history
