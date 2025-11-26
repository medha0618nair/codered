"""
Healthcare ML Model - Simple Multi-task Classifier
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple


class HealthcareMLPClassifier(nn.Module):
    """
    Multi-task neural network for healthcare predictions:
    - Heart Disease Risk
    - Diabetes Risk
    - Sepsis Risk
    """

    def __init__(self, input_dim: int = 10, hidden_dims: List[int] = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32]

        # Shared layers
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim

        self.shared = nn.Sequential(*layers)

        # Task-specific heads
        self.heart_head = nn.Sequential(
            nn.Linear(hidden_dims[-1], 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        self.diabetes_head = nn.Sequential(
            nn.Linear(hidden_dims[-1], 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        self.sepsis_head = nn.Sequential(
            nn.Linear(hidden_dims[-1], 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        Returns:
            Dict with keys: heart, diabetes, sepsis (values in [0, 1])
        """
        shared_out = self.shared(x)
        return {
            "heart": self.heart_head(shared_out),
            "diabetes": self.diabetes_head(shared_out),
            "sepsis": self.sepsis_head(shared_out)
        }

    def get_weights(self) -> Dict[str, np.ndarray]:
        """Extract model weights as numpy dict"""
        weights = {}
        for name, param in self.named_parameters():
            weights[name] = param.data.cpu().numpy().copy()
        return weights

    def set_weights(self, weights: Dict[str, np.ndarray]):
        """Load model weights from numpy dict"""
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name in weights:
                    param.copy_(torch.from_numpy(weights[name]).float())

    def predict(self, x: np.ndarray) -> Dict[str, float]:
        """
        Make predictions on input data
        Args:
            x: Input array of shape (input_dim,) or (batch_size, input_dim)
        Returns:
            Dict with risk percentages
        """
        self.eval()
        if len(x.shape) == 1:
            x = x.reshape(1, -1)

        with torch.no_grad():
            x_tensor = torch.from_numpy(x).float()
            outputs = self.forward(x_tensor)

        # Return last sample's predictions
        return {
            "heart_risk_percent": float(outputs["heart"][-1].item() * 100),
            "diabetes_risk_percent": float(outputs["diabetes"][-1].item() * 100),
            "sepsis_risk_percent": float(outputs["sepsis"][-1].item() * 100)
        }
