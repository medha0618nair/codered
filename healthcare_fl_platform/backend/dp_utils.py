"""
Differential Privacy Utilities for Federated Learning
Based on: Tayyeh & Al-Jumaili, 2024
"""

import numpy as np
import torch
from typing import Dict, List, Tuple


class DifferentialPrivacyMechanism:
    """
    Implements differential privacy for federated learning:
    - Gradient clipping: ||g|| ≤ C
    - Gaussian noise: σ = √(2ln(1.25/δ)) × C / ε
    """

    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5, clipping_norm: float = 1.0):
        """
        Args:
            epsilon: Privacy budget (lower = more private)
            delta: Privacy failure probability
            clipping_norm: Gradient clipping threshold
        """
        self.epsilon = epsilon
        self.delta = delta
        self.clipping_norm = clipping_norm
        self.sigma = self._compute_noise_scale()

    def _compute_noise_scale(self) -> float:
        """Compute σ = √(2ln(1.25/δ)) × C / ε"""
        return np.sqrt(2 * np.log(1.25 / self.delta)) * self.clipping_norm / self.epsilon

    def clip_gradients(self, gradients: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Clip gradients to L2 norm C"""
        total_norm = np.sqrt(sum(np.sum(g**2) for g in gradients.values()))
        clip_ratio = min(1.0, self.clipping_norm / (total_norm + 1e-10))
        return {k: v * clip_ratio for k, v in gradients.items()}

    def add_gaussian_noise(self, gradients: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Add Gaussian noise with scale σ"""
        return {
            k: v + np.random.normal(0, self.sigma, v.shape)
            for k, v in gradients.items()
        }

    def apply_dp_mechanism(self, gradients: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Apply full DP mechanism: clip then add noise"""
        clipped = self.clip_gradients(gradients)
        noisy = self.add_gaussian_noise(clipped)
        return noisy

    def get_privacy_params(self) -> Dict[str, float]:
        """Return privacy parameters for display"""
        return {
            "epsilon": self.epsilon,
            "delta": self.delta,
            "clipping_norm": self.clipping_norm,
            "sigma": self.sigma
        }
