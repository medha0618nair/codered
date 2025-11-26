"""
Differential Privacy utilities
Based on Tayyeh & Al-Jumaili, 2024 - Balancing Privacy and Performance
"""

import torch
import numpy as np


class DifferentialPrivacyMechanism:
    """
    Implements Gaussian Differential Privacy mechanism for federated learning.
    
    Key parameters:
    - epsilon (ε): Privacy budget (smaller = more private but less accurate)
    - delta (δ): Probability of privacy failure (typically 1e-5 to 1e-6)
    - clipping_norm (C): Maximum allowed gradient norm (gradient clipping)
    """
    
    def __init__(self, epsilon=1.0, delta=1e-5, clipping_norm=1.0):
        """
        Initialize DP mechanism.
        
        Args:
            epsilon: Privacy budget (float)
            delta: Privacy failure probability (float)
            clipping_norm: Gradient clipping threshold (float)
        """
        self.epsilon = epsilon
        self.delta = delta
        self.clipping_norm = clipping_norm
        self.sigma = self._compute_noise_scale()
    
    def _compute_noise_scale(self):
        """
        Compute Gaussian noise scale (σ) based on privacy parameters.
        
        Based on: σ = √(2 ln(1.25/δ)) * C / ε
        Where:
        - C is the gradient clipping norm
        - ε is the privacy budget
        - δ is the privacy failure probability
        """
        if self.epsilon == 0:
            return float('inf')
        
        numerator = np.sqrt(2 * np.log(1.25 / self.delta)) * self.clipping_norm
        sigma = numerator / self.epsilon
        return sigma
    
    def clip_gradients(self, gradients):
        """
        Clip gradients to ensure they don't exceed clipping norm.
        
        Args:
            gradients: Dictionary of parameter gradients (torch tensors)
            
        Returns:
            Dictionary of clipped gradients
        """
        # Compute global norm
        total_norm = 0.0
        for grad in gradients.values():
            total_norm += torch.norm(grad).item() ** 2
        total_norm = np.sqrt(total_norm)
        
        # Clip if norm exceeds threshold
        clip_ratio = min(1.0, self.clipping_norm / (total_norm + 1e-10))
        
        clipped_gradients = {}
        for name, grad in gradients.items():
            clipped_gradients[name] = grad * clip_ratio
        
        return clipped_gradients
    
    def add_gaussian_noise(self, gradients):
        """
        Add Gaussian noise to gradients for differential privacy.
        
        Args:
            gradients: Dictionary of clipped gradients (torch tensors)
            
        Returns:
            Dictionary of gradients with noise added
        """
        noisy_gradients = {}
        for name, grad in gradients.items():
            noise = torch.randn_like(grad) * self.sigma
            noisy_gradients[name] = grad + noise
        
        return noisy_gradients
    
    def apply_dp_mechanism(self, gradients):
        """
        Apply full DP mechanism: clipping + noise addition.
        
        Args:
            gradients: Dictionary of raw gradients (torch tensors)
            
        Returns:
            Dictionary of differentially private gradients
        """
        clipped = self.clip_gradients(gradients)
        noisy = self.add_gaussian_noise(clipped)
        return noisy


class GradientExtractor:
    """Extract gradients from model updates"""
    
    @staticmethod
    def compute_gradient_update(old_weights, new_weights):
        """
        Compute gradient updates as difference between old and new weights.
        
        Args:
            old_weights: Dictionary of old model weights
            new_weights: Dictionary of new model weights
            
        Returns:
            Dictionary of gradient updates
        """
        gradients = {}
        for name in old_weights.keys():
            gradients[name] = new_weights[name] - old_weights[name]
        return gradients
    
    @staticmethod
    def apply_gradients(weights, gradients):
        """
        Apply gradient updates to weights.
        
        Args:
            weights: Dictionary of current weights
            gradients: Dictionary of gradient updates
            
        Returns:
            Dictionary of updated weights
        """
        updated_weights = {}
        for name in weights.keys():
            updated_weights[name] = weights[name] + gradients[name]
        return updated_weights
