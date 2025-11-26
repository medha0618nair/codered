"""
Federated Learning Server
Aggregates client updates with adaptive weighting
Based on Health-FedNet (Ali et al., 2025) - Adaptive Node Weighting
"""

import torch
import numpy as np


class FederatedServer:
    """
    Central server that:
    1. Receives noisy model updates from clients
    2. Computes adaptive weights based on client accuracy (Health-FedNet approach)
    3. Performs weighted averaging
    4. Broadcasts global model back to clients
    """
    
    def __init__(self, global_model_weights, num_clients):
        """
        Initialize federated server.
        
        Args:
            global_model_weights: Dictionary of initial global model weights
            num_clients: Number of clients in federation
        """
        self.global_model = self._copy_weights(global_model_weights)
        self.num_clients = num_clients
        self.client_accuracies = [0.0] * num_clients
        self.adaptive_weights = [1.0 / num_clients] * num_clients
        self.global_accuracy = 0.0
        self.communication_rounds = 0
    
    def _copy_weights(self, weights):
        """Deep copy weight dictionary"""
        return {name: param.clone() for name, param in weights.items()}
    
    def compute_adaptive_weights(self, client_accuracies):
        """
        Compute adaptive weights based on client accuracy.
        
        Implements softmax weighting from Health-FedNet:
        w_i = exp(q_i) / Σ exp(q_j)
        
        where q_i is the quality score (local accuracy) of client i
        
        Args:
            client_accuracies: List of client accuracy scores
            
        Returns:
            List of adaptive weights (softmax normalized)
        """
        # Convert accuracies to numpy for stability
        accuracies = np.array(client_accuracies, dtype=np.float32)
        
        # Ensure non-negative scores (clip very small values)
        accuracies = np.maximum(accuracies, 1e-10)
        
        # Compute softmax weights: w_i = exp(q_i) / Σ exp(q_j)
        exp_accuracies = np.exp(accuracies - np.max(accuracies))  # Subtract max for numerical stability
        weights = exp_accuracies / np.sum(exp_accuracies)
        
        self.adaptive_weights = weights.tolist()
        return self.adaptive_weights
    
    def aggregate_updates(self, client_updates, client_accuracies):
        """
        Aggregate noisy client updates using adaptive weighting.
        
        Process:
        1. Compute adaptive weights from accuracy scores
        2. Perform weighted averaging of model updates
        3. Apply updates to global model
        
        Args:
            client_updates: List of update dictionaries from clients
            client_accuracies: List of client accuracy scores
            
        Returns:
            Dictionary of aggregated updates
        """
        # Store accuracies and compute adaptive weights
        self.client_accuracies = client_accuracies
        adaptive_weights = self.compute_adaptive_weights(client_accuracies)
        
        # Weighted aggregation
        aggregated_update = {}
        
        for name in client_updates[0].keys():
            # Initialize weighted sum
            weighted_sum = None
            
            for client_id, update in enumerate(client_updates):
                if weighted_sum is None:
                    weighted_sum = adaptive_weights[client_id] * update[name]
                else:
                    weighted_sum += adaptive_weights[client_id] * update[name]
            
            aggregated_update[name] = weighted_sum
        
        # Apply aggregated update to global model
        with torch.no_grad():
            for name in self.global_model.keys():
                self.global_model[name] += aggregated_update[name]
        
        self.communication_rounds += 1
        return aggregated_update
    
    def get_global_model(self):
        """
        Get current global model weights.
        
        Returns:
            Dictionary of global model weights
        """
        return self._copy_weights(self.global_model)
    
    def evaluate_global_model(self, test_loader, device='cpu'):
        """
        Evaluate global model on test data.
        
        Args:
            test_loader: Test DataLoader
            device: Device to run on
            
        Returns:
            Global model accuracy
        """
        from model import SimpleMLP
        
        model = SimpleMLP().to(device)
        model.load_state_dict(self.global_model)
        model.eval()
        
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total if total > 0 else 0.0
        self.global_accuracy = accuracy
        return accuracy
    
    def get_metrics(self):
        """
        Get current server metrics.
        
        Returns:
            Dictionary with metrics
        """
        return {
            'global_accuracy': self.global_accuracy,
            'client_accuracies': self.client_accuracies,
            'adaptive_weights': self.adaptive_weights,
            'communication_rounds': self.communication_rounds
        }
