"""
Federated Learning Client
Each client trains locally and sends noisy updates to server
Based on Tayyeh & Al-Jumaili, 2024 - Differential Privacy in FL
"""

import torch
import torch.nn as nn
import torch.optim as optim
from model import SimpleMLP
from dp_utils import DifferentialPrivacyMechanism


class FederatedClient:
    """
    Represents a client in federated learning system.
    
    Each client:
    1. Trains a local model
    2. Clips gradients
    3. Adds differential privacy noise
    4. Sends updates to server
    """
    
    def __init__(self, client_id, train_loader, test_loader, epsilon=1.0, clipping_norm=1.0, device='cpu'):
        """
        Initialize a federated client.
        
        Args:
            client_id: Unique identifier for this client
            train_loader: Training DataLoader
            test_loader: Test DataLoader for local evaluation
            epsilon: Privacy budget
            clipping_norm: Gradient clipping norm
            device: Device to run on ('cpu' or 'cuda')
        """
        self.client_id = client_id
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        
        # Initialize model
        self.model = SimpleMLP().to(device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        
        # Initialize DP mechanism
        self.dp = DifferentialPrivacyMechanism(epsilon=epsilon, clipping_norm=clipping_norm)
        
        # Metrics
        self.local_accuracy = 0.0
        self.local_loss = 0.0
    
    def train_epoch(self, epochs=1):
        """
        Train local model for specified epochs.
        
        Args:
            epochs: Number of epochs to train
            
        Returns:
            Average loss for the training run
        """
        self.model.train()
        total_loss = 0.0
        
        for epoch in range(epochs):
            batch_loss = 0.0
            for inputs, labels in self.train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
                
                batch_loss += loss.item()
            
            total_loss += batch_loss / len(self.train_loader)
        
        self.local_loss = total_loss / epochs
        return self.local_loss
    
    def evaluate(self):
        """
        Evaluate model on local test data.
        
        Returns:
            Accuracy on local test set
        """
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total if total > 0 else 0.0
        self.local_accuracy = accuracy
        return accuracy
    
    def get_model_update(self, global_model_weights):
        """
        Compute local model update with differential privacy.
        
        Args:
            global_model_weights: Global model weights (dict)
            
        Returns:
            Tuple of (noisy update dict, local accuracy)
        """
        # Get current local weights
        local_weights = self.model.state_dict()
        
        # Compute gradients as weight difference
        gradients = {}
        for name in local_weights.keys():
            gradients[name] = local_weights[name] - global_model_weights[name]
        
        # Apply differential privacy: clip + add noise
        clipped_grads = self.dp.clip_gradients(gradients)
        noisy_grads = self.dp.add_gaussian_noise(clipped_grads)
        
        return noisy_grads, self.local_accuracy
    
    def apply_global_model(self, global_weights):
        """
        Apply global model weights from server.
        
        Args:
            global_weights: Dictionary of global model weights
        """
        self.model.load_state_dict(global_weights)
