"""
Simple MLP model for Federated Learning
Based on Health-FedNet architecture principles
"""

import torch
import torch.nn as nn


class SimpleMLP(nn.Module):
    """
    Simple Multi-Layer Perceptron for MNIST classification.
    Architecture: Input (784) -> Hidden (128) -> Hidden (64) -> Output (10)
    """
    
    def __init__(self, input_dim=784, hidden_dim=128, output_dim=10):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 64)
        self.fc3 = nn.Linear(64, output_dim)
        
    def forward(self, x):
        """Forward pass through the network"""
        x = x.view(x.size(0), -1)  # Flatten input
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
    def get_weights(self):
        """Extract model weights as a dictionary"""
        return {name: param.clone().detach() for name, param in self.named_parameters()}
    
    def set_weights(self, weights_dict):
        """Load weights from a dictionary"""
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name in weights_dict:
                    param.copy_(weights_dict[name])
    
    def get_flat_weights(self):
        """Get all weights as a flattened tensor"""
        return torch.cat([param.view(-1) for param in self.parameters()])
    
    def set_flat_weights(self, flat_weights):
        """Set weights from a flattened tensor"""
        with torch.no_grad():
            offset = 0
            for param in self.parameters():
                size = param.numel()
                param.copy_(flat_weights[offset:offset + size].view(param.shape))
                offset += size
