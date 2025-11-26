#!/usr/bin/env python3
"""
Complete Federated Learning System - All-in-One Runner
Combines: Model, DP, Client, Server, and Main orchestration
Based on Health-FedNet (Ali et al., 2025) & Differential Privacy FL (Tayyeh & Al-Jumaili, 2024)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data_utils
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import json
import os
from typing import Dict, List, Tuple

# ============================================================================
# 1. MODEL DEFINITION
# ============================================================================

class SimpleMLP(nn.Module):
    """Simple Multi-Layer Perceptron for classification"""
    
    def __init__(self, input_dim=784, hidden_dim=128, output_dim=10):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 64)
        self.fc3 = nn.Linear(64, output_dim)
        
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
    def get_weights(self):
        return {name: param.clone().detach() for name, param in self.named_parameters()}
    
    def set_weights(self, weights_dict):
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name in weights_dict:
                    param.copy_(weights_dict[name])


# ============================================================================
# 2. DIFFERENTIAL PRIVACY UTILITIES
# ============================================================================

class DifferentialPrivacyMechanism:
    """Gaussian DP: gradient clipping + noise addition"""
    
    def __init__(self, epsilon=1.0, delta=1e-5, clipping_norm=1.0):
        self.epsilon = epsilon
        self.delta = delta
        self.clipping_norm = clipping_norm
        self.sigma = self._compute_noise_scale()
    
    def _compute_noise_scale(self):
        """σ = √(2 ln(1.25/δ)) * C / ε"""
        if self.epsilon == 0:
            return float('inf')
        numerator = np.sqrt(2 * np.log(1.25 / self.delta)) * self.clipping_norm
        return numerator / self.epsilon
    
    def clip_gradients(self, gradients):
        """Clip gradients to clipping_norm"""
        total_norm = 0.0
        for grad in gradients.values():
            total_norm += torch.norm(grad).item() ** 2
        total_norm = np.sqrt(total_norm)
        
        clip_ratio = min(1.0, self.clipping_norm / (total_norm + 1e-10))
        clipped = {name: grad * clip_ratio for name, grad in gradients.items()}
        return clipped
    
    def add_gaussian_noise(self, gradients):
        """Add Gaussian noise N(0, σ²)"""
        noisy = {name: grad + torch.randn_like(grad) * self.sigma 
                for name, grad in gradients.items()}
        return noisy
    
    def apply_dp_mechanism(self, gradients):
        """Full DP: clip + noise"""
        clipped = self.clip_gradients(gradients)
        noisy = self.add_gaussian_noise(clipped)
        return noisy


# ============================================================================
# 3. FEDERATED CLIENT
# ============================================================================

class FederatedClient:
    """Client that trains locally with DP"""
    
    def __init__(self, client_id, train_loader, test_loader, epsilon=1.0, clipping_norm=1.0, device='cpu'):
        self.client_id = client_id
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        
        self.model = SimpleMLP().to(device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        
        self.dp = DifferentialPrivacyMechanism(epsilon=epsilon, clipping_norm=clipping_norm)
        
        self.local_accuracy = 0.0
        self.local_loss = 0.0
    
    def train_epoch(self, epochs=1):
        """Train locally for N epochs"""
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
        """Evaluate on local test data"""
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
        """Compute local update with DP"""
        local_weights = self.model.state_dict()
        
        gradients = {name: local_weights[name] - global_model_weights[name]
                    for name in local_weights.keys()}
        
        clipped_grads = self.dp.clip_gradients(gradients)
        noisy_grads = self.dp.add_gaussian_noise(clipped_grads)
        
        return noisy_grads, self.local_accuracy
    
    def apply_global_model(self, global_weights):
        """Apply global model"""
        self.model.load_state_dict(global_weights)


# ============================================================================
# 4. FEDERATED SERVER
# ============================================================================

class FederatedServer:
    """Server with adaptive weighting (Health-FedNet)"""
    
    def __init__(self, global_model_weights, num_clients):
        self.global_model = {name: param.clone() for name, param in global_model_weights.items()}
        self.num_clients = num_clients
        self.client_accuracies = [0.0] * num_clients
        self.adaptive_weights = [1.0 / num_clients] * num_clients
        self.global_accuracy = 0.0
        self.communication_rounds = 0
    
    def compute_adaptive_weights(self, client_accuracies):
        """Softmax weighting: w_i = exp(accuracy_i) / Σ exp(accuracy_j)"""
        accuracies = np.array(client_accuracies, dtype=np.float32)
        accuracies = np.maximum(accuracies, 1e-10)
        
        exp_accuracies = np.exp(accuracies - np.max(accuracies))
        weights = exp_accuracies / np.sum(exp_accuracies)
        
        self.adaptive_weights = weights.tolist()
        return self.adaptive_weights
    
    def aggregate_updates(self, client_updates, client_accuracies):
        """Weighted aggregation"""
        self.client_accuracies = client_accuracies
        adaptive_weights = self.compute_adaptive_weights(client_accuracies)
        
        aggregated_update = {}
        for name in client_updates[0].keys():
            weighted_sum = None
            for client_id, update in enumerate(client_updates):
                if weighted_sum is None:
                    weighted_sum = adaptive_weights[client_id] * update[name]
                else:
                    weighted_sum += adaptive_weights[client_id] * update[name]
            aggregated_update[name] = weighted_sum
        
        with torch.no_grad():
            for name in self.global_model.keys():
                self.global_model[name] += aggregated_update[name]
        
        self.communication_rounds += 1
        return aggregated_update
    
    def get_global_model(self):
        """Get current global model"""
        return {name: param.clone() for name, param in self.global_model.items()}
    
    def evaluate_global_model(self, test_loader, device='cpu'):
        """Evaluate on test data"""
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


# ============================================================================
# 5. DATA PREPARATION
# ============================================================================

def create_non_iid_partitions(dataset, num_clients=3, num_classes=10):
    """Create non-IID partitions for clients"""
    class_indices = [[] for _ in range(num_classes)]
    
    for idx, (_, label) in enumerate(dataset):
        class_indices[label.item() if hasattr(label, 'item') else label].append(idx)
    
    client_indices = [[] for _ in range(num_clients)]
    class_assignment = np.array_split(np.arange(num_classes), num_clients)
    
    for client_id in range(num_clients):
        classes = class_assignment[client_id]
        for cls in classes:
            client_indices[client_id].extend(class_indices[cls])
        np.random.shuffle(client_indices[client_id])
    
    return client_indices


def prepare_data(num_clients=3, batch_size=32, num_samples=6000):
    """Generate synthetic MNIST-like data"""
    print("[Data] Generating synthetic data...")
    
    np.random.seed(42)
    
    # Generate training data
    X_train = np.random.randn(num_samples, 784).astype(np.float32) / 255.0
    y_train = np.random.randint(0, 10, num_samples)
    
    # Generate test data
    X_test = np.random.randn(1000, 784).astype(np.float32) / 255.0
    y_test = np.random.randint(0, 10, 1000)
    
    # Create datasets
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
    
    # Create non-IID partitions
    class_indices = [[] for _ in range(10)]
    for idx, (_, label) in enumerate(train_dataset):
        class_indices[label.item()].append(idx)
    
    client_train_indices = [[] for _ in range(num_clients)]
    class_assignment = np.array_split(np.arange(10), num_clients)
    
    for client_id in range(num_clients):
        classes = class_assignment[client_id]
        for cls in classes:
            client_train_indices[client_id].extend(class_indices[cls])
        np.random.shuffle(client_train_indices[client_id])
    
    # Create DataLoaders
    clients_train_loaders = []
    clients_test_loaders = []
    
    for client_id in range(num_clients):
        sampler = data_utils.SubsetRandomSampler(client_train_indices[client_id])
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
        clients_train_loaders.append(train_loader)
        
        test_sampler = data_utils.RandomSampler(test_dataset, num_samples=min(200, len(test_dataset)))
        test_loader = DataLoader(test_dataset, batch_size=batch_size, sampler=test_sampler)
        clients_test_loaders.append(test_loader)
    
    server_test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return clients_train_loaders, clients_test_loaders, server_test_loader


# ============================================================================
# 6. FEDERATED LEARNING ORCHESTRATION
# ============================================================================

def federated_learning_round(server, clients, round_num, server_test_loader, device='cpu'):
    """Execute one FL round"""
    print(f"\n{'='*60}")
    print(f"Federated Learning Round {round_num}")
    print(f"{'='*60}")
    
    # Local training
    print(f"[Round {round_num}] Clients training locally...")
    for client_id, client in enumerate(clients):
        client.train_epoch(epochs=1)
        print(f"  Client {client_id}: Loss = {client.local_loss:.4f}")
    
    # Local evaluation & DP updates
    print(f"[Round {round_num}] Clients evaluating and generating DP updates...")
    client_updates = []
    client_accuracies = []
    global_model = server.get_global_model()
    
    for client_id, client in enumerate(clients):
        accuracy = client.evaluate()
        update, _ = client.get_model_update(global_model)
        client_updates.append(update)
        client_accuracies.append(accuracy)
        print(f"  Client {client_id}: Accuracy = {accuracy:.4f}")
    
    # Server aggregation
    print(f"[Round {round_num}] Server aggregating updates...")
    server.aggregate_updates(client_updates, client_accuracies)
    print(f"[Round {round_num}] Adaptive weights: {[f'{w:.4f}' for w in server.adaptive_weights]}")
    
    # Send global model back
    global_model = server.get_global_model()
    for client in clients:
        client.apply_global_model(global_model)
    
    # Server evaluation
    print(f"[Round {round_num}] Server evaluating global model...")
    global_accuracy = server.evaluate_global_model(server_test_loader, device=device)
    print(f"  Global Model Accuracy: {global_accuracy:.4f}")
    
    return {
        'round': round_num,
        'global_accuracy': server.global_accuracy,
        'client_accuracies': server.client_accuracies,
        'adaptive_weights': server.adaptive_weights,
    }


def main(num_rounds=5, num_clients=3, epsilon=1.0, clipping_norm=1.0, batch_size=32):
    """Main federated learning execution"""
    
    print("\n" + "="*60)
    print("🔐 Federated Learning Prototype")
    print("Based on Health-FedNet & Differential Privacy FL")
    print("="*60)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n📊 Configuration:")
    print(f"   Device: {device}")
    print(f"   Clients: {num_clients}")
    print(f"   Rounds: {num_rounds}")
    print(f"   Privacy (ε): {epsilon}")
    print(f"   Clipping norm (C): {clipping_norm}")
    
    # Prepare data
    print(f"\n[Setup] Preparing non-IID data...")
    clients_train_loaders, clients_test_loaders, server_test_loader = prepare_data(
        num_clients=num_clients,
        batch_size=batch_size
    )
    
    # Initialize global model
    print(f"[Setup] Initializing global model...")
    global_model = SimpleMLP().to(device)
    global_weights = global_model.state_dict()
    
    # Initialize server
    print(f"[Setup] Initializing server...")
    server = FederatedServer(global_weights, num_clients=num_clients)
    
    # Initialize clients
    print(f"[Setup] Initializing {num_clients} clients...")
    clients = []
    for client_id in range(num_clients):
        client = FederatedClient(
            client_id=client_id,
            train_loader=clients_train_loaders[client_id],
            test_loader=clients_test_loaders[client_id],
            epsilon=epsilon,
            clipping_norm=clipping_norm,
            device=device
        )
        clients.append(client)
        print(f"   ✓ Client {client_id} initialized")
    
    # Run federated learning rounds
    history = []
    for round_num in range(1, num_rounds + 1):
        round_metrics = federated_learning_round(
            server, clients, round_num, server_test_loader, device=device
        )
        history.append(round_metrics)
    
    # Final results
    print(f"\n{'='*60}")
    print("✅ Federated Learning Complete")
    print(f"{'='*60}")
    print(f"Final Global Accuracy: {server.global_accuracy:.4f}")
    print(f"Final Client Accuracies: {[f'{acc:.4f}' for acc in server.client_accuracies]}")
    print(f"Final Adaptive Weights: {[f'{w:.4f}' for w in server.adaptive_weights]}")
    
    # Save history
    history_file = 'fl_history.json'
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\n📁 Results saved to: {history_file}")
    
    return server, clients, history


# ============================================================================
# 7. RUN ALL
# ============================================================================

if __name__ == "__main__":
    # Run with these parameters (modify as needed)
    server, clients, history = main(
        num_rounds=5,           # Number of federated rounds
        num_clients=3,          # Number of clients
        epsilon=1.0,            # Privacy budget (lower = more private)
        clipping_norm=1.0,      # Gradient clipping norm
        batch_size=32           # Batch size for training
    )
    
    print("\n" + "="*60)
    print("🎉 Ready to visualize! Run dashboard.py to see results")
    print("="*60)
