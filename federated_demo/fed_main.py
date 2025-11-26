"""
Main Federated Learning Script
Orchestrates the federated learning process with 3 clients
Combines Health-FedNet and Differential Privacy mechanisms
"""

import torch
import torch.utils.data as data_utils
from torchvision import datasets, transforms
import numpy as np
from client import FederatedClient
from server import FederatedServer
from model import SimpleMLP
import json
import os


def create_non_iid_partitions(dataset, num_clients=3, num_classes=10):
    """
    Create non-IID (non-independent and identically distributed) partitions
    to simulate healthcare data silos as discussed in both papers.
    
    Each client gets samples from only 2-3 classes to simulate data heterogeneity.
    
    Args:
        dataset: Full dataset
        num_clients: Number of client partitions
        num_classes: Total number of classes in dataset
        
    Returns:
        List of indices for each client
    """
    # Group indices by class
    class_indices = [[] for _ in range(num_classes)]
    
    for idx, (_, label) in enumerate(dataset):
        class_indices[label].append(idx)
    
    # Shuffle classes for each client
    client_indices = [[] for _ in range(num_clients)]
    classes_per_client = max(1, num_classes // num_clients)
    
    class_assignment = np.array_split(np.arange(num_classes), num_clients)
    
    for client_id in range(num_clients):
        classes = class_assignment[client_id]
        for cls in classes:
            client_indices[client_id].extend(class_indices[cls])
        
        # Shuffle within client
        np.random.shuffle(client_indices[client_id])
    
    return client_indices


def prepare_data(num_clients=3, batch_size=32, data_dir='./data'):
    """
    Prepare MNIST dataset and create non-IID partitions.
    
    Args:
        num_clients: Number of clients
        batch_size: Batch size for training
        data_dir: Directory to store MNIST data
        
    Returns:
        Tuple of (clients_train_loaders, clients_test_loaders, server_test_loader)
    """
    # Try to download MNIST, fall back to synthetic data if network fails
    try:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    except Exception as e:
        print(f"[Warning] Could not download MNIST: {str(e)}")
        print("[Using] Generating synthetic data instead...")
        
        # Generate synthetic data
        np.random.seed(42)
        n_train = 6000
        n_test = 1000
        
        X_train = np.random.randn(n_train, 784).astype(np.float32) / 255.0
        y_train = np.random.randint(0, 10, n_train)
        X_test = np.random.randn(n_test, 784).astype(np.float32) / 255.0
        y_test = np.random.randint(0, 10, n_test)
        
        # Create synthetic datasets
        train_dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_train),
            torch.LongTensor(y_train)
        )
        test_dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_test),
            torch.LongTensor(y_test)
        )
        
        class_indices = [[] for _ in range(10)]
        for idx, (_, label) in enumerate(train_dataset):
            class_indices[label.item()].append(idx)
        
        # Create non-IID partitions
        client_train_indices = [[] for _ in range(num_clients)]
        class_assignment = np.array_split(np.arange(10), num_clients)
        
        for client_id in range(num_clients):
            classes = class_assignment[client_id]
            for cls in classes:
                client_train_indices[client_id].extend(class_indices[cls])
            np.random.shuffle(client_train_indices[client_id])
        
        # Create DataLoaders for each client
        clients_train_loaders = []
        clients_test_loaders = []
        
        for client_id in range(num_clients):
            sampler = data_utils.SubsetRandomSampler(client_train_indices[client_id])
            train_loader = data_utils.DataLoader(
                train_dataset,
                batch_size=batch_size,
                sampler=sampler
            )
            clients_train_loaders.append(train_loader)
            
            test_sampler = data_utils.RandomSampler(test_dataset, num_samples=min(200, len(test_dataset)))
            test_loader = data_utils.DataLoader(
                test_dataset,
                batch_size=batch_size,
                sampler=test_sampler
            )
            clients_test_loaders.append(test_loader)
        
        server_test_loader = data_utils.DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        
        return clients_train_loaders, clients_test_loaders, server_test_loader
    
    # Continue with MNIST if download succeeded
    # Create non-IID partitions for training data
    client_train_indices = create_non_iid_partitions(train_dataset, num_clients=num_clients)
    
    # Create DataLoaders for each client
    clients_train_loaders = []
    clients_test_loaders = []
    
    for client_id in range(num_clients):
        # Train loader for this client
        sampler = data_utils.SubsetRandomSampler(client_train_indices[client_id])
        train_loader = data_utils.DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler
        )
        clients_train_loaders.append(train_loader)
        
        # Test loader (use subset of test data for local evaluation)
        test_sampler = data_utils.RandomSampler(test_dataset, num_samples=2000)
        test_loader = data_utils.DataLoader(
            test_dataset,
            batch_size=batch_size,
            sampler=test_sampler
        )
        clients_test_loaders.append(test_loader)
    
    # Server test loader (all test data)
    server_test_loader = data_utils.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )
    
    return clients_train_loaders, clients_test_loaders, server_test_loader


def federated_learning_round(server, clients, round_num, server_test_loader, device='cpu'):
    """
    Execute a single federated learning round.
    
    Steps:
    1. Clients train locally
    2. Clients evaluate and send noisy updates
    3. Server aggregates with adaptive weighting
    4. Server sends global model back to clients
    
    Args:
        server: FederatedServer instance
        clients: List of FederatedClient instances
        round_num: Current round number
        server_test_loader: DataLoader for server evaluation
        device: Device to run on
        
    Returns:
        Dictionary with round metrics
    """
    print(f"\n{'='*60}")
    print(f"Federated Learning Round {round_num}")
    print(f"{'='*60}")
    
    # Step 1: Local training
    print(f"[Round {round_num}] Clients training locally...")
    for client_id, client in enumerate(clients):
        client.train_epoch(epochs=1)
        print(f"  Client {client_id}: Loss = {client.local_loss:.4f}")
    
    # Step 2: Local evaluation and DP update generation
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
    
    # Step 3: Server aggregation with adaptive weighting
    print(f"[Round {round_num}] Server aggregating updates...")
    server.aggregate_updates(client_updates, client_accuracies)
    
    print(f"[Round {round_num}] Adaptive weights: {[f'{w:.4f}' for w in server.adaptive_weights]}")
    
    # Step 4: Send global model back to clients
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


def main(num_rounds=5, num_clients=3, epsilon=1.0, clipping_norm=1.0):
    """
    Main federated learning orchestration.
    
    Args:
        num_rounds: Number of federated rounds
        num_clients: Number of clients
        epsilon: Differential privacy budget
        clipping_norm: Gradient clipping norm
    """
    print("\n" + "="*60)
    print("Federated Learning Prototype")
    print("Based on Health-FedNet & Differential Privacy FL")
    print("="*60)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    print(f"Number of clients: {num_clients}")
    print(f"Number of rounds: {num_rounds}")
    print(f"Epsilon (privacy budget): {epsilon}")
    print(f"Clipping norm: {clipping_norm}")
    
    # Prepare data
    print("\n[Setup] Preparing non-IID MNIST data...")
    clients_train_loaders, clients_test_loaders, server_test_loader = prepare_data(
        num_clients=num_clients,
        batch_size=32
    )
    
    # Initialize global model
    print("[Setup] Initializing global model...")
    global_model = SimpleMLP().to(device)
    global_weights = global_model.state_dict()
    
    # Initialize server
    print("[Setup] Initializing server...")
    server = FederatedServer(global_weights, num_clients=num_clients)
    server.server_test_loader = server_test_loader  # Store for evaluation
    
    # Initialize clients
    print("[Setup] Initializing clients...")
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
        print(f"  Client {client_id} initialized")
    
    # Federated learning rounds
    history = []
    
    for round_num in range(1, num_rounds + 1):
        round_metrics = federated_learning_round(server, clients, round_num, server_test_loader, device=device)
        history.append(round_metrics)
    
    # Final results
    print(f"\n{'='*60}")
    print("Federated Learning Complete")
    print(f"{'='*60}")
    print(f"Final Global Model Accuracy: {server.global_accuracy:.4f}")
    print(f"Final Client Accuracies: {[f'{acc:.4f}' for acc in server.client_accuracies]}")
    print(f"Final Adaptive Weights: {[f'{w:.4f}' for w in server.adaptive_weights]}")
    
    # Save history
    history_file = 'fl_history.json'
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\nHistory saved to {history_file}")
    
    return server, clients, history


if __name__ == "__main__":
    # Run with default parameters
    server, clients, history = main(
        num_rounds=5,
        num_clients=3,
        epsilon=1.0,
        clipping_norm=1.0
    )
