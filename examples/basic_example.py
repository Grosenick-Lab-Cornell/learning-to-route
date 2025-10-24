#!/usr/bin/env python3
"""
Example script demonstrating basic usage of the Multitask Modality Routing model.

This script shows how to:
1. Load synthetic data
2. Train the routing model
3. Evaluate performance
4. Analyze routing behavior

Usage:
    python examples/basic_example.py
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

from src.models.modality_router import RoutingModel
from src.utils.simulate_multitask_gp import simulate_multitask_data
from src.utils.plotting import plot_routing_heatmap, plot_prediction_analysis


def main():
    """Run basic example with synthetic data."""
    print("="*60)
    print("MULTITASK MODALITY ROUTING - BASIC EXAMPLE")
    print("="*60)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Generate synthetic data
    print("\n1. Generating synthetic data...")
    X_numeric, X_text, y1, y2 = simulate_multitask_data(n_samples=1000, random_state=42)
    
    print(f"   • Numeric features shape: {X_numeric.shape}")
    print(f"   • Text features shape: {X_text.shape}")
    print(f"   • Task 1 targets shape: {y1.shape}")
    print(f"   • Task 2 targets shape: {y2.shape}")
    
    # Prepare data
    print("\n2. Preparing data...")
    from sklearn.preprocessing import StandardScaler
    
    # Normalize features
    scaler_numeric = StandardScaler()
    scaler_text = StandardScaler()
    
    X_numeric_norm = scaler_numeric.fit_transform(X_numeric)
    X_text_norm = scaler_text.fit_transform(X_text)
    
    # Normalize targets
    scaler_y1 = StandardScaler()
    scaler_y2 = StandardScaler()
    
    y1_norm = scaler_y1.fit_transform(y1.reshape(-1, 1)).flatten()
    y2_norm = scaler_y2.fit_transform(y2.reshape(-1, 1)).flatten()
    
    # Create datasets
    train_size = int(0.8 * len(X_numeric_norm))
    
    train_dataset = TensorDataset(
        torch.FloatTensor(X_numeric_norm[:train_size]),
        torch.FloatTensor(X_text_norm[:train_size]),
        torch.FloatTensor(y1_norm[:train_size]),
        torch.FloatTensor(y2_norm[:train_size])
    )
    
    test_dataset = TensorDataset(
        torch.FloatTensor(X_numeric_norm[train_size:]),
        torch.FloatTensor(X_text_norm[train_size:]),
        torch.FloatTensor(y1_norm[train_size:]),
        torch.FloatTensor(y2_norm[train_size:])
    )
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    print(f"   • Train samples: {len(train_dataset)}")
    print(f"   • Test samples: {len(test_dataset)}")
    
    # Create model
    print("\n3. Creating routing model...")
    model = RoutingModel(
        input_dim_numeric=X_numeric.shape[1],
        input_dim_text=X_text.shape[1],
        hidden_dim=32
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   • Total parameters: {total_params:,}")
    
    # Training setup
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()
    
    # Train model
    print("\n4. Training model...")
    model.train()
    train_losses = []
    
    for epoch in range(50):  # Reduced for example
        epoch_loss = 0.0
        for batch in train_loader:
            x_numeric, x_text, y1_batch, y2_batch = batch
            x_numeric, x_text = x_numeric.to(device), x_text.to(device)
            y1_batch, y2_batch = y1_batch.to(device), y2_batch.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            pred1, pred2, mod_probs, task_probs = model(x_numeric, x_text)
            
            # Compute loss
            loss1 = criterion(pred1.squeeze(), y1_batch)
            loss2 = criterion(pred2.squeeze(), y2_batch)
            total_loss = loss1 + loss2
            
            # Backward pass
            total_loss.backward()
            optimizer.step()
            
            epoch_loss += total_loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        if epoch % 10 == 0:
            print(f"   Epoch {epoch:3d}: Loss = {avg_loss:.4f}")
    
    # Evaluate model
    print("\n5. Evaluating model...")
    model.eval()
    test_losses = []
    all_mod_probs = []
    all_task_probs = []
    
    with torch.no_grad():
        for batch in test_loader:
            x_numeric, x_text, y1_batch, y2_batch = batch
            x_numeric, x_text = x_numeric.to(device), x_text.to(device)
            y1_batch, y2_batch = y1_batch.to(device), y2_batch.to(device)
            
            pred1, pred2, mod_probs, task_probs = model(x_numeric, x_text)
            
            loss1 = criterion(pred1.squeeze(), y1_batch)
            loss2 = criterion(pred2.squeeze(), y2_batch)
            total_loss = loss1 + loss2
            
            test_losses.append(total_loss.item())
            all_mod_probs.append(mod_probs.cpu().numpy())
            all_task_probs.append(task_probs.cpu().numpy())
    
    avg_test_loss = np.mean(test_losses)
    print(f"   • Average test loss: {avg_test_loss:.4f}")
    
    # Analyze routing behavior
    print("\n6. Analyzing routing behavior...")
    all_mod_probs = np.vstack(all_mod_probs)
    all_task_probs = np.vstack(all_task_probs)
    
    print("   Modality routing probabilities:")
    print(f"   • N1 (numeric only): {all_mod_probs[:, 0].mean():.3f} ± {all_mod_probs[:, 0].std():.3f}")
    print(f"   • N2 (numeric + text): {all_mod_probs[:, 1].mean():.3f} ± {all_mod_probs[:, 1].std():.3f}")
    print(f"   • T1 (text only): {all_mod_probs[:, 2].mean():.3f} ± {all_mod_probs[:, 2].std():.3f}")
    print(f"   • T2 (text + textualized): {all_mod_probs[:, 3].mean():.3f} ± {all_mod_probs[:, 3].std():.3f}")
    
    print("\n   Task routing probabilities:")
    print(f"   • STL (Single-Task): {all_task_probs[:, 0].mean():.3f} ± {all_task_probs[:, 0].std():.3f}")
    print(f"   • MTL (Multi-Task): {all_task_probs[:, 1].mean():.3f} ± {all_task_probs[:, 1].std():.3f}")
    
    # Create output directory
    os.makedirs("examples/output", exist_ok=True)
    
    # Plot results
    print("\n7. Generating plots...")
    
    # Training curve
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Progress')
    plt.legend()
    plt.grid(True)
    plt.savefig('examples/output/training_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Routing heatmap
    plt.figure(figsize=(12, 8))
    plt.imshow(all_mod_probs.T, aspect='auto', cmap='viridis')
    plt.colorbar(label='Routing Probability')
    plt.xlabel('Sample Index')
    plt.ylabel('Modality Path')
    plt.title('Modality Routing Probabilities')
    plt.yticks(range(4), ['N1', 'N2', 'T1', 'T2'])
    plt.savefig('examples/output/routing_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("   • Plots saved to examples/output/")
    
    print("\n" + "="*60)
    print("EXAMPLE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("Check examples/output/ for generated plots and results.")


if __name__ == "__main__":
    main()
