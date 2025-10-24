#!/usr/bin/env python3
"""
Setup script for Multitask Modality Routing repository.

This script helps set up the environment and verify installation.
"""

import subprocess
import sys
import os


def check_python_version():
    """Check if Python version is compatible."""
    print("Checking Python version...")
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ is required. Current version:", sys.version)
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    return True


def install_requirements():
    """Install required packages."""
    print("\nInstalling requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False


def verify_installation():
    """Verify that key packages are installed."""
    print("\nVerifying installation...")
    
    required_packages = [
        "torch",
        "numpy", 
        "scikit-learn",
        "matplotlib",
        "pandas",
        "transformers",
        "sentence_transformers"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        return False
    
    print("\n✅ All required packages are installed")
    return True


def test_basic_functionality():
    """Test basic functionality of the routing model."""
    print("\nTesting basic functionality...")
    
    try:
        # Test imports
        sys.path.append('src')
        from models.modality_router import RoutingModel
        from utils.simulate_multitask_gp import simulate_multitask_data
        
        # Test data generation
        X_numeric, X_text, y1, y2 = simulate_multitask_data(n_samples=100, random_state=42)
        print(f"✅ Data generation: {X_numeric.shape}, {X_text.shape}")
        
        # Test model creation
        model = RoutingModel(
            input_dim_numeric=X_numeric.shape[1],
            input_dim_text=X_text.shape[1],
            hidden_dim=16
        )
        print(f"✅ Model creation: {sum(p.numel() for p in model.parameters())} parameters")
        
        # Test forward pass
        import torch
        x_numeric = torch.FloatTensor(X_numeric[:10])
        x_text = torch.FloatTensor(X_text[:10])
        
        pred1, pred2, mod_probs, task_probs = model(x_numeric, x_text)
        print(f"✅ Forward pass: {pred1.shape}, {pred2.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False


def create_directories():
    """Create necessary directories."""
    print("\nCreating directories...")
    
    directories = [
        "examples/output",
        "experiments/results/paper_results",
        "experiments/results/rebuttal_results"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created {directory}")


def main():
    """Main setup function."""
    print("="*60)
    print("MULTITASK MODALITY ROUTING - SETUP SCRIPT")
    print("="*60)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install requirements
    if not install_requirements():
        print("\n❌ Setup failed at requirements installation")
        sys.exit(1)
    
    # Verify installation
    if not verify_installation():
        print("\n❌ Setup failed at package verification")
        sys.exit(1)
    
    # Test basic functionality
    if not test_basic_functionality():
        print("\n❌ Setup failed at functionality test")
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    print("\n" + "="*60)
    print("🎉 SETUP COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nNext steps:")
    print("1. Run the basic example:")
    print("   python examples/basic_example.py")
    print("\n2. Train the routing model:")
    print("   python experiments/paper_experiments/train_routing.py")
    print("\n3. Check the README.md for more details")
    print("\nHappy coding! 🚀")


if __name__ == "__main__":
    main()
