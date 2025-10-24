#!/usr/bin/env python3
"""
BERT + Large Dataset Experiment
Uses BERT embeddings for better text processing and 5,000 samples for improved performance.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import os
import warnings
warnings.filterwarnings('ignore')

# BERT imports
from sentence_transformers import SentenceTransformer
import re

def load_yelp_dataset_large(n_samples=5000):
    """Load a larger Yelp dataset with BERT embeddings."""
    print(f"Loading Yelp dataset with {n_samples} samples...")
    
    # Download Yelp data
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/yelp.csv"
    try:
        df = pd.read_csv(url)
        print(f"✅ Downloaded {len(df)} samples from Yelp dataset")
    except:
        print("❌ Failed to download, using sample data")
        # Fallback to sample data
        df = pd.DataFrame({
            'text': [
                "My wife took me here on my birthday for breakfast and it was excellent. The weather was perfect which made sitting outside overlooking their grounds an absolute pleasure.",
                "I have no idea why some people give bad reviews about this place. It goes to show you, you can please everyone. They are probably griping about something that their own fault...",
                "love the gyro plate. Rice is so good and I also dig their candy selection :)",
                "Just okay. The service was good but the food was mediocre. I wouldn't go back.",
                "Amazing food and atmosphere! The staff was friendly and the portions were generous."
            ] * 1000,  # Repeat to get more samples
            'stars': np.random.choice([1, 2, 3, 4, 5], 5000)
        })
    
    # Take the first n_samples
    df = df.head(n_samples)
    
    # Create structured data (independent of targets)
    np.random.seed(42)  # For reproducibility
    structured_data = {
        'price_level': np.random.choice([1, 2, 3, 4], len(df)),
        'cleanliness': np.random.choice([1, 2, 3, 4, 5], len(df)),
        'atmosphere': np.random.choice([1, 2, 3, 4, 5], len(df)),
        'location_rating': np.random.choice([1, 2, 3, 4, 5], len(df)),
        'wait_time': np.random.choice([1, 2, 3, 4, 5], len(df))
    }
    
    # Create targets (correlated but not identical)
    y1 = df['stars'].values / 5.0  # Normalize to 0-1
    y2 = y1 + np.random.normal(0, 0.1, len(df))  # Add noise
    y2 = np.clip(y2, 0, 1)  # Clip to 0-1 range
    
    free_text = df['text'].values
    
    print(f"✅ Dataset loaded: {len(df)} samples")
    print(f"   • y1 range: [{y1.min():.3f}, {y1.max():.3f}]")
    print(f"   • y2 range: [{y2.min():.3f}, {y2.max():.3f}]")
    print(f"   • y1-y2 correlation: {np.corrcoef(y1, y2)[0,1]:.3f}")
    
    return structured_data, free_text, y1, y2

def create_bert_embeddings(texts, model_name='all-MiniLM-L6-v2'):
    """Create BERT embeddings for text data."""
    print(f"Creating BERT embeddings using {model_name}...")
    
    # Load BERT model
    model = SentenceTransformer(model_name)
    
    # Clean and preprocess text
    def clean_text(text):
        if pd.isna(text):
            return ""
        text = str(text)
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\-]', '', text)
        # Truncate very long texts
        if len(text) > 300:
            text = text[:300]
        return text.strip()
    
    cleaned_texts = [clean_text(text) for text in texts]
    
    # Create embeddings
    embeddings = model.encode(cleaned_texts, show_progress_bar=True, batch_size=32)
    
    print(f"✅ BERT embeddings created: {embeddings.shape}")
    return embeddings

def textualize_numerical_features(structured_data):
    """Convert numerical features to text for T2 path."""
    questions = {
        'price_level': {1: 'very cheap', 2: 'cheap', 3: 'moderate', 4: 'expensive'},
        'cleanliness': {1: 'very dirty', 2: 'dirty', 3: 'average', 4: 'clean', 5: 'very clean'},
        'atmosphere': {1: 'terrible atmosphere', 2: 'poor atmosphere', 3: 'average atmosphere', 4: 'good atmosphere', 5: 'excellent atmosphere'},
        'location_rating': {1: 'very inconvenient location', 2: 'inconvenient location', 3: 'average location', 4: 'convenient location', 5: 'very convenient location'},
        'wait_time': {1: 'very long wait', 2: 'long wait', 3: 'average wait', 4: 'short wait', 5: 'very short wait'}
    }
    
    textualized_data = []
    for i in range(len(structured_data['price_level'])):
        textualized_text = f"This restaurant is {questions['price_level'][structured_data['price_level'][i]]}. " + \
                          f"The restaurant is {questions['cleanliness'][structured_data['cleanliness'][i]]}. " + \
                          f"It has {questions['atmosphere'][structured_data['atmosphere'][i]]}. " + \
                          f"The location is {questions['location_rating'][structured_data['location_rating'][i]]}. " + \
                          f"The wait time is {questions['wait_time'][structured_data['wait_time'][i]]}."
        textualized_data.append(textualized_text)
    
    return textualized_data

def prepare_data_bert(structured_data, free_text, y1, y2, test_size=0.3):
    """Prepare data with BERT embeddings."""
    print("Preparing data with BERT embeddings...")
    
    # Create BERT embeddings for original text
    text_embeddings = create_bert_embeddings(free_text)
    
    # Create textualized data and BERT embeddings
    textualized_data = textualize_numerical_features(structured_data)
    textualized_embeddings = create_bert_embeddings(textualized_data)
    
    # Prepare numerical features
    numeric_features = np.column_stack([
        structured_data['price_level'],
        structured_data['cleanliness'],
        structured_data['atmosphere'],
        structured_data['location_rating'],
        structured_data['wait_time']
    ])
    
    # Split data first
    X_numeric_train, X_numeric_test, X_text_train, X_text_test, \
    X_textualized_train, X_textualized_test, y1_train, y1_test, \
    y2_train, y2_test = train_test_split(
        numeric_features, text_embeddings, textualized_embeddings, y1, y2,
        test_size=test_size, random_state=42, stratify=pd.cut(y1, bins=5, labels=False)
    )
    
    # Scale numerical features
    scaler = StandardScaler()
    X_numeric_train = scaler.fit_transform(X_numeric_train)
    X_numeric_test = scaler.transform(X_numeric_test)
    
    # Convert to tensors
    X_numeric_train = torch.FloatTensor(X_numeric_train)
    X_numeric_test = torch.FloatTensor(X_numeric_test)
    X_text_train = torch.FloatTensor(X_text_train)
    X_text_test = torch.FloatTensor(X_text_test)
    X_textualized_train = torch.FloatTensor(X_textualized_train)
    X_textualized_test = torch.FloatTensor(X_textualized_test)
    y1_train = torch.FloatTensor(y1_train)
    y1_test = torch.FloatTensor(y1_test)
    y2_train = torch.FloatTensor(y2_train)
    y2_test = torch.FloatTensor(y2_test)
    
    print(f"Data shapes:")
    print(f"  • X_numeric: {X_numeric_train.shape}")
    print(f"  • X_text: {X_text_train.shape}")
    print(f"  • X_textualized: {X_textualized_train.shape}")
    print(f"  • y1 range: [{y1_train.min():.3f}, {y1_train.max():.3f}]")
    print(f"  • y2 range: [{y2_train.min():.3f}, {y2_train.max():.3f}]")
    print(f"Train samples: {len(X_numeric_train)}")
    print(f"Test samples: {len(X_numeric_test)}")
    
    return (X_numeric_train, X_numeric_test, X_text_train, X_text_test,
            X_textualized_train, X_textualized_test, y1_train, y1_test,
            y2_train, y2_test)

class BERTRoutingModel(nn.Module):
    """Routing model adapted for BERT embeddings."""
    def __init__(self, numeric_dim=5, text_dim=384, hidden_dim=64):
        super().__init__()
        self.numeric_dim = numeric_dim
        self.text_dim = text_dim
        self.hidden_dim = hidden_dim
        
        # Modality router
        self.modality_router = nn.Sequential(
            nn.Linear(numeric_dim + text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 4)  # 4 routing paths: N1, N2, T1, T2
        )
        
        # Task routers
        self.task_router_n1 = nn.Sequential(
            nn.Linear(numeric_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)  # STL vs MTL
        )
        
        self.task_router_n2 = nn.Sequential(
            nn.Linear(numeric_dim + text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )
        
        self.task_router_t1 = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )
        
        self.task_router_t2 = nn.Sequential(
            nn.Linear(text_dim * 2, hidden_dim),  # Original + textualized
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )
        
        # Experts
        self.stl_expert_n1 = nn.Sequential(
            nn.Linear(numeric_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1)
        )
        
        self.stl_expert_n2 = nn.Sequential(
            nn.Linear(numeric_dim + text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1)
        )
        
        self.stl_expert_t1 = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1)
        )
        
        self.stl_expert_t2 = nn.Sequential(
            nn.Linear(text_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1)
        )
        
        self.mtl_expert_n1 = nn.Sequential(
            nn.Linear(numeric_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )
        
        self.mtl_expert_n2 = nn.Sequential(
            nn.Linear(numeric_dim + text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )
        
        self.mtl_expert_t1 = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )
        
        self.mtl_expert_t2 = nn.Sequential(
            nn.Linear(text_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )
    
    def forward(self, numeric, text, textualized):
        batch_size = numeric.size(0)
        
        # Combine inputs for modality routing
        combined_input = torch.cat([numeric, text], dim=1)
        
        # Modality routing
        modality_logits = self.modality_router(combined_input)
        modality_probs = torch.softmax(modality_logits, dim=1)
        
        # Task routing for each path
        task_logits_n1 = self.task_router_n1(numeric)
        task_logits_n2 = self.task_router_n2(combined_input)
        task_logits_t1 = self.task_router_t1(text)
        task_logits_t2 = self.task_router_t2(torch.cat([text, textualized], dim=1))
        
        task_probs_n1 = torch.softmax(task_logits_n1, dim=1)
        task_probs_n2 = torch.softmax(task_logits_n2, dim=1)
        task_probs_t1 = torch.softmax(task_logits_t1, dim=1)
        task_probs_t2 = torch.softmax(task_logits_t2, dim=1)
        
        # Expert predictions
        stl_n1 = self.stl_expert_n1(numeric)
        stl_n2 = self.stl_expert_n2(combined_input)
        stl_t1 = self.stl_expert_t1(text)
        stl_t2 = self.stl_expert_t2(torch.cat([text, textualized], dim=1))
        
        mtl_n1 = self.mtl_expert_n1(numeric)
        mtl_n2 = self.mtl_expert_n2(combined_input)
        mtl_t1 = self.mtl_expert_t1(text)
        mtl_t2 = self.mtl_expert_t2(torch.cat([text, textualized], dim=1))
        
        # Weighted combination
        outputs = torch.zeros(batch_size, 2)
        
        # N1 path
        n1_output = task_probs_n1[:, 0:1] * stl_n1 + task_probs_n1[:, 1:2] * mtl_n1[:, 0:1]
        outputs += modality_probs[:, 0:1] * torch.cat([n1_output, n1_output], dim=1)
        
        # N2 path
        n2_output = task_probs_n2[:, 0:1] * stl_n2 + task_probs_n2[:, 1:2] * mtl_n2[:, 0:1]
        outputs += modality_probs[:, 1:2] * torch.cat([n2_output, n2_output], dim=1)
        
        # T1 path
        t1_output = task_probs_t1[:, 0:1] * stl_t1 + task_probs_t1[:, 1:2] * mtl_t1[:, 0:1]
        outputs += modality_probs[:, 2:3] * torch.cat([t1_output, t1_output], dim=1)
        
        # T2 path
        t2_output = task_probs_t2[:, 0:1] * stl_t2 + task_probs_t2[:, 1:2] * mtl_t2[:, 0:1]
        outputs += modality_probs[:, 3:4] * torch.cat([t2_output, t2_output], dim=1)
        
        return outputs, modality_probs, (task_probs_n1, task_probs_n2, task_probs_t1, task_probs_t2)

def train_bert_model(model, train_loader, val_loader, device, n_epochs=50):
    """Train the BERT routing model."""
    print("Training BERT routing model...")
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 15
    
    for epoch in range(n_epochs):
        # Training
        model.train()
        train_loss = 0
        for batch in train_loader:
            numeric, text, textualized, y1, y2 = [b.to(device) for b in batch]
            targets = torch.stack([y1, y2], dim=1)
            
            optimizer.zero_grad()
            outputs, _, _ = model(numeric, text, textualized)
            loss = criterion(outputs, targets)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        if epoch % 5 == 0:
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch in val_loader:
                    numeric, text, textualized, y1, y2 = [b.to(device) for b in batch]
                    targets = torch.stack([y1, y2], dim=1)
                    
                    outputs, _, _ = model(numeric, text, textualized)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item()
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Train Loss = {train_loss/len(train_loader):.4f}, Val Loss = {val_loss/len(val_loader):.4f}")
    
    print("✅ Training completed")

def evaluate_bert_model(model, test_loader, device):
    """Evaluate the BERT routing model."""
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in test_loader:
            numeric, text, textualized, y1, y2 = [b.to(device) for b in batch]
            targets = torch.stack([y1, y2], dim=1)
            
            outputs, _, _ = model(numeric, text, textualized)
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    
    # Calculate metrics
    mse_t1 = mean_squared_error(all_targets[:, 0], all_preds[:, 0])
    mse_t2 = mean_squared_error(all_targets[:, 1], all_preds[:, 1])
    r2_t1 = r2_score(all_targets[:, 0], all_preds[:, 0])
    r2_t2 = r2_score(all_targets[:, 1], all_preds[:, 1])
    
    return {
        'mse_t1': mse_t1,
        'mse_t2': mse_t2,
        'r2_t1': r2_t1,
        'r2_t2': r2_t2
    }

def create_bert_baselines(X_numeric_train, X_numeric_test, X_text_train, X_text_test,
                         X_textualized_train, X_textualized_test, y1_train, y1_test,
                         y2_train, y2_test):
    """Create baseline models using BERT embeddings."""
    print("Creating BERT baseline models...")
    
    results = {}
    
    # Ridge regression baselines
    # Numeric only
    ridge_numeric = Ridge(alpha=1.0)
    ridge_numeric.fit(X_numeric_train.numpy(), y1_train.numpy())
    pred_numeric = ridge_numeric.predict(X_numeric_test.numpy())
    results['Ridge_Numeric'] = {
        'mse_t1': mean_squared_error(y1_test.numpy(), pred_numeric),
        'r2_t1': r2_score(y1_test.numpy(), pred_numeric),
        'mse_t2': mean_squared_error(y2_test.numpy(), pred_numeric),
        'r2_t2': r2_score(y2_test.numpy(), pred_numeric)
    }
    
    # Text only
    ridge_text = Ridge(alpha=1.0)
    ridge_text.fit(X_text_train.numpy(), y1_train.numpy())
    pred_text = ridge_text.predict(X_text_test.numpy())
    results['Ridge_Text'] = {
        'mse_t1': mean_squared_error(y1_test.numpy(), pred_text),
        'r2_t1': r2_score(y1_test.numpy(), pred_text),
        'mse_t2': mean_squared_error(y2_test.numpy(), pred_text),
        'r2_t2': r2_score(y2_test.numpy(), pred_text)
    }
    
    # Combined (numeric + text)
    X_combined_train = np.hstack([X_numeric_train.numpy(), X_text_train.numpy()])
    X_combined_test = np.hstack([X_numeric_test.numpy(), X_text_test.numpy()])
    ridge_combined = Ridge(alpha=1.0)
    ridge_combined.fit(X_combined_train, y1_train.numpy())
    pred_combined = ridge_combined.predict(X_combined_test)
    results['Ridge_Combined'] = {
        'mse_t1': mean_squared_error(y1_test.numpy(), pred_combined),
        'r2_t1': r2_score(y1_test.numpy(), pred_combined),
        'mse_t2': mean_squared_error(y2_test.numpy(), pred_combined),
        'r2_t2': r2_score(y2_test.numpy(), pred_combined)
    }
    
    # T2 path (text + textualized)
    X_t2_train = np.hstack([X_text_train.numpy(), X_textualized_train.numpy()])
    X_t2_test = np.hstack([X_text_test.numpy(), X_textualized_test.numpy()])
    ridge_t2 = Ridge(alpha=1.0)
    ridge_t2.fit(X_t2_train, y1_train.numpy())
    pred_t2 = ridge_t2.predict(X_t2_test)
    results['Ridge_T2'] = {
        'mse_t1': mean_squared_error(y1_test.numpy(), pred_t2),
        'r2_t1': r2_score(y1_test.numpy(), pred_t2),
        'mse_t2': mean_squared_error(y2_test.numpy(), pred_t2),
        'r2_t2': r2_score(y2_test.numpy(), pred_t2)
    }
    
    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_split=10, random_state=42)
    rf.fit(X_combined_train, y1_train.numpy())
    pred_rf = rf.predict(X_combined_test)
    results['RandomForest'] = {
        'mse_t1': mean_squared_error(y1_test.numpy(), pred_rf),
        'r2_t1': r2_score(y1_test.numpy(), pred_rf),
        'mse_t2': mean_squared_error(y2_test.numpy(), pred_rf),
        'r2_t2': r2_score(y2_test.numpy(), pred_rf)
    }
    
    return results

def print_bert_results(routing_results, baseline_results):
    """Print results in a formatted table."""
    print("=" * 100)
    print("BERT + LARGE DATASET RESULTS")
    print("=" * 100)
    print(f"{'Model':<20} {'MSE_T1':<10} {'MSE_T2':<10} {'R2_T1':<10} {'R2_T2':<10}")
    print("-" * 100)
    
    # Routing model
    print(f"{'BERT_Routing':<20} {routing_results['mse_t1']:<10.4f} {routing_results['mse_t2']:<10.4f} "
          f"{routing_results['r2_t1']:<10.4f} {routing_results['r2_t2']:<10.4f}")
    
    # Baselines
    for model_name, results in baseline_results.items():
        r2_t1_flag = "❌" if results['r2_t1'] < 0 else ""
        r2_t2_flag = "❌" if results['r2_t2'] < 0 else ""
        print(f"{model_name:<20} {results['mse_t1']:<10.4f} {results['mse_t2']:<10.4f} "
              f"{results['r2_t1']:<10.4f}{r2_t1_flag} {results['r2_t2']:<10.4f}{r2_t2_flag}")
    
    # Summary
    print("-" * 100)
    negative_r2_count = sum(1 for results in baseline_results.values() 
                           if results['r2_t1'] < 0 or results['r2_t2'] < 0)
    total_models = len(baseline_results)
    
    print(f"📊 SUMMARY:")
    print(f"   • Models with negative R²: {negative_r2_count}/{total_models}")
    print(f"   • BERT Routing R² Task 1: {routing_results['r2_t1']:.4f}")
    print(f"   • BERT Routing R² Task 2: {routing_results['r2_t2']:.4f}")
    
    if routing_results['r2_t1'] > 0 and routing_results['r2_t2'] > 0:
        print("   • ✅ SUCCESS - BERT Routing has positive R² scores!")
    else:
        print("   • ❌ ISSUE - BERT Routing still has negative R²")

def main():
    """Main experiment function."""
    print("=" * 100)
    print("BERT + LARGE DATASET EXPERIMENT")
    print("=" * 100)
    
    # Load dataset
    structured_data, free_text, y1, y2 = load_yelp_dataset_large(n_samples=5000)
    
    # Prepare data with BERT
    (X_numeric_train, X_numeric_test, X_text_train, X_text_test,
     X_textualized_train, X_textualized_test, y1_train, y1_test,
     y2_train, y2_test) = prepare_data_bert(structured_data, free_text, y1, y2)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create data loaders
    train_dataset = TensorDataset(X_numeric_train, X_text_train, X_textualized_train, y1_train, y2_train)
    test_dataset = TensorDataset(X_numeric_test, X_text_test, X_textualized_test, y1_test, y2_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 1. Train BERT Routing Model
    print("\n1. Training BERT Routing Model...")
    model = BERTRoutingModel(numeric_dim=5, text_dim=384, hidden_dim=64).to(device)
    train_bert_model(model, train_loader, test_loader, device, n_epochs=50)
    
    # 2. Evaluate BERT Routing Model
    print("\n2. Evaluating BERT Routing Model...")
    routing_results = evaluate_bert_model(model, test_loader, device)
    
    # 3. Create BERT Baselines
    print("\n3. Creating BERT Baseline Models...")
    baseline_results = create_bert_baselines(
        X_numeric_train, X_numeric_test, X_text_train, X_text_test,
        X_textualized_train, X_textualized_test, y1_train, y1_test,
        y2_train, y2_test
    )
    
    # 4. Print Results
    print("\n4. Results:")
    print_bert_results(routing_results, baseline_results)
    
    # 5. Save Results
    os.makedirs('experiments/results/bert_large', exist_ok=True)
    
    # Save routing results
    routing_df = pd.DataFrame([routing_results])
    routing_df.to_csv('experiments/results/bert_large/routing_results.csv', index=False)
    
    # Save baseline results
    baseline_df = pd.DataFrame(baseline_results).T
    baseline_df.to_csv('experiments/results/bert_large/baseline_results.csv')
    
    print(f"\n✅ Results saved to: experiments/results/bert_large/")

if __name__ == "__main__":
    main() 