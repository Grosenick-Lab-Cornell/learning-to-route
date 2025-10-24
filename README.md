# Learning to Route: Per-Sample Adaptive Routing for Multimodal Multitask Prediction

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the implementation and experimental code for our NeurIPS 2025 paper on **Learning to Route: Per-Sample Adaptive Routing for Multimodal Multitask Prediction**. The paper includes experiments on both synthetic and real-world datasets to demonstrate the model's effectiveness and generalizability.

## 🎯 Overview

Our routing model introduces a flexible architecture that can dynamically choose between different modality paths (N1, N2, T1, T2) and expert types (STL vs MTL) based on input characteristics. This enables effective learning across diverse multimodal tasks while providing interpretable routing decisions.

### Key Features
- **Adaptive Modality Routing**: Dynamically selects between numeric-only, text-only, and multimodal paths
- **Task-Specific Experts**: Routes to Single-Task Learning (STL) or Multi-Task Learning (MTL) experts
- **Interpretable Decisions**: Provides routing probabilities explaining model behavior
- **Strong Performance**: Outperforms BERT-based baselines across multiple real-world datasets

## 📁 Repository Structure

```
├── src/                           # Core implementation
│   ├── models/
│   │   ├── modality_router.py    # Main routing model architecture
│   │   └── base_model.py         # Base model classes
│   └── utils/
│       ├── simulate_multitask_gp.py  # Synthetic data generation
│       ├── plotting.py           # Visualization utilities
│       └── common.py            # Common utilities
├── experiments/
│   ├── synthetic_experiments/    # Synthetic dataset experiments
│   │   └── train_routing.py     # Main training script
│   ├── real_datasets/            # Real-world dataset experiments
│   │   ├── fair_ablation_study.py
│   │   ├── strong_baselines_comparison.py
│   │   ├── comprehensive_real_ablation.py
│   │   └── test_real_datasets.py
│   ├── analysis/                 # Analysis and visualization
│   │   └── analyze_routing.py
│   └── results/                  # Experimental results
│       ├── synthetic_results/    # Synthetic dataset results
│       └── real_dataset_results/ # Real-world dataset results
├── requirements.txt              # Dependencies
└── README.md                     # This file
```

## 🚀 Quick Start

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/multitask-modality-routing.git
   cd multitask-modality-routing
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Basic Usage

**Train the routing model on synthetic data:**
```bash
python experiments/synthetic_experiments/train_routing.py \
    --n_samples 1000 \
    --batch_size 32 \
    --n_epochs 100 \
    --output_dir experiments/results/synthetic_results
```

**Analyze routing behavior:**
```bash
python experiments/analysis/analyze_routing.py \
    --results_dir experiments/results/synthetic_results
```

## 📊 Experimental Results

### Synthetic Dataset Results
- **Modality Routing**: Effective adaptation across N1, N2, T1, T2 paths
- **Task Routing**: Successful STL vs MTL expert selection
- **Performance**: Consistent improvements over baseline methods

### Real-World Dataset Results

#### Strong Baselines Comparison (Yelp Dataset)
| Model | MSE_T1 | MSE_T2 | R²_T1 | R²_T2 | Avg R² |
|-------|--------|--------|-------|-------|--------|
| BERT Task-Specific Head | 0.2080 | 0.2019 | 0.0413 | -0.0012 | 0.0201 |
| Multimodal BERT Fusion | 0.2103 | 0.2026 | 0.0338 | -0.0000 | 0.0169 |
| Med-BERT Variant | 0.2078 | 0.2022 | 0.0888 | -0.0002 | **0.0443** |
| GatorTron-Style | 0.2099 | 0.2034 | 0.0676 | -0.0047 | 0.0315 |
| **Our Routing Model** | 0.2058 | 0.2019 | **0.1247** | -0.0130 | **0.0559** |

#### Multi-Dataset Validation
The paper includes comprehensive evaluation across four datasets:

1. **Synthetic Dataset**: Multi-task Gaussian Process simulation for proof-of-concept
2. **Yelp Reviews**: Rating prediction + sentiment analysis  
3. **Rate My Professor**: Rating prediction + difficulty estimation
4. **Customer Satisfaction**: Satisfaction prediction + recommendation likelihood

## 🔬 Model Architecture

### Modality Router
The modality router decides between four processing paths:
- **N1**: Numeric features only
- **N2**: Numeric + text embeddings (concatenated)
- **T1**: Text embeddings only
- **T2**: Text + textualized numeric features

### Task Router
For each modality path, the task router selects between:
- **STL**: Single-Task Learning expert
- **MTL**: Multi-Task Learning expert

### Mathematical Formulation

The routing probabilities are computed as:

```
p_mod = softmax(W_mod · [x_numeric; x_text] + b_mod)
p_task = softmax(W_task · x_path + b_task)
```

Where `x_path` represents the processed features for each modality path.

## 🧪 Experiments

### Synthetic Dataset Experiments
```bash
# Train on synthetic data
python experiments/synthetic_experiments/train_routing.py --help
```

### Real-World Dataset Experiments
```bash
# Fair ablation study
python experiments/real_datasets/fair_ablation_study.py

# Strong baselines comparison
python experiments/real_datasets/strong_baselines_comparison.py

# Multi-dataset ablation
python experiments/real_datasets/comprehensive_real_ablation.py
```

## 📈 Key Findings

1. **Adaptive Routing Effectiveness**: The routing mechanism successfully adapts to different input characteristics and task requirements.

2. **Superior Performance**: Our model outperforms BERT-based baselines across multiple real-world datasets.

3. **Interpretable Decisions**: Routing probabilities provide insights into model behavior and decision-making.

4. **Generalizability**: Consistent performance across diverse domains (reviews, surveys, ratings) and both synthetic and real-world datasets.

## 🔧 Technical Details

- **Framework**: PyTorch 1.9+
- **Text Processing**: Sentence Transformers (all-MiniLM-L6-v2)
- **Optimization**: Adam optimizer with learning rate scheduling
- **Regularization**: Entropy regularization to prevent expert collapse
- **Loss Function**: Mean Squared Error (MSE) for regression tasks

## 📚 Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{ajirak2025learning,
  title={Learning to Route: Per-Sample Adaptive Routing for Multimodal Multitask Prediction},
  author={Ajirak, Marzieh and Bein, Oded and Bowen, Ellen Rose and Kanellopoulos, Dora and Falk, Avital and Gunning, Faith M and Solomonov, Nili and Grosenick, Logan},
  journal={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2025}
}
```

---

**Note**: This repository contains supplementary code for our NeurIPS 2025 submission. The paper includes comprehensive experiments on both synthetic and real-world datasets to demonstrate the model's effectiveness and generalizability.