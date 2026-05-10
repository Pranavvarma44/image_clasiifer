# CIFAR-10H Human Uncertainty Modeling with ResNet-18

## Overview

This project trains deep learning models to predict **human label uncertainty** using the **CIFAR-10H** dataset.

Unlike standard image classification, where each image has a single hard label, CIFAR-10H provides a **probability distribution over 10 classes** derived from multiple human annotators. These soft labels capture how much humans disagree about each image.

The main goals of this project are to predict:

- The full human label distribution
- The entropy (uncertainty) of human annotations
- Which images humans find ambiguous

---

## Dataset

### CIFAR-10

- 60,000 color images
- 10 object classes
- Image size: 32 × 32 pixels

#### Classes

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

---

### CIFAR-10H

CIFAR-10H extends the CIFAR-10 test set by collecting multiple human annotations for each image.

For each of the 10,000 test images, the dataset provides:

- A 10-dimensional probability distribution
- Human disagreement information
- Shannon entropy values

#### Example Soft Label Distribution

```text
[0.70, 0.05, 0.02, 0.15, 0.01, 0.04, 0.01, 0.01, 0.00, 0.01]
```

This indicates that most annotators classified the image as a cat, while some classified it as a dog.

---

## Project Objectives

1. Download and validate CIFAR-10H soft labels
2. Compute annotator entropy
3. Visualize uncertainty distributions
4. Pretrain a ResNet-18 on CIFAR-10 hard labels
5. Fine-tune on CIFAR-10H soft labels
6. Compare multiple loss functions
7. Evaluate calibration and uncertainty prediction
8. Perform ablation studies
9. Test robustness under image corruptions

---

## Project Structure

```text
image_classifier/
│
│
├── notebooks/
│   └── Untitled6.ipynb
│
└── results/
    ├── ablation_results/
    │   ├── ablation_a_results.json
    │   ├── ablation_c_results.json
    │   ├── ablation_d_results.json
    │   └── ablation_summary.png
    │
    ├── analysis/
    │   ├── failure_overestimate.png
    │   ├── failure_underestimate.png
    │   └── gradcam_analysis.png
    │
    ├── performance_evaluation/
    │   ├── entropy_scatter.png
    │   ├── metric_comparison.png
    │   └── qualitative_examples.png
    │
    ├── robustness_results/
    │   ├── robustness_b.png
    │   ├── robustness_c.json
    │   └── robustness_c.png
    │
    ├── data_visualisations.png
    └── finetune_curves.png
```

---

## Installation

```bash
pip install requests numpy matplotlib torch torchvision scipy
```

Optional:

```bash
pip install opencv-python
```

---

## Entropy Computation

Human uncertainty is measured using Shannon entropy:

```text
H(p) = -Σ p_i log₂(p_i)
```

- Low entropy → Humans strongly agree
- High entropy → Humans disagree

---

## Data Splits

| Split | Size |
|------:|-----:|
| Train | 6,000 |
| Validation | 2,000 |
| Test | 2,000 |

---

## Model Architecture

Modified ResNet-18 with:

- 3 × 3 initial convolution
- No max pooling
- 10 output logits

---

## Training Strategy

1. Pretrain on CIFAR-10 hard labels
2. Fine-tune on CIFAR-10H soft labels

---

## Loss Functions

1. KL Divergence
2. Jensen-Shannon Divergence (JSD)
3. Custom Loss (KL + entropy matching)

---

## Optimization Settings

- Optimizer: SGD
- Momentum: 0.9
- Weight Decay: 5e-4
- Scheduler: CosineAnnealingLR
- Early Stopping Patience: 7 epochs
- Fine-Tuning Epochs: 50

---

## Evaluation Metrics

### Distribution Metrics

- KL Divergence
- Jensen-Shannon Divergence
- Cosine Similarity

### Uncertainty Metrics

- Pearson Correlation
- Spearman Correlation

### Retrieval Metrics

- Precision@100
- Precision@200
- Precision@500

---

## Visualizations Generated

- Entropy histograms
- Training curves
- Entropy scatter plots
- Metric comparison charts
- Qualitative examples
- Grad-CAM analysis
- Robustness plots

---

## Ablation Studies

### Ablation A: Backbone Initialization

- Random initialization
- CIFAR-10 pretrained
- ImageNet pretrained

### Ablation C: Training Data Strategy

- Soft-label-only training
- Pretrain + fine-tune

### Ablation D: Prediction Head Architecture

- Linear head
- MLP head
- Temperature-scaled head

---

## Robustness Evaluation

Tested under:

- Gaussian noise
- Gaussian blur
- Motion blur
- Brightness changes
- Contrast changes

Severity levels: 1 to 5.

---

## Saved Models

- pretrained_backbone.pth
- finetuned_kl.pth
- finetuned_jsd.pth
- finetuned_custom.pth
- ablation_a_random.pth
- ablation_a_cifar10.pth
- ablation_a_imagenet.pth

---

## How to Run

1. Open `notebooks/Untitled6.ipynb`
2. Install dependencies
3. Run all cells in order
4. Review saved models, logs, and visualizations in the `data/` and `results/` folders

---

## Requirements

- Python 3.9+
- PyTorch
- Torchvision
- NumPy
- SciPy
- Matplotlib
- Requests
- OpenCV (optional)

---

## Reference

Peterson, Joshua C., et al. *Human Uncertainty Makes Classification More Robust.*

Dataset Repository: https://github.com/Pranavvarma44/image_clasiifer.git

---

## Author

This notebook was developed as a complete research pipeline for predicting human uncertainty using deep neural networks.

---

## License

This project is intended for educational and research purposes.
