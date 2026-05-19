# Brain Tumor Classification from MRI Images

## Overview
This repository contains a machine learning pipeline designed for the binary classification of brain MRI scans into **Tumor** and **Healthy** categories. The project implements a comparative analysis of three distinct modeling approaches:

- Support Vector Machine (SVM)
- Feedforward Neural Network (MLP)
- XGBoost

By leveraging traditional computer vision techniques for feature extraction, the pipeline transforms raw imaging data into structured tabular formats suitable for classical machine learning algorithms.

---

## Dataset

- **Source:** [Brain Tumor Multimodal Image CT and MRI](https://www.kaggle.com/datasets/murtozalikhon/brain-tumor-multimodal-image-ct-and-mri)
- **Classes:** Healthy (2,000 images), Tumor (3,000 images)
- **Total Samples:** 5,000 MRI scans
- **Preprocessing:** Images are loaded via OpenCV and processed through a unified feature extraction pipeline to ensure consistency across all models.

---

## Methodology

### Feature Engineering

Raw pixel values are transformed into a compact, discriminative feature space using two complementary techniques:

1. **Color Histograms**
   - 3D histograms computed in HSV color space (8 bins per channel)
   - Capture global color distribution
   - Produce **512 features**

2. **GLCM Texture Analysis**
   - Gray-Level Co-occurrence Matrices extract spatial texture patterns
   - Computes:
     - Contrast
     - Homogeneity
     - Energy
     - Correlation
   - Produce **4 texture features**

### Combined Feature Vector
- Total dimensionality per image: **516 features**

---

## Dimensionality Reduction & Scaling

- Features are standardized using `StandardScaler` to ensure:
  - Zero mean
  - Unit variance

- Principal Component Analysis (PCA) is applied to retain **95% cumulative explained variance**, reducing the feature space:

```text
516 dimensions → 23 principal components
```

This mitigates the curse of dimensionality while preserving critical discriminative information.

---

## Modeling & Hyperparameter Optimization

Three distinct architectures are trained and evaluated on the PCA-transformed dataset.

### 1. Support Vector Machine (SVM)

- Kernel: Radial Basis Function (RBF)
- Hyperparameter tuning via `GridSearchCV`

Best parameters:

```python
C = 100
gamma = 0.1
```

---

### 2. Feedforward Neural Network (MLP)

Architecture:

```text
23 → 1024 → 256 → 128 → 1
```

Configuration:
- ReLU activations
- Binary crossentropy loss
- Adam optimizer
- Early stopping for overfitting prevention

---

### 3. XGBoost Classifier

Optimized parameters:

```python
n_estimators = 100
learning_rate = 0.1
max_depth = 5
```

---

## Performance Metrics

Models are evaluated on a held-out test set comprising 20% of the dataset with stratified sampling.

Results indicate that ensemble tree-based methods significantly outperform kernel methods and shallow neural networks on handcrafted image features.

| Model | Accuracy | Precision (Tumor) | Recall (Tumor) | F1-Score (Tumor) |
|------|------|------|------|------|
| SVM (RBF) | 87.0% | 0.86 | 0.94 | 0.90 |
| Neural Network (MLP) | 88.0% | 0.90 | 0.90 | 0.90 |
| **XGBoost** | **93.0%** | **0.93** | **0.95** | **0.94** |

---

## Project Structure

```text
├── brain_tumor_classification.ipynb
├── requirements.txt
├── README.md
└── assets/
```

### Structure Description

- `brain_tumor_classification.ipynb` → Main notebook containing the complete ML pipeline
- `requirements.txt` → Required Python dependencies
- `README.md` → Project documentation
- `assets/` → Optional directory for plots and architecture diagrams

---

## Installation & Usage

### Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab

---

### Setup

Clone the repository and install the dependencies:

```bash
git clone <repository-url>
cd brain-tumor-classification
pip install -r requirements.txt
```

---

### Running the Pipeline

Execute the notebook:

```bash
jupyter notebook brain_tumor_classification.ipynb
```

---

### Inference on New Images

The notebook includes a helper function:

```python
from pipeline import predict_single_image_with_features

prediction = predict_single_image_with_features(
    image_path,
    model,
    scaler,
    pca
)
```

This function performs:
1. Feature extraction
2. Scaling
3. PCA transformation
4. Final classification

---

## Dependencies

### Core Libraries
- `numpy`
- `pandas`
- `scikit-learn`

### Computer Vision
- `opencv-python`
- `scikit-image`

### Deep Learning
- `tensorflow`
- `keras`

### Gradient Boosting
- `xgboost`

### Visualization & Utilities
- `matplotlib`
- `kagglehub`

---

## Future Work & Improvements

### End-to-End Deep Learning
Replace handcrafted feature engineering with:
- Convolutional Neural Networks (CNNs)
- Vision Transformers (ViTs)

to automatically learn spatial hierarchies from raw MRI images.

### Data Augmentation
Introduce:
- Rotation
- Flipping
- Brightness adjustment
- Scaling
- Random cropping

to improve generalization and robustness.

### Cross-Validation
Implement k-fold cross-validation for statistically robust performance estimation.

### Class Imbalance Handling
Explore:
- SMOTE oversampling
- Class weighting
- Focal loss

to better address dataset imbalance.

### Explainability
Integrate:
- SHAP
- LIME
- Grad-CAM

for interpretable medical AI predictions and improved clinical trust.

---

## License

This project is released under the **MIT License**.

See the `LICENSE` file for more information.

---

## References

1. Kaggle Dataset: *Brain Tumor Multimodal Image CT and MRI*
2. Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973).
   *Textural Features for Image Classification*.
   IEEE Transactions on Systems, Man, and Cybernetics.

3. Chen, T., & Guestrin, C. (2016).
   *XGBoost: A Scalable Tree Boosting System*.
   KDD Conference Proceedings.
