# Neural Networks Project: California House Prices Regression

**Coursework 2: Introduction to Machine Learning**

_Group Members: Asif Chowdhury, Thames Chinpongpaiboon, Rolzie Guo_

---

### 🚀 Quick Start

```bash
pip install torch pandas scikit-learn numpy matplotlib
python src/part2_house_value_regression.py
```

**Results**: R² = 0.8363 | RMSE = $46,800.54

---

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Quick Start Guide](#running-the-code)
- [Using the Model](#using-the-trained-model)
- [Architecture Details](#model-architecture)
- [Troubleshooting](#troubleshooting)

## Overview

This project implements neural networks for predicting median house prices in California using the California Housing dataset (20,640 observations from the 1990 census). The project consists of two parts:

- **Part 1**: Neural network mini-library from scratch using NumPy
- **Part 2**: Deep learning regressor using PyTorch with systematic hyperparameter optimization

### Dataset Information

The California House Prices dataset contains 20,640 census block group observations with the following features:

- **Geographical**: Longitude, latitude
- **Housing characteristics**: Median age, total rooms, total bedrooms, population
- **Demographics**: Households, median income
- **Categorical**: Ocean proximity (5 categories)
- **Target variable**: Median house value (range: $115k-$500k)

### Final Model Performance

Our optimized 3-layer feedforward neural network achieves:

- **R² Score**: 0.8363 (explains ~84% of variance in house prices)
- **RMSE**: $46,800.54 (average prediction error)
- **Architecture**: [128, 64] hidden layers with ReLU activation
- **Training**: Early stopping at epoch 136/200

## Prerequisites

### System Requirements

- Python 3.8 or higher
- CPU or GPU (training completes in ~10-15 minutes on CPU)

### Dependencies

Install required packages:

```bash
pip install torch pandas scikit-learn numpy matplotlib
```

Or use the requirements file:

```bash
pip install -r requirements.txt
```

### Dataset Setup

Ensure the California Housing dataset is placed at:

```
src/housing.csv
```

The dataset should contain the following columns:

- `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`
- `population`, `households`, `median_income`, `ocean_proximity`, `median_house_value`

## Running the Code

### Part 1: Neural Network Mini-Library

Test the NumPy-based neural network implementation on the Iris dataset:

```bash
python src/part1_nn_lib.py
```

**What this demonstrates:**

- Forward propagation through network layers
- Backpropagation and gradient computation
- Mini-batch stochastic gradient descent (SGD)
- Multi-class classification accuracy evaluation

### Part 2: House Price Regressor

Run the complete hyperparameter search and model training pipeline:

```bash
python src/part2_house_value_regression.py
```

**Pipeline stages:**

1. **Data Loading**: Reads `src/housing.csv` (20,640 samples)
2. **Preprocessing**:
   - Imputes missing values (mean strategy)
   - Standardizes numerical features (z-score normalization)
   - One-hot encodes categorical features (ocean proximity)
   - Results in 13 input features
3. **2-Stage Grid Search** (2,880 total configurations):
   - **Stage 1**: Broad search over learning rates, batch sizes, architectures, dropout, weight decay
   - **Stage 2**: Fine-grained search around top 5 configurations
4. **Model Training**:
   - Uses best hyperparameters: LR=0.0005, batch_size=64, architecture=[128, 64]
   - Implements early stopping (patience=15 epochs)
   - 80/20 train-validation split during search
5. **Final Training**: Retrains on full dataset with best configuration
6. **Model Persistence**: Saves trained model to `part2_model.pickle`
7. **Evaluation**: Reports R², MSE, and RMSE on full dataset

### Customizing Hyperparameter Search

You can modify the hyperparameter search space by editing the `HYPERPARAMETERS` dictionary in `src/part2_house_value_regression.py`:

```python
HYPERPARAMETERS = {
    'learning_rate': [0.0001, 0.0005, 0.001],      # Learning rates to test
    'batch_size': [32, 64, 128],                   # Batch sizes to test
    'nb_epoch': [200],                             # Maximum epochs (early stopping applies)
    'architectures': [                              # Hidden layer configurations
        [64, 32],
        [128, 64],
        [256, 128],
        [128, 64, 32],
        [256, 128, 64],
    ],
    'dropout_rate': [0.0, 0.2, 0.4],              # Dropout regularization rates
    'weight_decay': [0.0, 0.0001],                 # L2 regularization strength
}
```

**Tips for hyperparameter tuning:**

- **Smaller ranges** = faster search (e.g., test only 2 learning rates instead of 3)
- **Learning rate**: Start with [0.0001, 0.001], then narrow based on results
- **Batch size**: Larger batches = faster training but may reduce regularization
- **Architecture**: Deeper networks need more data; start shallow for small datasets
- **Dropout**: Higher rates (0.3-0.5) help if model overfits; 0.0 if underfitting
- **Weight decay**: Start with 0.0001; increase to 0.001 if overfitting persists

After modifying, simply rerun:

```bash
python src/part2_house_value_regression.py
```

**Expected output:**

```
Best hyperparameters found:
  Learning Rate: 0.0005
  Batch Size: 64
  Architecture: [128, 64]
  Dropout Rate: 0.1
  Weight Decay: 0.0001

Final Performance:
  R² Score: 0.8363
  MSE: 2,190,290,432
  RMSE: $46,800.54
```

## Using the Trained Model

### Loading and Making Predictions

```python
from part2_house_value_regression import load_regressor
import pandas as pd

# Load the trained model (includes preprocessing pipeline)
model = load_regressor()

# Load new data with the same feature columns
data = pd.read_csv("your_data.csv")

# Make predictions (automatically handles preprocessing)
predictions = model.predict(data)
# Returns: NumPy array of predicted median house values in dollars
```

### Input Data Requirements

Your input data must contain these columns (order doesn't matter):

- `longitude` (float): Longitude coordinate
- `latitude` (float): Latitude coordinate
- `housing_median_age` (float): Median age of houses in block
- `total_rooms` (float): Total number of rooms
- `total_bedrooms` (float): Total number of bedrooms (can contain NaN)
- `population` (float): Block population
- `households` (float): Number of households
- `median_income` (float): Median income (in tens of thousands)
- `ocean_proximity` (string): One of ['<1H OCEAN', 'INLAND', 'ISLAND', 'NEAR BAY', 'NEAR OCEAN']

**Note**: The model handles missing values in `total_bedrooms` automatically using mean imputation fitted on training data.

### Example Output

```python
print(predictions)
# array([235000.45, 412500.23, 185600.89, ...])
```

## Model Architecture

The final neural network consists of:

| Layer    | Output Dimension | Activation | Regularization |
| -------- | ---------------- | ---------- | -------------- |
| Input    | 13               | -          | -              |
| Linear 1 | 128              | ReLU       | Dropout (0.1)  |
| Linear 2 | 64               | ReLU       | Dropout (0.1)  |
| Output   | 1                | Linear     | -              |

**Training Details:**

- **Optimizer**: Adam (adaptive learning rate)
- **Loss Function**: Mean Squared Error (MSE)
- **Regularization**: Dropout (0.1) + Weight decay (0.0001)
- **Early Stopping**: Monitors validation loss (patience=15)

## Project Structure

```
.
├── src/
│   ├── part1_nn_lib.py              # NumPy neural network implementation
│   ├── part2_house_value_regression.py  # PyTorch regressor + training
│   └── housing.csv                   # California Housing dataset
├── part2_model.pickle                # Saved trained model
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## Key Results

Our systematic 2-stage grid search (2,880 configurations) achieved:

- **R² = 0.8363** (explains ~84% of price variance)
- **RMSE = $46,800.54** (average prediction error)
- **Best config**: LR=0.0005, batch=64, architecture=[128, 64], dropout=0.1

**For detailed hyperparameter search results and model analysis**, see our [Technical Report](link-to-report.pdf)

## Troubleshooting

### Common Issues

**"FileNotFoundError: housing.csv not found"**

- Ensure dataset is at `src/housing.csv`
- Check working directory is project root

**"ModuleNotFoundError: No module named 'torch'"**

- Install dependencies: `pip install torch pandas scikit-learn numpy matplotlib`

**"Model performance differs from reported results"**

- Training involves stochastic elements (random initialization, batch shuffling)
- Results may vary by ±2% across runs
- For reproducibility, set random seeds in the code

**"Out of memory error during training"**

- Reduce batch size in hyperparameter search
- Or train with best hyperparameters directly (skip grid search)

## References

Dataset source: Pace, R. K. and Barry, R. (1997). Sparse spatial autoregressions. _Statistics & Probability Letters_, 33(3):291–297.
