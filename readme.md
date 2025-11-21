# Neural Networks Project: California House Prices Regression

## Overview

This project implements neural networks for predicting California house prices:
- **Part 1**: Neural network mini-library from scratch (NumPy)
- **Part 2**: Deep learning regressor using PyTorch

**Results**: R² = 0.8323, RMSE = $47,373.54

## Running the Code

### Part 1: Neural Network Mini-Library

Test the implementation on Iris dataset:
```bash
python src/part1_nn_lib.py
```

This demonstrates forward pass, backward pass, training with minibatch SGD, and accuracy evaluation.

### Part 2: House Price Regressor

Run hyperparameter search and training:
```bash
python src/part2_house_value_regression.py
```

This automatically:
1. Loads the California House Prices dataset (`src/housing.csv`)
2. Performs grid search over 45 hyperparameter configurations
3. Identifies best hyperparameters: LR=0.001, batch size=64, architecture=[256, 128]
4. Trains final model on full dataset
5. Saves model to `part2_model.pickle`
6. Prints performance metrics (R²=0.8323, RMSE=$47,373.54)

## Using the Trained Model

Load and make predictions:

```python
from part2_house_value_regression import load_regressor
import pandas as pd

# Load trained model
model = load_regressor()

# Load new data
data = pd.read_csv("your_data.csv")

# Make predictions
predictions = model.predict(data)
```
