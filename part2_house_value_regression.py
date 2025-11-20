import copy
import torch
import pandas as pd
from sklearn.impute import SimpleImputer
import torch.nn as nn
import pickle
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from itertools import product
import warnings



class Regressor(nn.Module):

    def __init__(self, x, nb_epoch=100, output_size=1, batch_size=32,
                 learning_rate=0.001, hidden_layers=3, neurons=[128, 64, 32]):
        """
        Initialise the model.

        Arguments:
            - x {pd.DataFrame} -- Raw input data of shape
                (batch_size, input_size), used to compute the size
                of the network.
            - nb_epoch {int} -- number of epochs to train the network.
        """
        super(Regressor, self).__init__()

        # Preprocessing the input data and storing model hyperparameters
        X, _ = self._preprocessor(x=x, training=True)
        self.input_size = X.shape[1]
        self.output_size = output_size
        self.nb_epoch = nb_epoch
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.hidden_layers = hidden_layers
        self.neurons = neurons

        # Build network architecture
        assert len(self.neurons) == self.hidden_layers
        layers = []
        in_features = self.input_size

        for n_neurons in self.neurons:
            layers.append(nn.Linear(in_features, n_neurons))
            layers.append(nn.ReLU())
            in_features = n_neurons

        # Output layer
        layers.append(nn.Linear(in_features, self.output_size))
        self.model = nn.Sequential(*layers)

        # Loss and optimizer
        self.loss_fnc = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

        # For tracking best model
        self.best_mse = np.inf
        self.best_weights = None

    def _preprocessor(self, x, y=None, training=False):
        """
        Preprocess input of the network.
        """
        if training:
            self.fillValues = SimpleImputer(strategy="mean")
            self.scaler = StandardScaler()
            self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            self.target_scaler = StandardScaler()

        x = x.copy()
        numeric_cols = x.select_dtypes(include=["number"]).columns
        categorical_cols = x.select_dtypes(include=["object"]).columns

        # Process numerical data
        if len(numeric_cols) > 0:
            if training:
                x[numeric_cols] = self.fillValues.fit_transform(x[numeric_cols])
                x[numeric_cols] = self.scaler.fit_transform(x[numeric_cols])
            else:
                x[numeric_cols] = self.fillValues.transform(x[numeric_cols])
                x[numeric_cols] = self.scaler.transform(x[numeric_cols])

        # Process categorical data
        if len(categorical_cols) > 0:
            if training:
                encoded = self.encoder.fit_transform(x[categorical_cols])
            else:
                encoded = self.encoder.transform(x[categorical_cols])

            encoded_df = pd.DataFrame(
                encoded,
                columns=self.encoder.get_feature_names_out(categorical_cols),
                index=x.index,
            )
            x = pd.concat([x.drop(columns=categorical_cols), encoded_df], axis=1)

        # Process target
        if y is not None:
            if training:
                y = self.target_scaler.fit_transform(y.values.reshape(-1, 1))
            else:
                y = self.target_scaler.transform(y.values.reshape(-1, 1))

        # Convert to tensors
        x = torch.tensor(x.to_numpy(), dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32).view(-1, 1) if y is not None else None

        return x, y

    @staticmethod
    def shuffle(input_dataset, target_dataset):
        """Shuffle dataset."""
        indices = torch.randperm(input_dataset.shape[0])
        return input_dataset[indices], target_dataset[indices]

    def forward(self, x):
        """Forward pass through the network."""
        return self.model(x)

    def fit(self, x, y):
        """
        Regressor training function with early stopping.
        """
        # Split into train and validation
        x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2, random_state=42)

        x_train, y_train = self._preprocessor(x_train, y_train, training=True)
        x_val, y_val = self._preprocessor(x_val, y_val, training=False)

        # Early stopping parameters
        patience = 15
        no_improvement_counter = 0

        for epoch in range(self.nb_epoch):
            self.model.train()
            x_train, y_train = self.shuffle(x_train, y_train)

            # Mini-batch training
            for start in range(0, len(x_train), self.batch_size):
                end = start + self.batch_size
                batch_x = x_train[start:end]
                batch_y = y_train[start:end]

                # Forward pass
                y_hat = self.forward(batch_x)
                loss = self.loss_fnc(y_hat, batch_y)

                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            # Validation
            self.model.eval()
            with torch.no_grad():
                val_pred = self.forward(x_val)
                val_mse = self.loss_fnc(val_pred, y_val).item()

            # Early stopping check
            if val_mse < self.best_mse:
                self.best_mse = val_mse
                self.best_weights = copy.deepcopy(self.model.state_dict())
                no_improvement_counter = 0
            else:
                no_improvement_counter += 1

            if no_improvement_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        # Load best weights
        if self.best_weights is not None:
            self.model.load_state_dict(self.best_weights)

        return self

    def predict(self, x):
        """
        Predict the output corresponding to input x.
        """
        X, _ = self._preprocessor(x, training=False)

        with torch.no_grad():
            predictions = self.forward(X).numpy()

        # Inverse transform to original scale
        if hasattr(self, "target_scaler"):
            predictions = self.target_scaler.inverse_transform(predictions)

        return predictions

    def score(self, x, y):
        """
        Evaluate model performance using R² score.
        """
        X, Y = self._preprocessor(x, y=y, training=False)

        with torch.no_grad():
            predictions = self.forward(X).numpy()

        # Inverse transform both predictions and true values
        if hasattr(self, "target_scaler"):
            predictions = self.target_scaler.inverse_transform(predictions)
            true_values = self.target_scaler.inverse_transform(Y.numpy())
        else:
            true_values = Y.numpy()

        # Calculate metrics
        r2 = r2_score(true_values, predictions)
        mse = mean_squared_error(true_values, predictions)
        rmse = np.sqrt(mse)

        print(f"R² Score: {r2:.4f}, MSE: {mse:.2f}, RMSE: {rmse:.2f}")

        return r2  # Return R² as primary score


def save_regressor(trained_model):
    """Save the trained regressor model."""
    with open('part2_model.pickle', 'wb') as target:
        pickle.dump(trained_model, target)
    print("\nSaved model in part2_model.pickle\n")


def load_regressor():
    """Load the trained regressor model."""
    with open('part2_model.pickle', 'rb') as target:
        trained_model = pickle.load(target)
    print("\nLoaded model in part2_model.pickle\n")
    return trained_model


def perform_hyperparameter_search(x, y):
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    param_grid = {
        'learning_rate': [0.0001, 0.0005, 0.001],
        'batch_size': [32, 64, 128],
        'nb_epoch': [200],  # Increased from 100
        'architectures': [  # Better than hidden_layers + neurons_config
            [64, 32],
            [128, 64],
            [256, 128],
            [128, 64, 32],  # One 3-layer option
            [256, 128, 64],
        ]
    }

    best_score = -np.inf
    best_params = None
    
    total_configs = (len(param_grid['learning_rate']) * 
                    len(param_grid['batch_size']) * 
                    len(param_grid['architectures']))
    current = 0

    for lr in param_grid['learning_rate']:
        for bs in param_grid['batch_size']:
            for epoch in param_grid['nb_epoch']:
                for architecture in param_grid['architectures']:
                    current += 1
                    neurons_used = architecture
                    hl = len(architecture)

                    print(f"\n[{current}/{total_configs}] Testing: lr={lr}, bs={bs}, arch={neurons_used}")

                    regressor = Regressor(
                        x_train,
                        nb_epoch=epoch,
                        batch_size=bs,
                        learning_rate=lr,
                        hidden_layers=hl,
                        neurons=neurons_used,
                    )

                    regressor.fit(x_train, y_train)
                    score = regressor.score(x_val, y_val)

                    print(f"  Validation R² score: {score:.4f}")

                    if score > best_score:
                        best_score = score
                        best_params = {
                            'lr': lr,
                            'bs': bs,
                            'architecture': neurons_used,
                        }
                        print(f"  ✓ New best score!")

    print(f"\n{'='*60}")
    print(f"Best params: {best_params}")
    print(f"Best validation R² score: {best_score:.4f}")
    print(f"{'='*60}")

    # Retrain on full dataset
    best_model = Regressor(
        x,
        nb_epoch=param_grid['nb_epoch'][0],
        batch_size=best_params['bs'],
        learning_rate=best_params['lr'],
        hidden_layers=len(best_params['architecture']),
        neurons=best_params['architecture'],
    )
    best_model.fit(x, y)
    save_regressor(best_model)

    return best_params

# def example_main():
#     output_label = "median_house_value"
#     data = pd.read_csv("housing.csv")

#     x_train = data.loc[:, data.columns != output_label]
#     y_train = data.loc[:, [output_label]]

#     # Training with good default hyperparameters
#     regressor = Regressor(
#         x_train,
#         nb_epoch=100,
#         learning_rate=0.001,
#         batch_size=32,
#         hidden_layers=3,
#         neurons=[128, 64, 32]
#     )
#     regressor.fit(x_train, y_train)
#     save_regressor(regressor)

#     # Evaluate
#     score = regressor.score(x_train, y_train)
#     print(f"\nRegressor R² score: {score:.4f}\n")

def example_main():
    output_label = "median_house_value"
    data = pd.read_csv("housing.csv")

    x_train = data.loc[:, data.columns != output_label]
    y_train = data.loc[:, [output_label]]

    # OPTION 1: Use hyperparameter search
    print("Starting hyperparameter search...")
    best_params = perform_hyperparameter_search(x_train, y_train)
    
    print(f"\nUsing best hyperparameters: {best_params}")
    # Note: perform_hyperparameter_search already trains and saves the final model!
    
    # Load the best model that was just saved
    regressor = load_regressor()
    
    # Evaluate on training data
    score = regressor.score(x_train, y_train)
    print(f"\nFinal Regressor R² score: {score:.4f}\n")

warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

if __name__ == "__main__":
    example_main()