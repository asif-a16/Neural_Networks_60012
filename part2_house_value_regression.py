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
from joblib import Parallel, delayed
import warnings


class Regressor(nn.Module):

    def __init__(self, x, nb_epoch=100, output_size=1, batch_size=32,
                 learning_rate=0.001, hidden_layers=3, neurons=[128, 64, 32],
                 dropout_rate=0.0, weight_decay=0.0):
        super(Regressor, self).__init__()

        X, _ = self._preprocessor(x=x, training=True)
        self.input_size = X.shape[1]
        self.output_size = output_size
        self.nb_epoch = nb_epoch
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.hidden_layers = hidden_layers
        self.neurons = neurons
        self.dropout_rate = dropout_rate
        self.weight_decay = weight_decay

        assert len(self.neurons) == self.hidden_layers
        layers = []
        in_features = self.input_size

        for n_neurons in self.neurons:
            layers.append(nn.Linear(in_features, n_neurons))
            layers.append(nn.ReLU())
            if self.dropout_rate > 0:
                layers.append(nn.Dropout(p=self.dropout_rate))
            in_features = n_neurons

        layers.append(nn.Linear(in_features, self.output_size))
        self.model = nn.Sequential(*layers)

        # Loss and optimizer with weight decay
        self.loss_fnc = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        self.best_mse = np.inf
        self.best_weights = None

    def _preprocessor(self, x, y=None, training=False):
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

        if y is not None:
            if training:
                y = self.target_scaler.fit_transform(y.values.reshape(-1, 1))
            else:
                y = self.target_scaler.transform(y.values.reshape(-1, 1))

        x = torch.tensor(x.to_numpy(), dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32).view(-1, 1) if y is not None else None

        return x, y

    @staticmethod
    def shuffle(input_dataset, target_dataset):
        indices = torch.randperm(input_dataset.shape[0])
        return input_dataset[indices], target_dataset[indices]

    def forward(self, x):
        return self.model(x)

    def fit(self, x, y):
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

            for start in range(0, len(x_train), self.batch_size):
                end = start + self.batch_size
                batch_x = x_train[start:end]
                batch_y = y_train[start:end]

                y_hat = self.forward(batch_x)
                loss = self.loss_fnc(y_hat, batch_y)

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

        if self.best_weights is not None:
            self.model.load_state_dict(self.best_weights)

        return self

    def predict(self, x):
        X, _ = self._preprocessor(x, training=False)

        self.model.eval()
        with torch.no_grad():
            predictions = self.forward(X).numpy()

        # Inverse transform to original scale
        if hasattr(self, "target_scaler"):
            predictions = self.target_scaler.inverse_transform(predictions)

        return predictions

    def score(self, x, y):
        X, Y = self._preprocessor(x, y=y, training=False)

        self.model.eval()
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

        return r2


def save_regressor(trained_model):
    with open('part2_model.pickle', 'wb') as target:
        pickle.dump(trained_model, target)
    print("\nSaved model in part2_model.pickle\n")


def load_regressor():
    with open('part2_model.pickle', 'rb') as target:
        trained_model = pickle.load(target)
    print("\nLoaded model in part2_model.pickle\n")
    return trained_model


def perform_hyperparameter_search(x, y, n_jobs=-1, top_k=5):
    import threading, time, sys, io, contextlib
    from itertools import product

    def start_spinner():
        spinner_state = {"done": False}

        def spinner():
            symbols = ["|", "/", "-", "\\"]
            i = 0
            while not spinner_state["done"]:
                sys.stdout.write(f"\rWorking… {symbols[i % 4]}")
                sys.stdout.flush()
                i += 1
                time.sleep(0.2)
            sys.stdout.write("\rDone!          \n")
            sys.stdout.flush()

        t = threading.Thread(target=spinner)
        t.start()
        return spinner_state, t

    def evaluate_combo(idx, lr, bs, epoch, architecture, dr, wd, total_configs):
        buf = io.StringIO()

        buf.write(f"\n[{idx}/{total_configs}] Testing: "
                  f"lr={lr}, bs={bs}, arch={architecture}, dr={dr}, wd={wd}\n")

        with contextlib.redirect_stdout(io.StringIO()):
            regressor = Regressor(
                x_train,
                nb_epoch=epoch,
                batch_size=bs,
                learning_rate=lr,
                hidden_layers=len(architecture),
                neurons=architecture,
                dropout_rate=dr,
                weight_decay=wd,
            )
            regressor.fit(x_train, y_train)
            score = regressor.score(x_val, y_val)

        buf.write(f"  Validation R² score: {score:.4f}\n")

        return score, {
            'lr': lr,
            'bs': bs,
            'epoch': epoch,
            'architecture': architecture,
            'dr': dr,
            'wd': wd,
        }, buf.getvalue()

    # ================================================================
    # Stage 1
    # ================================================================
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    print("Running stage 1 hyperparameter search...")

    param_grid_1 = {
        'learning_rate': [0.0001, 0.0005, 0.001],
        'batch_size': [32, 64, 128],
        'nb_epoch': [200],
        'architectures': [
            [64, 32],
            [128, 64],
            [256, 128],
            [128, 64, 32],
            [256, 128, 64],
        ],
        'dropout_rate': [0.0, 0.2, 0.4],
        'weight_decay': [0.0, 0.0001],
    }

    combos_1 = list(product(
        param_grid_1['learning_rate'],
        param_grid_1['batch_size'],
        param_grid_1['nb_epoch'],
        param_grid_1['architectures'],
        param_grid_1['dropout_rate'],
        param_grid_1['weight_decay'],
    ))

    total_configs_1 = len(combos_1)
    print(f"Running {total_configs_1} configurations in parallel...")

    spin_flag, spin_thread = start_spinner()

    results_1 = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(evaluate_combo)(i + 1, *combo, total_configs_1)
        for i, combo in enumerate(combos_1)
    )

    spin_flag["done"] = True
    spin_thread.join()

    for _, _, block in results_1:
        print(block, end="")

    # Sort by score and get top K models
    results_1_sorted = sorted(results_1, key=lambda x: x[0], reverse=True)
    top_k_models = results_1_sorted[:top_k]

    print(f"\n{'=' * 60}")
    print(f"Top {top_k} models from stage 1:")
    for rank, (score, params, _) in enumerate(top_k_models, 1):
        print(f"{rank}. R²={score:.4f} | lr={params['lr']}, bs={params['bs']}, "
              f"arch={params['architecture']}, dr={params['dr']}, wd={params['wd']}")
    print(f"{'=' * 60}")

    # ================================================================
    # Stage 2 - Test all top K models with regularization
    # ================================================================
    print(f"\nRunning stage 2 hyperparameter search on top {top_k} models...")

    all_combos_2 = []

    for _, best_params, _ in top_k_models:
        dr_set = []
        if (best_params['dr'] == 0.0):
            dr_set = [0.0, 0.1]
        else:
            dr_set = [best_params['dr'] - 0.1, best_params['dr'], best_params['dr'] + 0.1]

        wd_set = []
        if (best_params['wd'] == 0.0):
            wd_set = [0.0]
        else:
            wd_set = [0.0001, 0.0005, 0.001]

        param_grid_2 = {
            'learning_rate': [best_params['lr'] * 0.5,
                              best_params['lr'],
                              best_params['lr'] * 1.5],
            'batch_size': [best_params['bs']],
            'nb_epoch': [best_params['epoch']],
            'architectures': [best_params['architecture']],
            'dropout_rate': dr_set,
            'weight_decay': wd_set,
        }

        combos_2 = list(product(
            param_grid_2['learning_rate'],
            param_grid_2['batch_size'],
            param_grid_2['nb_epoch'],
            param_grid_2['architectures'],
            param_grid_2['dropout_rate'],
            param_grid_2['weight_decay'],
        ))

        all_combos_2.extend(combos_2)

    total_configs_2 = len(all_combos_2)
    print(f"Running {total_configs_2} configurations in parallel "
          f"({total_configs_2 // top_k} per model)...")

    spin_flag, spin_thread = start_spinner()

    results_2 = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(evaluate_combo)(i + 1, *combo, total_configs_2)
        for i, combo in enumerate(all_combos_2)
    )

    spin_flag["done"] = True
    spin_thread.join()

    for _, _, block in results_2:
        print(block, end="")

    best_score_2, best_params_2, _ = max(results_2, key=lambda x: x[0])

    print(f"\n{'=' * 60}")
    print("Best params after stage 2:", best_params_2)
    print(f"Best validation R² score after stage 2: {best_score_2:.4f}")
    print(f"{'=' * 60}")

    # ================================================================
    # Final model
    # ================================================================
    print("\nTraining final model on full dataset...")
    best_model = Regressor(
        x,
        nb_epoch=best_params_2['epoch'],
        batch_size=best_params_2['bs'],
        learning_rate=best_params_2['lr'],
        hidden_layers=len(best_params_2['architecture']),
        neurons=best_params_2['architecture'],
        dropout_rate=best_params_2['dr'],
        weight_decay=best_params_2['wd'],
    )

    best_model.fit(x, y)
    save_regressor(best_model)

    return best_params_2

def main():
    output_label = "median_house_value"
    data = pd.read_csv("housing.csv")

    x_train = data.loc[:, data.columns != output_label]
    y_train = data.loc[:, [output_label]]

    print("Starting hyperparameter search...")
    best_params = perform_hyperparameter_search(x_train, y_train)
    
    print(f"\nUsing best hyperparameters: {best_params}")
    
    regressor = load_regressor()
    
    score = regressor.score(x_train, y_train)
    print(f"\nFinal Regressor R² score: {score:.4f}\n")

warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

if __name__ == "__main__":
    main()
