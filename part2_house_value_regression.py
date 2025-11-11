import torch
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelBinarizer

class Regressor:

    def __init__(self, x, nb_epoch = 1000):
        # You can add any input parameters you need
        # Remember to set them with a default value for LabTS tests
        """ 
        Initialise the model.
          
        Arguments:
            - x {pd.DataFrame} -- Raw input data of shape 
                (batch_size, input_size), used to compute the size 
                of the network.
            - nb_epoch {int} -- number of epochs to train the network.

        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        # Replace this code with your own
        X, _ = self._preprocessor(x, training = True)
        self.input_size = X.shape[1]
        self.output_size = 1
        self.nb_epoch = nb_epoch 
        return

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

    def _preprocessor(self, x, y = None, training = False):
        """ 
        Preprocess input of the network.
          
        Arguments:
            - x {pd.DataFrame} -- Raw input array of shape 
                (batch_size, input_size).
            - y {pd.DataFrame} -- Raw target array of shape (batch_size, 1).
            - training {boolean} -- Boolean indicating if we are training or 
                testing the model.

        Returns:
            - {torch.tensor} or {numpy.ndarray} -- Preprocessed input array of
              size (batch_size, input_size). The input_size does not have to be the same as the input_size for x above.
            - {torch.tensor} or {numpy.ndarray} -- Preprocessed target array of
              size (batch_size, 1).
            
        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        # Ensure x is a DataFrame
        if isinstance(x, np.ndarray):
            x = pd.DataFrame(x)
        if isinstance(y, np.ndarray):
            y = pd.DataFrame(y)

        ###################################################################
        # 1. Fill missing values (fit on training, reuse on testing)
        ###################################################################
        if training:
            # compute fill values for each column
            self.fill_values = x.median(numeric_only=True).to_dict()

            # for non-numerical columns: fill with most frequent
            for col in x.select_dtypes(include=["object"]).columns:
                self.fill_values[col] = x[col].mode()[0]

        # apply fill values
        x = x.fillna(self.fill_values)

        ###################################################################
        # 2. Handle categorical values with LabelBinarizer
        ###################################################################
        categorical_cols = x.select_dtypes(include=["object"]).columns
        numerical_cols = x.select_dtypes(exclude=["object"]).columns

        onehot_blocks = []
        if training:
            self.lb_encoders = {}  # store encoders
            for col in categorical_cols:
                lb = LabelBinarizer()
                encoded = lb.fit_transform(x[col])

                # if only one class, LB returns a 1-D array; reshape
                if encoded.ndim == 1:
                    encoded = encoded.reshape(-1, 1)

                self.lb_encoders[col] = lb
                onehot_blocks.append(encoded)

        else:
            # apply previously fitted encoders
            for col in categorical_cols:
                lb = self.lb_encoders[col]
                encoded = lb.transform(x[col])

                if encoded.ndim == 1:
                    encoded = encoded.reshape(-1, 1)

                onehot_blocks.append(encoded)

        ###################################################################
        # 3. Normalize numerical features
        ###################################################################
        num_data = x[numerical_cols].to_numpy()

        if training:
            self.num_means = num_data.mean(axis=0)
            self.num_stds = num_data.std(axis=0)
            self.num_stds[self.num_stds == 0] = 1  # avoid divide-by-zero

        num_data = (num_data - self.num_means) / self.num_stds

        ###################################################################
        # 4. Concatenate processed numerical + one-hot categorical features
        ###################################################################
        if onehot_blocks:
            x_processed = np.concatenate([num_data] + onehot_blocks, axis=0)
        else:
            x_processed = num_data

        ###################################################################
        # 5. preprocess target y
        ###################################################################
        if y is None:
            return x_processed, None

        # y should simply be numeric; fill missing and normalize
        y = y.copy()

        if training:
            self.y_mean = y.mean().iloc[0]
            self.y_std = y.std(ddof=0).iloc[0] or 1.0

        y = (y - self.y_mean) / self.y_std
        y_processed = y.to_numpy()

        return x_processed, y_processed

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

        
    def fit(self, x, y):
        """
        Regressor training function

        Arguments:
            - x {pd.DataFrame} -- Raw input array of shape 
                (batch_size, input_size).
            - y {pd.DataFrame} -- Raw output array of shape (batch_size, 1).

        Returns:
            self {Regressor} -- Trained model.

        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        X, Y = self._preprocessor(x, y = y, training = True) # Do not forget
        return self

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

            
    def predict(self, x):
        """
        Output the value corresponding to an input x.

        Arguments:
            x {pd.DataFrame} -- Raw input array of shape 
                (batch_size, input_size).

        Returns:
            {np.ndarray} -- Predicted value for the given input (batch_size, 1).

        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        X, _ = self._preprocessor(x, training = False) # Do not forget
        pass

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

    def score(self, x, y):
        """
        Function to evaluate the model accuracy on a validation dataset.

        Arguments:
            - x {pd.DataFrame} -- Raw input array of shape 
                (batch_size, input_size).
            - y {pd.DataFrame} -- Raw output array of shape (batch_size, 1).

        Returns:
            {float} -- Quantification of the efficiency of the model.

        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        X, Y = self._preprocessor(x, y = y, training = False) # Do not forget
        return 0 # Replace this code with your own

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################


def save_regressor(trained_model): 
    """ 
    Utility function to save the trained regressor model in part2_model.pickle.
    """
    # If you alter this, make sure it works in tandem with load_regressor
    with open('part2_model.pickle', 'wb') as target:
        pickle.dump(trained_model, target)
    print("\nSaved model in part2_model.pickle\n")


def load_regressor(): 
    """ 
    Utility function to load the trained regressor model in part2_model.pickle.
    """
    # If you alter this, make sure it works in tandem with save_regressor
    with open('part2_model.pickle', 'rb') as target:
        trained_model = pickle.load(target)
    print("\nLoaded model in part2_model.pickle\n")
    return trained_model



def perform_hyperparameter_search(): 
    # Ensure to add whatever inputs you deem necessary to this function
    """
    Performs a hyper-parameter for fine-tuning the regressor implemented 
    in the Regressor class.

    Arguments:
        Add whatever inputs you need.
        
    Returns:
        The function should return your optimised hyper-parameters. 

    """

    #######################################################################
    #                       ** START OF YOUR CODE **
    #######################################################################

    return  # Return the chosen hyper parameters

    #######################################################################
    #                       ** END OF YOUR CODE **
    #######################################################################



def example_main():

    output_label = "median_house_value"

    # Use pandas to read CSV data as it contains various object types
    # Feel free to use another CSV reader tool
    # But remember that LabTS tests take Pandas DataFrame as inputs
    data = pd.read_csv("housing.csv") 

    # Splitting input and output
    x_train = data.loc[:, data.columns != output_label]
    y_train = data.loc[:, [output_label]]

    # Training
    # This example trains on the whole available dataset. 
    # You probably want to separate some held-out data 
    # to make sure the model isn't overfitting
    regressor = Regressor(x_train, nb_epoch = 10)
    regressor.fit(x_train, y_train)
    save_regressor(regressor)

    # Error
    error = regressor.score(x_train, y_train)
    print(f"\nRegressor error: {error}\n")


if __name__ == "__main__":
    example_main()

