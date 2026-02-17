import torch
import torch.nn as nn
import pickle
import numpy as np
import pandas as pd
import warnings
import random
import copy
from sklearn import preprocessing
from sklearn.model_selection import train_test_split


class NeuralNetwork(nn.Module):
    """ 
    Defines a PyTorch neural network architecture. 
    Has 3 linear layers (1 input, 1 hidden, 1 output), with ReLU activations.

    Attributes:
        linear_relu_stack: defines the sequence of the 3-layer architecture 
        through which input data can be passed.
    """
    def __init__(self, input_size, output_size):
        """
        Neural Network constructor
        
        :param input_size: The number of features in the input data.
        :param output_size: The size of the output data vector.
        """
        super().__init__()

        self.linear_relu_stack = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, output_size),
        )

        self.loss_function = nn.MSELoss()

        self._initialize_weights()

    def _initialize_weights(self):
        """Apply He/Kaiming normal initialization for ReLU networks."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        """
        Defines a forward pass through the neural network
        
        :param x: The input data to be passed into the network.
        """
        forward_result = self.linear_relu_stack(x)
        return forward_result   


class Regressor():

    def __init__(self, x, nb_epoch = 1000, learning_rate = 0.001, minibatch_size = 64, seed = 42, weight_decay = 1e-4, l1_lambda = 0.0, early_stopping_patience = 50, n_seeds = 3):
        """ 
        Initialise the regression model.

	You can add any input parameters you need.
        Just remember to set them with default values, so the LabTS tests still work.
          
        Arguments:
            - x {pd.DataFrame} -- Raw input data of shape 
                (batch_size, input_size), used to compute the size 
                of the network.
            - nb_epoch {int} -- number of epochs to train the network.

        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
        print("Initialising...")

        if not isinstance(x, pd.DataFrame):
            raise TypeError(
                f"x must be a pandas DataFrame. You entered a {type(x).__name__}."
            )
            # Note a pd.df is always 2 dimensions

        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError(
                f"""x cannot have empty axes, it must have a shape (batch size, input size).
                You entered {x.shape}."""
            )

        if not isinstance(nb_epoch, int) or nb_epoch < 1:
            raise ValueError(f"nb_epoch must be a positive integer. Got {nb_epoch}.")
        if not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
            raise ValueError(f"learning_rate must be a positive number. Got {learning_rate}.")
        if not isinstance(minibatch_size, int) or minibatch_size < 1:
            raise ValueError(f"minibatch_size must be a positive integer. Got {minibatch_size}.")
        if not isinstance(weight_decay, (int, float)) or weight_decay < 0:
            raise ValueError(f"weight_decay must be a non-negative number. Got {weight_decay}.")
        if not isinstance(l1_lambda, (int, float)) or l1_lambda < 0:
            raise ValueError(f"l1_lambda must be a non-negative number. Got {l1_lambda}.")
        if not isinstance(early_stopping_patience, int) or early_stopping_patience < 1:
            raise ValueError(f"early_stopping_patience must be a positive integer. Got {early_stopping_patience}.")
        if not isinstance(n_seeds, int) or n_seeds < 1:
            raise ValueError(f"n_seeds must be a positive integer. Got {n_seeds}.")

        X, _ = self._preprocessor(x, training = True)
        self.input_size = X.shape[1]
        self.output_size = 1
        self.nb_epoch = nb_epoch

        self.learning_rate = learning_rate
        self.minibatch_size = minibatch_size
        if x.shape[0] < minibatch_size:
            warnings.warn(
                f"Dataset size ({x.shape[0]}) is smaller than requested mini-batch size "
                f"({minibatch_size}). Using dataset size as mini-batch size instead. "
                f"Consider using a larger dataset or smaller mini-batch size for better training.",
                UserWarning
            )

        self.device = torch.device('cpu')
        
        self.weight_decay = weight_decay
        self.l1_lambda = l1_lambda
        self.early_stopping_patience = early_stopping_patience
        self.train_loss_history = []
        self.val_loss_history = []

        # Multi-seed ensemble: generate deterministic sub-seeds and create one model per seed
        self.n_seeds = n_seeds
        self.random_seed = seed
        rng = np.random.RandomState(seed)
        self.seeds = [rng.randint(0, 2**31) for _ in range(n_seeds)]

        self.models = []
        for s in self.seeds:
            torch.manual_seed(s)
            model = NeuralNetwork(self.input_size, self.output_size)
            self.models.append(model)
        self.model = self.models[0]  # backward-compat alias

        self._is_fitted = False
        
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

        # Build a copy of the dataframes
        given_y = isinstance(y, pd.DataFrame)
        X = x.copy()
        if given_y:
            Y = y.copy()

        # Set parameters for preprocessor
        if training :
            self.preproc_text = {}
            pre_X = X.select_dtypes(include=['float'])
            self.preproc_fill = pd.DataFrame( [pre_X.median().to_list(), \
                                       pre_X.min().to_list(), \
                                       pre_X.max().to_list()],\
                                      columns = pre_X.columns.to_list())
            if given_y:
                self.preproc_fill_out = [Y.iloc[:, 0].median(), \
                                 Y.iloc[:, 0].min(), \
                                 Y.iloc[:, 0].max()]

        # Replace missing values in X
        X.fillna(self.preproc_fill.iloc[0], inplace=True) 

        # Replace textual values in X
        for column in X.select_dtypes(include=['object']).columns:
            lb = preprocessing.LabelBinarizer()
            if training :
                lb.fit(X[column])
                self.preproc_text[column] = lb.classes_
            else:
                lb.classes_ = self.preproc_text[column]
            values = lb.transform(X[column])
            X = X.loc[:, X.columns != column] # Remove current column
            for new_col in range (len(lb.classes_)): # Add new ones
                X.insert(len(X.columns), column + "_" + str(new_col), values[:, new_col])

        # Normalise
        for column in X.select_dtypes(include=['float']).columns:
            X[column] = X[column].subtract(self.preproc_fill[column].iloc[1]) \
                .div(self.preproc_fill[column].iloc[2] - self.preproc_fill[column].iloc[1])
        if given_y:
            if (Y.iloc[:, 0] > 1).any():
                Y.iloc[:,0] = Y.iloc[:,0].subtract(self.preproc_fill_out[1]) \
                    .div(self.preproc_fill_out[2] - self.preproc_fill_out[1])

        return torch.tensor(X.values.astype('float'), dtype = torch.float), \
               torch.tensor(Y.values.astype('float'), dtype = torch.float) if given_y \
                                                                           else None


    def _revert_preprocessor(self, y):
        """ 
        Reverse the normalisation of the targets.
          
        Arguments:
            y {torch.tensor} -- Raw target array of shape (batch_size, 1).

        Returns:
            {np.ndarray} -- Unnormalised target values (batch_size, 1).
        """
        y = y * (self.preproc_fill_out[2] - self.preproc_fill_out[1]) + self.preproc_fill_out[1]
        return y.detach().numpy()


    def fit(self, x, y, x_val=None, y_val=None):
        """
        Regressor training function

        Trains an ensemble of models (one per seed) and stores all of them.
        At prediction time, outputs are averaged across models.

        Arguments:
            - x {pd.DataFrame} -- Raw input array of shape
                (batch_size, input_size).
            - y {pd.DataFrame} -- Raw output array of shape (batch_size, 1).
            - x_val {pd.DataFrame} -- Optional validation input (batch_size, input_size).
            - y_val {pd.DataFrame} -- Optional validation target (batch_size, 1).

        Returns:
            self {Regressor} -- Trained model.

        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
        print("Beginning fitting...")

        if not isinstance(x, pd.DataFrame):
            raise TypeError(
                f"x must be a pandas DataFrame. You entered a {type(x).__name__}."
            )

        if not isinstance(y, pd.DataFrame):
            raise TypeError(
                f"y must be a pandas DataFrame. You entered a {type(y).__name__}."
            )

        if y.shape[0] != x.shape[0]:
            raise ValueError(
                f"""Both x and y must have the same batch size.
                y's batch size is {y.shape[0]}, x's is {x.shape[0]}."""
            )

        if y.shape[1] != 1:
            raise ValueError(f"y must have exactly 1 column. Got {y.shape[1]}.")

        if (x_val is None) != (y_val is None):
            raise ValueError(
                "x_val and y_val must both be provided or both be None. "
                f"Got x_val={'provided' if x_val is not None else 'None'}, "
                f"y_val={'provided' if y_val is not None else 'None'}."
            )

        X, Y = self._preprocessor(x, y = y, training = True)

        if X.shape[1] != self.input_size:
            raise ValueError(
                f"Pre-processed X must be of shape (batch size, {self.input_size}). You entered {x.shape}."
            )

        # Preprocess validation data if provided
        has_val = x_val is not None and y_val is not None
        if has_val:
            X_val, Y_val = self._preprocessor(x_val, y=y_val, training=False)
        else:
            X_val, Y_val = None, None

        # Train each model in the ensemble with its own seed
        self.train_loss_history = []
        self.val_loss_history = []

        for i, (model, seed) in enumerate(zip(self.models, self.seeds)):
            print(f"\n=== Training model {i+1}/{self.n_seeds} (seed={seed}) ===")
            train_hist, val_hist = self._fit_single(model, X, Y, X_val, Y_val, has_val, seed)
            self.train_loss_history.append(train_hist)
            self.val_loss_history.append(val_hist)

        self._is_fitted = True

        return self
    
    def _fit_single(self, model, X, Y, X_val, Y_val, has_val, seed):
        """
        Train a single model with a given seed.

        Returns:
            (train_loss_history, val_loss_history) for this model.
        """
        # Set seeds for this run
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        training_dataset = torch.utils.data.TensorDataset(X, Y)
        # Drop last mini-batch only if it would contain exactly 1 sample (BatchNorm1d crashes with batch size 1)
        n = len(training_dataset)
        last_batch_size = n % self.minibatch_size
        drop_last = (last_batch_size == 1 and n > self.minibatch_size)
        dataloader = torch.utils.data.DataLoader(
            training_dataset,
            batch_size=self.minibatch_size,
            shuffle=True,
            drop_last=drop_last
        )

        # Adam with L2 regularization (weight_decay)
        optimiser = torch.optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode='min', patience=20, factor=0.5)

        # Early stopping state
        best_val_loss = float('inf')
        best_model_state = None
        epochs_without_improvement = 0

        train_loss_history = []
        val_loss_history = []

        actual_epochs = 0
        for epoch in range(self.nb_epoch):
            actual_epochs = epoch + 1

            # --- Training phase ---
            model.train()
            epoch_loss = 0.0
            for batch_X, batch_Y in dataloader:
                optimiser.zero_grad()
                forward_pass_results = model(batch_X)
                loss = model.loss_function(forward_pass_results, batch_Y)

                # L1 regularization
                if self.l1_lambda > 0:
                    l1_penalty = sum(p.abs().sum() for p in model.parameters())
                    loss = loss + self.l1_lambda * l1_penalty

                loss.backward()
                optimiser.step()
                epoch_loss += loss.item() * batch_X.size(0)

            epoch_loss /= len(training_dataset)
            train_loss_history.append(epoch_loss)

            # --- Validation phase ---
            if has_val:
                model.eval()
                with torch.no_grad():
                    val_predictions = model(X_val)
                    val_loss = model.loss_function(val_predictions, Y_val).item()
                val_loss_history.append(val_loss)

                scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = copy.deepcopy(model.state_dict())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                if (epoch + 1) % 10 == 0:
                    current_lr = optimiser.param_groups[0]['lr']
                    print(f"  Epoch {epoch+1}/{self.nb_epoch} | "
                          f"Train Loss: {epoch_loss:.6f} | "
                          f"Val Loss: {val_loss:.6f} | "
                          f"LR: {current_lr:.2e}")

                if epochs_without_improvement >= self.early_stopping_patience:
                    print(f"  Early stopping at epoch {epoch+1} "
                          f"(no val improvement for {self.early_stopping_patience} epochs)")
                    break
            else:
                scheduler.step(epoch_loss)
                if (epoch + 1) % 10 == 0:
                    current_lr = optimiser.param_groups[0]['lr']
                    print(f"  Epoch {epoch+1}/{self.nb_epoch} | "
                          f"Train Loss: {epoch_loss:.6f} | "
                          f"LR: {current_lr:.2e}")

        # Restore best model if early stopping was used
        if has_val and best_model_state is not None:
            model.load_state_dict(best_model_state)
            print(f"  Restored best model (val loss: {best_val_loss:.6f})")

        # Check for NaNs
        for name, param in model.named_parameters():
            if torch.isnan(param).any():
                raise RuntimeError(
                    f"Training failed: parameter '{name}' contains NaN values. "
                    f"This indicates numerical instability during training. "
                    f"Try reducing learning_rate (current: {self.learning_rate}), "
                    f"checking input data for extreme values, "
                    f"or reducing nb_epoch (current: {self.nb_epoch}) "
                    f"if overfitting is causing instability."
                )

        print(f"  Training complete: {actual_epochs} epochs | "
              f"Final train loss: {train_loss_history[-1]:.6f}"
              + (f" | Best val loss: {best_val_loss:.6f}" if has_val else ""))

        return train_loss_history, val_loss_history

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

            
    def predict(self, x):
        """
        Output the value corresponding to an input x using the regressor model.

        Arguments:
            x {pd.DataFrame} -- Raw input array of shape 
                (batch_size, input_size).

        Returns:
            {np.ndarray} -- Predicted value for the given input (batch_size, 1).
        
         Hint:
            You can use the provided _preprocessor and _revert_preprocessor 
            functions.
        
        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        if not self._is_fitted:
            raise RuntimeError(
                "This Regressor instance is not fitted yet. "
                "Call 'fit' method with appropriate arguments before using 'predict'."
            )

        if not isinstance(x, pd.DataFrame):
            raise TypeError(
                f"x must be a pandas DataFrame. You entered a {type(x).__name__}."
            )

        X, _ = self._preprocessor(x, training = False) # Do not forget

        if X.shape[1] != self.input_size:
            raise ValueError(
                f"Pre-processed X must be of shape (batch size, {self.input_size}). You entered {X.shape}."
            ) 


        # Average predictions across all ensemble models
        all_predictions = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                preds = model(X).cpu()
            all_predictions.append(preds)
        avg_predictions = torch.stack(all_predictions).mean(dim=0)

        return self._revert_preprocessor(avg_predictions)

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

    def evaluate(self, x, y):
        """
        Function to evaluate the model accuracy on a validation dataset.
        This should call predict(), which itselt should call the preprocessor.
        Returns RMSE for the regression model on the given dataset.

        Arguments:
            - x {pd.DataFrame} -- Raw input array of shape 
                (batch_size, input_size).
            - y {pd.DataFrame} -- True target values. Array of shape (batch_size, 1).

        Returns:
            {float} -- Returns RMSE on this dataset. RMSE(f(x), y)

        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        if not isinstance(x, pd.DataFrame):
            raise TypeError(f"x must be a pandas DataFrame. Got {type(x).__name__}.")
        if not isinstance(y, pd.DataFrame):
            raise TypeError(f"y must be a pandas DataFrame. Got {type(y).__name__}.")

        if y.shape[0] != x.shape[0]:
            raise ValueError(
                f"""Both x and y must have the same batch size.
                y's batch size is {y.shape[0]}, x's is {x.shape[0]}."""
            )

        predictions = self.predict(x)

        y_values = y.values
        rmse = float(np.sqrt(((predictions - y_values)**2).mean()))

        return rmse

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


def main():
    """
    The main function to train, save and evaluate the regression model.
    This function is not called by LabTS, so feel free to change it.
    """
    output_label = "median_house_value"

    # Use pandas to read CSV data as it contains various object types
    # Feel free to use another CSV reader tool
    # But remember that LabTS tests take Pandas DataFrame as inputs
    data = pd.read_csv("housing.csv") 

    print(data.describe())

    # Splitting input and output
    x = data.loc[:, data.columns != output_label]
    y = data.loc[:, [output_label]]

    # 80/20 train/validation split
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    print("split training & validation")

    regressor = Regressor(x_train, nb_epoch=1000, learning_rate=0.001,
                          weight_decay=1e-4, early_stopping_patience=50)
    regressor.fit(x_train, y_train, x_val=x_val, y_val=y_val)
    save_regressor(regressor)

    # Error
    error = regressor.evaluate(x_val, y_val)
    print(f"\nRegressor error (validation): {error}\n")

if __name__ == "__main__":
    main()

