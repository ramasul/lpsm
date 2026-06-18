from utils import *
import Pyrenn
import numpy as np
import time


class BPNet:
    def __init__(self, n_hidden, random_seed=None):
        self.n_hidden = n_hidden
        self.model = None
        self.traintime = 0.0
        self.weights = []
        self.random_seed = random_seed

    def fit(self, x, y):
        max_epoch = 100
        patience = 5
        n_samples = x.shape[0]

        if self.random_seed is not None:
            np.random.seed(self.random_seed)

        indices = np.arange(n_samples)
        np.random.shuffle(indices)

        split_idx = int(n_samples * 0.85)
        train_idx, val_idx = indices[:split_idx], indices[split_idx:]

        x_train_split, x_val_split = x[train_idx], x[val_idx]
        y_train_split, y_val_split = y[train_idx], y[val_idx]

        x_train = x_train_split.T
        y_train = y_train_split.T
        x_val = x_val_split.T
        y_val = y_val_split.T

        n_features = x_train.shape[0]
        n_targets = y_train.shape[0]

        if self.random_seed is not None:
            np.random.seed(self.random_seed)

        self.model = Pyrenn([n_features, self.n_hidden, n_targets])

        ts = time.process_time()

        self.model.train_LM(
            P=x_train,
            Y=y_train,
            P_val=x_val,
            Y_val=y_val,
            k_max=max_epoch,
            patience=patience
        )

        self.traintime = time.process_time() - ts

        if hasattr(self.model, 'w'):
            self.weights = self.model.w

        return self

    def predict(self, x):
        x_test = x.T
        yy = self.model.NNOut(x_test)
        return yy.T
