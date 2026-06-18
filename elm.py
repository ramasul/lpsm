from utils import *
import numpy as np
import time

class ELM:
    def __init__(self, n_hidden=100, c_reg=1e-6):
        self.n_hidden = n_hidden
        self.c_reg = c_reg
        self.weights = []
        self.traintime = 0.0
        self.err = 0.0

    def predict(self, x):
        n = x.shape[0]
        x_padded = np.hstack([np.ones((n, 1)), x])
        y = np.tanh(x_padded @ self.weights[0]) @ self.weights[1]
        return y

    def fit(self, x, t):
        start_time = time.process_time()

        n_instances, n_features = x.shape
        x_padded = np.hstack([np.ones((n_instances, 1)), x])

        w1 = 2 * np.random.rand(n_features + 1, self.n_hidden) - 1
        h_mat = np.tanh(x_padded @ w1)

        del x_padded

        w2 = np.linalg.pinv(h_mat.T @ h_mat + np.eye(self.n_hidden) * self.c_reg) @ h_mat.T @ t

        self.err = np.mean((t - h_mat @ w2) ** 2)

        del h_mat

        self.traintime = time.process_time() - start_time
        self.weights = [w1, w2]

        return self
