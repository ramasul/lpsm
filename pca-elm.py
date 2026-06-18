from utils import *
import numpy as np
import time

class PCAELM:
    def __init__(self, conf_lev=0.95, c_reg=1e-6):
        self.conf_lev = conf_lev
        self.c_reg = c_reg
        self.weights = []
        self.traintime = 0.0
        self.err = 0.0

    def predict(self, x):
        y = np.tanh(x @ self.weights[0]) @ self.weights[1]
        return y

    def fit(self, x, t):
        start_time = time.process_time()

        cov_mat = x.T @ x
        U, V, _ = np.linalg.svd(cov_mat)

        tot = np.sum(V) * self.conf_lev
        s = len(V)
        sv = 0.0
        n = 1

        for i in range(s):
            sv += V[i]
            if sv >= tot:
                n = i + 1
                break

        w1 = U[:, :n]

        H = np.tanh(x @ w1)

        w2 = np.linalg.pinv(H.T @ H + np.eye(n) * self.c_reg) @ H.T @ t
        self.err = np.mean((t - H @ w2) ** 2)

        self.traintime = time.process_time() - start_time
        self.weights = [w1, w2]

        del cov_mat, U, V, H

        return self
