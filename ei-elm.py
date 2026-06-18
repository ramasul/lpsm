from utils import *
import numpy as np
import time

class EIELM:
    def __init__(self, n_hidden=100, k=1):
        self.n_hidden = n_hidden
        self.k = k
        self.weights = []
        self.traintime = 0.0
        self.err = 0.0
        self.eta = 1e-4

    def predict(self, x):
        n = x.shape[0]
        x_padded = np.hstack([np.ones((n, 1)), x])
        y = np.tanh(x_padded @ self.weights[0]) @ self.weights[1]
        return y

    def fit(self, x, t):
        start_time = time.process_time()

        n_instances, n_features = x.shape
        x_padded = np.hstack([np.ones((n_instances, 1)), x])

        w1 = np.zeros((n_features + 1, self.n_hidden))
        w2 = np.zeros((self.n_hidden, t.shape[1]))

        e = np.copy(t)
        ev = np.copy(e)
        eopt = np.trace(e.T @ e)

        for i in range(self.n_hidden):
            w1setk = 2 * np.random.rand(n_features + 1, self.k) - 1

            for j in range(self.k):
                w1_j = w1setk[:, j:j+1]
                h = np.tanh(x_padded @ w1_j)

                h_t_h = (h.T @ h).item()
                if h_t_h == 0:
                    continue

                w2_temp = (h.T @ e) / h_t_h
                e_temp = e - h @ w2_temp
                en = np.trace(e_temp.T @ e_temp)

                if en < eopt:
                    w1[:, i:i+1] = w1_j
                    w2[i:i+1, :] = w2_temp
                    ev = np.copy(e_temp)
                    eopt = en

            e = np.copy(ev)

            if np.mean(e ** 2) < self.eta:
                w1 = w1[:, :i+1]
                w2 = w2[:i+1, :]
                break

        self.traintime = time.process_time() - start_time
        self.err = np.mean(e ** 2)
        self.weights = [w1, w2]

        del x_padded, e, ev, w1setk

        return self
