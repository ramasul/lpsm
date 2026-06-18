from utils import *
import time
import numpy as np

class AIL:
    def __init__(self, max_nodes=50, lambda_ls=1e-6, eta=1e-4):
        self.max_nodes = max_nodes
        self.lambda_ls = lambda_ls
        self.eta = eta
        self.weights = []
        self.traintime = 0
        self.err = 0
        self.use_norm = False

    def predict(self, x):
        n = x.shape[0]

        if not self.weights or self.weights[0].shape[1] == 0:
            return np.ones((n, 1)) * (self.weights[1][0, 0] if self.weights else 0.0)

        ipt = np.hstack([np.ones((n, 1)), x])
        h = np.tanh(ipt @ self.weights[0])
        y = np.hstack([np.ones((n, 1)), h]) @ self.weights[1]
        return y

    def fit(self, x, t):
        starting_time = time.process_time()

        n_instances = x.shape[0]
        n_features = x.shape[1]

        ipt = np.hstack([np.ones((n_instances, 1)), x])

        reg_matrix = np.eye(n_features + 1) * self.lambda_ls
        pinv_ipt = np.linalg.pinv(ipt.T @ ipt + reg_matrix) @ ipt.T

        N = self.max_nodes
        w1 = np.zeros((n_features + 1, N))

        H = np.zeros((n_instances, N + 1))
        H[:, 0] = 1.0

        inv_s = np.zeros((N + 1, N + 1))
        inv_s[0, 0] = 1.0 / n_instances

        u = np.zeros((N + 1, t.shape[1]))
        u[0:1, :] = H[:, 0:1].T @ t

        w2 = inv_s[0:1, 0:1] @ u[0:1, :]
        er = t - H[:, 0:1] @ w2
        rmse = np.sqrt(np.mean(er**2))

        w2_prev = w2.copy()

        er1 = np.sum(er**2, axis=0)
        idx_max = np.argmax(er1)
        er_target = er[:, idx_max:idx_max+1]

        ulbound = 0.99

        for i in range(N):
            rmse_prev = rmse

            m = np.max(np.abs(er_target))
            if m < 1e-12: m = 1e-12
            er_scaled = np.arctanh((ulbound / m) * er_target)

            w1[:, i:i+1] = pinv_ipt @ er_scaled
            H[:, i+1:i+2] = np.tanh(ipt @ w1[:, i:i+1])

            v = H[:, :i+1].T @ H[:, i+1:i+2]
            d = H[:, i+1:i+2].T @ H[:, i+1:i+2]
            theta = inv_s[:i+1, :i+1] @ v
            alpha = d - v.T @ theta

            if np.abs(alpha.item() / (d.item() + 1e-12)) <= self.eta:
                w1 = w1[:, :i]
                w2 = w2_prev 
                break

            inv_s[i+1, i+1] = 1.0 / alpha.item()
            inv_s[:i+1, i+1:i+2] = -theta * inv_s[i+1, i+1]
            inv_s[i+1:i+2, :i+1] = inv_s[:i+1, i+1:i+2].T
            inv_s[:i+1, :i+1] = inv_s[:i+1, :i+1] + inv_s[i+1, i+1] * (theta @ theta.T)

            u[i+1:i+2, :] = H[:, i+1:i+2].T @ t
            w2 = inv_s[:i+2, :i+2] @ u[:i+2, :]

            er = t - H[:, :i+2] @ w2
            rmse = np.sqrt(np.mean(er**2))

            erelative = (rmse_prev - rmse) / (rmse_prev + 1e-12)

            if erelative <= self.eta:
                w1 = w1[:, :i]
                w2 = w2_prev
                rmse = rmse_prev
                break

            w2_prev = w2.copy()
            er1 = np.sum(er**2, axis=0)
            id_max = np.argmax(er1)
            er_target = er[:, id_max:id_max+1]

        stopping_time = time.process_time()
        self.traintime = stopping_time - starting_time
        self.err = rmse
        self.weights = [w1, w2]

        del inv_s, H, u
        return self
