from utils import *
import numpy as np
import time

class CPELM:
    def __init__(self, n_hidden=100):
        self.n_hidden = n_hidden
        self.weights = []
        self.traintime = 0.0
        self.eta = 1e-3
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

        H = np.tanh(x_padded @ w1)
        del x_padded

        T, R = qr_cb_econ(H, t)
        del H

        fnorm_t = np.sum(T ** 2)
        r_idx = np.arange(self.n_hidden)
        l_final = 0

        for i_py in range(self.n_hidden):
            max_idx = i_py
            max_er = 1e10

            for j_py in range(i_py, self.n_hidden):
                tt, _ = qr_cb_econ(R[i_py:self.n_hidden, j_py:j_py+1], T[i_py:self.n_hidden, :])
                t_sq_norm = np.sum(tt ** 2)

                if t_sq_norm > max_er:
                    max_er = t_sq_norm
                    max_idx = j_py

            r_idx[[i_py, max_idx]] = r_idx[[max_idx, i_py]]
            R[:, [i_py, max_idx]] = R[:, [max_idx, i_py]]

            a_col = R[i_py:self.n_hidden, i_py:i_py+1]

            if i_py + 1 < self.n_hidden:
                b_mat = np.hstack([R[i_py:self.n_hidden, i_py+1:self.n_hidden], T[i_py:self.n_hidden, :]])
            else:
                b_mat = T[i_py:self.n_hidden, :]

            temp, r_new = qr_cb_full(a_col, b_mat)

            R[i_py:self.n_hidden, i_py:i_py+1] = r_new

            cols_r = self.n_hidden - i_py - 1
            if cols_r > 0:
                R[i_py:self.n_hidden, i_py+1:self.n_hidden] = temp[:, 0:cols_r]
                T[i_py:self.n_hidden, :] = temp[:, cols_r:]
            else:
                T[i_py:self.n_hidden, :] = temp

            if np.sum(T[0:i_py+1, :] ** 2) >= fnorm_t * (1.0 - self.eta):
                l_final = i_py + 1
                break

        if l_final == 0:
            l_final = self.n_hidden

        w1 = w1[:, r_idx[:l_final]]
        w2 = np.linalg.pinv(R[0:l_final, 0:l_final]) @ T[0:l_final, :]

        self.traintime = time.process_time() - start_time
        self.weights = [w1, w2]

        del R, T

        return self
