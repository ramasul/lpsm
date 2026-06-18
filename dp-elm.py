from utils import *
import numpy as np
import time

class DPELM:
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
        T, R = qr_cb_econ(H, t)

        del H, x_padded

        fnorm_t = np.sum(T ** 2)
        r_idx = list(range(self.n_hidden))

        for i_py in range(self.n_hidden):
            min_idx = self.n_hidden - i_py - 1
            min_er = np.sum(T[self.n_hidden - i_py - 1, :] ** 2)

            for j_py in range(self.n_hidden - i_py - 1):
                r_sub = R[j_py : self.n_hidden - i_py, j_py + 1 : self.n_hidden - i_py]
                t_sub = T[j_py : self.n_hidden - i_py, :]

                tt, _ = qr_cb_full(r_sub, t_sub)
                t_sq_norm = np.sum(tt[-1, :] ** 2)

                if t_sq_norm < min_er:
                    min_er = t_sq_norm
                    min_idx = j_py

            r_idx.pop(min_idx)
            R = np.delete(R, min_idx, axis=1)

            if min_idx != self.n_hidden - i_py - 1:
                r_sub_2 = R[min_idx : self.n_hidden, min_idx : self.n_hidden - i_py - 1]
                t_sub_2 = T[min_idx : self.n_hidden, :]

                c_new, r_new = qr_cb_full(r_sub_2, t_sub_2)

                T[min_idx : self.n_hidden, :] = c_new
                R[min_idx : self.n_hidden, min_idx : self.n_hidden - i_py - 1] = r_new

            if np.sum(T[0 : self.n_hidden - i_py - 1, :] ** 2) <= fnorm_t * (1.0 - self.eta):
                break

        w1 = w1[:, r_idx]
        w2 = np.linalg.pinv(R) @ T

        self.traintime = time.process_time() - start_time
        self.weights = [w1, w2]

        del R, T

        return self
