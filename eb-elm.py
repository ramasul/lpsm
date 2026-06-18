from utils import *
import numpy as np
import time

class EBELM:
    def __init__(self, n=100, k=10):
        self.n = n
        self.k = k
        self.weights = []
        self.traintime = 0.0
        self.err = 0.0
        self.eta = 1e-4
        self.params = []

    def predict(self, x):
        n_instances = x.shape[0]
        x_padded = np.hstack([np.ones((n_instances, 1)), x])
        y = np.tanh(x_padded @ self.weights[0])
        n_node = y.shape[1]

        for i in range(1, n_node, 2):
            y_row = y[:, i:i+1].T
            y_rev = mapminmax_reverse(y_row, self.params[i//2])
            y[:, i:i+1] = y_rev.T

        y = y @ self.weights[1]
        return y

    def fit(self, x, t):
        start_time = time.process_time()

        n_instances, n_features = x.shape
        pinvx = np.linalg.pinv(x)

        x_padded = np.hstack([np.ones((n_instances, 1)), x])

        w1 = np.zeros((n_features + 1, self.n))
        w2 = np.zeros((self.n, t.shape[1]))

        e = np.copy(t)
        ev = np.copy(e)
        eopt = np.trace(e.T @ e)
        self.params = []

        for i in range(self.n):
            if i % 2 == 0:
                w1setk = 2 * np.random.rand(n_features + 1, self.k) - 1
                w1setk[0, 0] = (w1setk[0, 0] + 1) / 2.0

                for j in range(self.k):
                    w1_j = w1setk[:, j:j+1]
                    h = np.tanh(x_padded @ w1_j)

                    hth = (h.T @ h).item()
                    if hth == 0:
                        continue

                    w2_temp = (h.T @ e) / hth
                    e_temp = e - h @ w2_temp
                    en = np.trace(e_temp.T @ e_temp)

                    if en < eopt:
                        w1[:, i:i+1] = w1_j
                        w2[i:i+1, :] = w2_temp
                        ev = np.copy(e_temp)
                        eopt = en
            else:
                w2_prev = w2[i-1:i, :]
                w2_prev_safe = np.where(w2_prev == 0, 1e-10, w2_prev)
                h2n = e / w2_prev_safe

                h2n_t, par = mapminmax(h2n.T, -0.9, 0.9)
                self.params.append(par)

                h2n = np.arctanh(h2n_t.T)

                w1[1:, i:i+1] = pinvx @ h2n
                h_unpadded = x @ w1[1:, i:i+1]
                w1[0, i] = np.sqrt(np.mean((h2n - h_unpadded) ** 2))

                h_adjusted = np.tanh(h_unpadded + w1[0, i])
                h_rev_t = mapminmax_reverse(h_adjusted.T, par)
                h_final = h_rev_t.T

                hth = (h_final.T @ h_final).item()
                if hth != 0:
                    w2[i:i+1, :] = (h_final.T @ e) / hth

                ev = e - h_final @ w2[i:i+1, :]

            e = np.copy(ev)

            if np.mean(e ** 2) < self.eta:
                w1 = w1[:, :i+1]
                w2 = w2[:i+1, :]
                break

        self.traintime = time.process_time() - start_time
        self.err = np.mean(e ** 2)
        self.weights = [w1, w2]

        del x_padded, e, ev, pinvx

        return self
