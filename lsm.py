from utils import *
import numpy as np
import time

class LSMR:
    def __init__(self, iter_val=1, reg=True):
        self.iter = iter_val
        self.reg = reg
        self.sm_params = [0.02, 10]
        self.weights = []
        self.traintime = 0.0
        self.err = 0.0
        self.lambda_val = 1e-6

    def predict(self, x):
        n = x.shape[0]

        y = np.hstack([
            np.ones((n, 1)),
            np.tanh(
                np.hstack([
                    np.ones((n, 1)),
                    x
                ]) @ self.weights[0]
            )
        ]) @ self.weights[1]

        return y

    def fit(self, x, t):
        starting_time = time.process_time()

        n, m = x.shape

        xx = np.hstack([
            np.ones((n, 1)),
            x
        ])

        ye = t.copy()

        if self.reg:
            eta = 0.05
        else:
            eta = 0.25

        C = np.diag(
            np.concatenate(([0.0], np.ones(m)))
        ) * self.lambda_val

        invxx = np.linalg.pinv(
            xx.T @ xx + C
        )

        span = self.sm_params[0] * n
        # span = 15 # Fixed p
        sh = int(np.floor(span / 2))
        span = 2 * sh + 1

        if span < 3:
            span = 3

        w1 = np.empty((m + 1, 0))

        inv_mat = np.array([[1.0 / n]])
        H = np.ones((n, 1))
        u = H.T @ t

        perr = np.sum(t ** 2) / n

        for _ in range(self.iter):

            w = np.empty((m + 1, 0))

            w0 = invxx @ (xx.T @ ye)

            yp = xx @ w0

            ii = np.argsort(yp[:, 0])

            xx = xx[ii, :]
            H = H[ii, :]
            yp = yp[ii, :]
            ye = ye[ii, :]
            t = t[ii, :]

            y = t.copy()

            for _ in range(self.sm_params[1]):
                y = smooth(y, span)

            iid1 = locopt(y, 1)

            iid = clustpoint(iid1, y, eta)

            lid = len(iid)

            if lid > 0:
                for j in range(lid):

                    idx = (
                        (yp >= yp[iid1[iid[j]]]) &
                        (yp <= yp[iid1[iid[j] + 1]])
                    )

                    idx = idx[:, 0]

                    ww = fit_ls(
                        xx[idx, :],
                        t[idx, :],
                        self.lambda_val
                    )

                    if np.linalg.norm(
                        ww[1:m + 1, :]
                    ) > 1e-3:

                        w = np.hstack([
                            w,
                            ww
                        ])

            if w.shape[1] == 0:
                w = w0

            hh = np.tanh(xx @ w)

            htye = (ye.T @ hh).ravel()

            ii = np.argsort(
                np.abs(htye)
            )[::-1]

            htye = htye[ii]
            hh = hh[:, ii]
            w = w[:, ii]

            hth = np.sum(
                hh * hh,
                axis=0
            )

            sentinel = 0

            for j in range(hh.shape[1]):

                ee = (
                    ye -
                    hh[:, j:j+1] *
                    (htye[j] / hth[j])
                )

                rdc = np.sum(
                    ee ** 2
                ) / n

                if (
                    abs(rdc - perr) / perr >= 1e-4
                    or
                    w1.shape[1] == 0
                ):

                    cond, inv_mat, u, H = block_inv(
                        inv_mat,
                        u,
                        H,
                        hh[:, j:j+1],
                        t
                    )

                    if cond:

                        w1 = np.hstack([
                            w1,
                            w[:, j:j+1]
                        ])

                        sentinel = 1

                else:
                    # continue
                    break

            w2 = inv_mat @ u

            yp = H @ w2

            ye = t - yp

            perr = np.sum(
                ye ** 2
            ) / n

            self.err = perr

            self.weights = [
                w1,
                w2
            ]

            if not sentinel:
                break

        self.traintime = (
            time.process_time()
            - starting_time
        )

        return self