from utils import *
import numpy as np
import time

class SpatialPartitioner:
    def __init__(self, min_pts=5, variance_tol=0.05):
        self.min_pts = min_pts
        self.variance_tol = variance_tol

    def partition(self, X, e):
        indices = np.arange(len(e))
        segments = []
        bounds = [(np.min(X[:, d]), np.max(X[:, d])) for d in range(X.shape[1])]
        X_aug = np.hstack((X, np.ones((len(X), 1))))
        e_flat = e.flatten()
        A_global = X_aug.T @ X_aug
        b_global = X_aug.T @ e_flat
        c_global = np.dot(e_flat, e_flat)
        self._recurse(X_aug, e_flat, indices, bounds, 0, segments, A_global, b_global, c_global)

        del X_aug, e_flat
        return segments

    def _recurse(self, X_aug, e, indices, bounds, depth, segments, A, b, c):
        n = len(indices)
        if n < 2 * self.min_pts:
            segments.append(indices)
            return

        try:
            A_stable = A + np.eye(A.shape[0]) * 1e-9
            w_trial = np.linalg.solve(A_stable, b)
            rss = c - np.dot(b, w_trial)
            rss = max(0.0, rss)
            var = rss / n
        except np.linalg.LinAlgError:
            var = float('inf')

        if var < self.variance_tol:
            segments.append(indices)
            return

        m = X_aug.shape[1] - 1
        dim = depth % m
        min_val, max_val = bounds[dim]

        if np.isclose(min_val, max_val):
            self._recurse(X_aug, e, indices, bounds, depth + 1, segments, A, b, c)
            return

        midpoint = (min_val + max_val) / 2.0
        left_mask = X_aug[indices, dim] <= midpoint
        right_mask = ~left_mask

        left_indices = indices[left_mask]
        right_indices = indices[right_mask]

        if len(left_indices) == 0 or len(right_indices) == 0:
            segments.append(indices)
            return

        X_left = X_aug[left_indices]
        e_left = e[left_indices]

        A_left = X_left.T @ X_left
        b_left = X_left.T @ e_left
        c_left = np.dot(e_left, e_left)

        A_right = A - A_left
        b_right = b - b_left
        c_right = c - c_left

        left_bounds = list(bounds)
        left_bounds[dim] = (min_val, midpoint)

        right_bounds = list(bounds)
        right_bounds[dim] = (midpoint, max_val)

        self._recurse(X_aug, e, left_indices, left_bounds, depth + 1, segments, A_left, b_left, c_left)
        self._recurse(X_aug, e, right_indices, right_bounds, depth + 1, segments, A_right, b_right, c_right)

        


class LPSM:
    def __init__(self, max_iter=5, min_pts=5, variance_tol=0.05, eta=1e-4, info=False):
        self.max_iter = max_iter
        self.eta = eta
        self.info = info
        self.partitioner = SpatialPartitioner(min_pts=min_pts, variance_tol=variance_tol)
        self.W_in = []
        self.beta = None
        self.training_time_ = 0.0

    def fit(self, X, y):
        start_time = time.process_time()
        y = y.reshape(-1, 1)
        N, m = X.shape
        X_aug = np.hstack((X, np.ones((N, 1))))
        ye = np.copy(y)

        inv_mat = np.array([[1.0 / N]])
        h_mat = np.ones((N, 1))
        u = h_mat.T @ y
        perr = np.sum(y**2) / N
        self.W_in = []

        for iteration in range(self.max_iter):
            segment_indices = self.partitioner.partition(X, ye)
            w_list = []

            for idxs in segment_indices:
                X_sub_aug = X_aug[idxs]
                e_sub = ye[idxs]
                e_sub_scaled = scale_to_range(e_sub)
                w_in = np.linalg.pinv(X_sub_aug) @ e_sub_scaled

                if np.linalg.norm(w_in) >= 1e-3:
                    w_list.append(w_in)

            if not w_list:
                break

            w_curr = np.hstack(w_list)
            hh = np.tanh(X_aug @ w_curr)
            htye = (ye.T @ hh).flatten()

            ii_sort = np.argsort(np.abs(htye))[::-1]
            htye = htye[ii_sort]
            hh = hh[:, ii_sort]
            w_curr = w_curr[:, ii_sort]

            hth = np.sum(hh * hh, axis=0)
            sentinel = 0
            added_nodes_this_iter = 0

            for j in range(hh.shape[1]):
                h_j = hh[:, j:j+1]
                ee = ye - h_j * (htye[j] / hth[j])
                rdc = np.sum(ee**2) / N

                if abs(rdc - perr) / perr >= self.eta or len(self.W_in) == 0:
                    cond, inv_mat, u, h_mat = block_inv(inv_mat, u, h_mat, h_j, y)
                    if cond:
                        self.W_in.append(w_curr[:, j:j+1])
                        sentinel = 1
                        added_nodes_this_iter += 1
                else:
                    break

            w2 = inv_mat @ u
            yp_new = h_mat @ w2
            ye = y - yp_new
            perr = np.sum(ye**2) / N
            self.beta = w2

            if not sentinel or added_nodes_this_iter == 0:
                break

        self.training_time_ = time.process_time() - start_time

        del X_aug, ye, inv_mat, h_mat, u, w_curr, hh, yp_new
        return self

    def predict(self, X):
        N = X.shape[0]
        X_aug = np.hstack((X, np.ones((N, 1))))
        H = np.ones((N, 1))

        for w_in in self.W_in:
            h_k = np.tanh(X_aug @ w_in).reshape(-1, 1)
            H = np.hstack((H, h_k))

        return H @ self.beta