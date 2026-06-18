import numpy as np
from scipy.linalg import solve

class Pyrenn:
    def __init__(self, nn, dIn=None, dIntern=None, dOut=None):
        self.nn = nn
        self.n_features = nn[0]
        self.n_hidden = nn[1]
        self.n_targets = nn[2]

        self.W1 = np.random.rand(self.n_hidden, self.n_features) - 0.5
        self.b1 = np.random.rand(self.n_hidden, 1) - 0.5
        self.W2 = np.random.rand(self.n_targets, self.n_hidden) - 0.5
        self.b2 = np.random.rand(self.n_targets, 1) - 0.5

        self.w = self._pack(self.W1, self.b1, self.W2, self.b2)
        self.N = len(self.w)

        self.normP = None
        self.normY = None

    def _pack(self, W1, b1, W2, b2):
        return np.concatenate([W1.flatten(), b1.flatten(), W2.flatten(), b2.flatten()])

    def _unpack(self, w_flat):
        idx = 0
        s1 = self.n_hidden * self.n_features
        W1 = w_flat[idx : idx+s1].reshape(self.n_hidden, self.n_features)
        idx += s1

        s2 = self.n_hidden
        b1 = w_flat[idx : idx+s2].reshape(self.n_hidden, 1)
        idx += s2

        s3 = self.n_targets * self.n_hidden
        W2 = w_flat[idx : idx+s3].reshape(self.n_targets, self.n_hidden)
        idx += s3

        b2 = w_flat[idx:].reshape(self.n_targets, 1)
        return W1, b1, W2, b2

    def _prepare_data(self, P, Y):
        if self.normP is None:
            self.normP = np.max(np.abs(P), axis=1, keepdims=True)
            self.normP[self.normP == 0] = 1.0
            
            self.normY = np.max(np.abs(Y), axis=1, keepdims=True)
            self.normY[self.normY == 0] = 1.0

        return P / self.normP, Y / self.normY

    def _forward(self, P, w_flat):
        W1, b1, W2, b2 = self._unpack(w_flat)
        Z1 = np.dot(W1, P) + b1
        A1 = np.tanh(Z1)
        A2 = np.dot(W2, A1) + b2
        return A1, A2

    def NNOut(self, P):
        nP = self.normP if self.normP is not None else 1.0
        nY = self.normY if self.normY is not None else 1.0
        
        _, A2 = self._forward(P / nP, self.w)
        return A2 * nY

    def _calc_error(self, P_norm, Y_norm, w_flat):
        _, A2 = self._forward(P_norm, w_flat)
        e = (Y_norm - A2).flatten('F')
        return np.dot(e, e)

    def _compute_jacobian(self, P_norm, Y_norm, w_flat):
        W1, b1, W2, b2 = self._unpack(w_flat)
        A1, A2 = self._forward(P_norm, w_flat)

        Q = P_norm.shape[1]
        O = self.n_targets
        
        e = (Y_norm - A2).flatten('F')
        J = np.zeros((Q * O, self.N))
        eye_O = np.eye(O)

        for q in range(Q):
            row_start = q * O
            row_end = (q + 1) * O

            d_W2 = np.kron(eye_O, A1[:, q])
            d_b2 = eye_O

            D_q = np.diag(1.0 - A1[:, q]**2)
            temp = np.dot(W2, D_q)
            
            d_W1 = np.kron(temp, P_norm[:, q])
            d_b1 = temp

            J[row_start:row_end, :] = -np.concatenate([d_W1, d_b1, d_W2, d_b2], axis=1)

        return J, e

    def train_LM(self, P, Y, P_val=None, Y_val=None, k_max=100, E_stop=1e-10, dampfac=3.0, dampconst=10.0, min_E_step=1e-09, patience=5):
        P_norm, Y_norm = self._prepare_data(P, Y)
        
        if P_val is not None and Y_val is not None:
            P_val_norm = P_val / self.normP
            Y_val_norm = Y_val / self.normY
        else:
            P_val_norm = Y_val_norm = None

        E = self._calc_error(P_norm, Y_norm, self.w)
        k = 0
        ErrorHistory = [E]

        best_val_loss = float('inf')
        best_w = self.w.copy()
        patience_counter = 0

        while True:
            J, e = self._compute_jacobian(P_norm, Y_norm, self.w)
            JJ = np.dot(J.T, J)
            g = np.dot(J.T, e)
            
            while True:
                try:
                    H = JJ + dampfac * np.eye(self.N)
                    w_delta = solve(H, -g, assume_a='pos') 
                except np.linalg.LinAlgError:
                    w_delta = (1.0 / 1e10) * -g

                w_new = self.w + w_delta
                Enew = self._calc_error(P_norm, Y_norm, w_new)

                if Enew < E and abs(E - Enew) >= min_E_step:
                    dampfac /= dampconst
                    self.w = w_new
                    E = Enew
                    break
                else:
                    dampfac *= dampconst
                    if abs(E - Enew) <= min_E_step:
                        self.w = w_new
                        E = Enew
                        break

            ErrorHistory.append(E)

            if P_val_norm is not None:
                val_loss = self._calc_error(P_val_norm, Y_val_norm, self.w)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_w = self.w.copy()
                    patience_counter = 0
                else:
                    patience_counter += 1

            k += 1

            if k >= k_max or E <= E_stop or (P_val_norm is not None and patience_counter >= patience):
                if P_val_norm is not None:
                    self.w = best_w
                break

        self.ErrorHistory = np.array(ErrorHistory)
        return self