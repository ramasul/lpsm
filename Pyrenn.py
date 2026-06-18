import numpy as np

class Pyrenn_old:
    def __init__(self, nn, dIn=None, dIntern=None, dOut=None):
        if dIn is None: dIn = [0]
        if dIntern is None: dIntern = []
        if dOut is None: dOut = []

        self.delay = {'In': dIn, 'Intern': dIntern, 'Out': dOut}
        self.nn = nn
        self.M = len(nn) - 1
        self.layers = nn[1:]

        safe_dIn = max(dIn) if dIn else 0
        safe_dIntern = max(dIntern) if dIntern else 0
        safe_dOut = max(dOut) if dOut else 0
        self.dmax = max(safe_dIn, safe_dIntern, safe_dOut)

        self.normP = None
        self.normY = None

        self._w_Create()
        self.w = self.w0.copy()
        self.N = len(self.w0)

    def _w_Create(self):
        M = self.M
        layers = self.layers
        delay = self.delay
        inputs = self.nn[0]

        X, U = [], []
        IW, LW, L_b, L_f, dL, CX_LW, CU_LW, b = {}, {}, {}, {}, {}, {}, {}, {}

        I = {1: [1]}
        dI = {(1, 1): delay['In']}

        for d in dI[1, 1]:
            IW[1, 1, d] = np.random.rand(layers[0], inputs) - 0.5
        X.append(1)

        for m in range(1, M + 1):
            L_b[m], L_f[m] = [], []

            if m > 1:
                l = m - 1
                dL[m, l] = [0]
                LW[m, l, 0] = np.random.rand(layers[m - 1], layers[l - 1]) - 0.5
                L_b[l].append(m)
                L_f[m].append(l)

            for l in range(m, M + 1):
                if m == 1 and l == M:
                    dL[m, l] = delay['Out']
                else:
                    dL[m, l] = delay['Intern']

                for d in dL[m, l]:
                    LW[m, l, d] = np.random.rand(layers[m - 1], layers[l - 1]) - 0.5
                    if l not in L_f[m]: L_f[m].append(l)
                    if l >= m and d > 0:
                        if m not in X: X.append(m)
                        if l not in U: U.append(l)

            b[m] = np.random.rand(layers[m - 1]) - 0.5

        if M not in U: U.append(M)

        for u in U:
            CX_LW[u] = []
            for x in X:
                if u in L_f.get(x, []) and np.any(np.array(dL.get((x, u), [])) > 0) and x not in CX_LW[u]:
                    CX_LW[u].append(x)

        for x in range(1, M + 1):
            CU_LW[x] = []
            for u in U:
                if np.any(np.array(dL.get((x, u), [])) > 0):
                    CU_LW[x].append(u)

        self.U, self.X, self.dL, self.dI = U, X, dL, dI
        self.L_b, self.L_f, self.I = L_b, L_f, I
        self.CX_LW, self.CU_LW = CX_LW, CU_LW
        self.w0 = self._Wb2w(IW, LW, b)

    def _Wb2w(self, IW, LW, b):
        w = np.array([])
        for m in range(1, self.M + 1):
            if m == 1:
                for i in self.I[m]:
                    for d in self.dI[m, i]:
                        w = np.append(w, IW[m, i, d].flatten('F'))
            for l in self.L_f[m]:
                for d in self.dL[m, l]:
                    w = np.append(w, LW[m, l, d].flatten('F'))
            w = np.append(w, b[m])
        return w

    def _w2Wb(self):
        w_temp = self.w.copy()
        IW, LW, b = {}, {}, {}

        for m in range(1, self.M + 1):
            if m == 1:
                for i in self.I[m]:
                    for d in self.dI[m, i]:
                        w_i = self.nn[0] * self.layers[m - 1]
                        vec = w_temp[:w_i]
                        w_temp = w_temp[w_i:]
                        IW[m, i, d] = np.reshape(vec, (self.layers[m - 1], -1), order='F')
            for l in self.L_f[m]:
                for d in self.dL[m, l]:
                    w_i = self.layers[l - 1] * self.layers[m - 1]
                    vec = w_temp[:w_i]
                    w_temp = w_temp[w_i:]
                    LW[m, l, d] = np.reshape(vec, (self.layers[m - 1], -1), order='F')
            w_i = self.layers[m - 1]
            b[m] = w_temp[:w_i]
            w_temp = w_temp[w_i:]

        return IW, LW, b

    def _prepare_data(self, P, Y, P0=None, Y0=None):
        if P.ndim == 1: P = np.array([P])
        if Y.ndim == 1: Y = np.array([Y])

        if np.shape(P)[0] != self.nn[0]: raise ValueError("P dim mismatch")
        if np.shape(Y)[0] != self.nn[-1]: raise ValueError("Y dim mismatch")

        if P0 is not None and Y0 is not None:
            if P0.ndim == 1: P0 = np.array([P0])
            if Y0.ndim == 1: Y0 = np.array([Y0])
            q0 = np.shape(P0)[1]
            a = {}
            for i in range(1, q0 + 1):
                for j in range(1, self.M):
                    a[i, j] = np.zeros(self.nn[j])
                a[i, self.M] = Y0[:, i - 1] / self.normY
            P_ = np.concatenate([P0, P], axis=1)
            Y_ = np.concatenate([Y0, Y], axis=1)
        else:
            P_ = P.copy()
            Y_ = Y.copy()
            q0, a = 0, {}

        P_norm = P_.copy()
        Y_norm = Y_.copy()

        if self.normP is None:
            self.normP = np.ones(np.shape(P_)[0])
            for p in range(np.shape(P_)[0]):
                self.normP[p] = np.max([np.max(np.abs(P_[p])), 1.0])
            self.normY = np.ones(np.shape(Y_)[0])
            for y in range(np.shape(Y_)[0]):
                self.normY[y] = np.max([np.max(np.abs(Y_[y])), 1.0])

        for p in range(np.shape(P_)[0]):
            P_norm[p] = P_[p] / self.normP[p]
        for y in range(np.shape(Y_)[0]):
            Y_norm[y] = Y_[y] / self.normY[y]

        return {'P': P_norm, 'Y': Y_norm, 'a': a, 'q0': q0}

    def _NNOut_(self, P, IW, LW, b, a=None, q0=0):
        if a is None: a = {}
        n = {}
        Q = P.shape[1]
        Y_NN = np.zeros((self.nn[-1], Q))

        for q in range(q0 + 1, Q + 1):
            a[q, 1] = 0
            for m in range(1, self.M + 1):
                n[q, m] = 0
                if m == 1:
                    for i in self.I[m]:
                        for d in self.dI[m, i]:
                            if (q - d) > 0:
                                n[q, m] += np.dot(IW[m, i, d], P[:, q - d - 1])
                for l in self.L_f[m]:
                    for d in self.dL[m, l]:
                        if (q - d) > 0:
                            n[q, m] += np.dot(LW[m, l, d], a[q - d, l])
                n[q, m] += b[m]

                if m == self.M:
                    a[q, self.M] = n[q, self.M]
                else:
                    a[q, m] = np.tanh(n[q, m])
            Y_NN[:, q - 1] = a[q, self.M]

        Y_NN = Y_NN[:, q0:]
        return Y_NN, n, a

    def NNOut(self, P, P0=None, Y0=None):
        Y = np.zeros((self.layers[-1], int(np.size(P) / self.nn[0])))
        data = self._prepare_data(P, Y, P0=P0, Y0=Y0)
        IW, LW, b = self._w2Wb()
        Y_NN = self._NNOut_(data['P'], IW, LW, b, a=data['a'], q0=data['q0'])[0]

        Y_NN_scaled = Y_NN.copy()
        for y in range(np.shape(Y_NN)[0]):
            Y_NN_scaled[y] = Y_NN[y] * self.normY[y]

        if np.shape(Y_NN_scaled)[0] == 1:
            return Y_NN_scaled[0]
        return Y_NN_scaled

    def _calc_error(self, data):
        IW, LW, b = self._w2Wb()
        Y_NN, _, _ = self._NNOut_(data['P'], IW, LW, b, a=data['a'], q0=data['q0'])
        Y_delta = data['Y'] - Y_NN
        e = np.reshape(Y_delta, (1, -1), order='F')[0]
        return np.dot(e, e.transpose())

    def _RTRL(self, data):
        P, Y, a, q0 = data['P'], data['Y'], data['a'], data['q0']
        IW, LW, b = self._w2Wb()

        Y_NN, n, a = self._NNOut_(P, IW, LW, b, a=a, q0=q0)
        Y_delta = Y - Y_NN
        e = np.reshape(Y_delta, (1, -1), order='F')[0]
        E = np.dot(e, e.transpose())

        Q = P.shape[1]
        Q0 = Q - q0
        dAu_db, dAu_dIW, dAu_dLW, dA_dw, S, Cs, CsX = {}, {}, {}, {}, {}, {}, {}

        J = np.zeros((Q0 * self.layers[-1], self.N))
        for q in range(1, q0 + 1):
            for u in self.U:
                dAu_dLW[q, u] = np.zeros((self.layers[u - 1], self.N))

        for q in range(q0 + 1, Q + 1):
            U_ = []
            for u in self.U:
                Cs[u], CsX[u] = [], []
                dA_dw[q, u] = 0

            for m in range(self.M, 0, -1):
                for u in U_:
                    S[q, u, m] = 0
                    for l in self.L_b[m]:
                        S[q, u, m] += np.dot(np.dot(S[q, u, l], LW[l, m, 0]), np.diag(1 - (np.tanh(n[q, m]))**2))
                    if m not in Cs[u]:
                        Cs[u].append(m)
                        if m in self.X: CsX[u].append(m)
                if m in self.U:
                    if m == self.M:
                        S[q, m, m] = np.diag(np.ones(self.nn[-1]))
                    else:
                        S[q, m, m] = np.diag(1 - (np.tanh(n[q, m]))**2)
                    U_.append(m)
                    Cs[m].append(m)
                    if m in self.X: CsX[m].append(m)

            for u in sorted(self.U):
                dAe_dw = np.empty((self.layers[u - 1], 0))
                for m in range(1, self.M + 1):
                    if m == 1:
                        for i in self.I[m]:
                            for d in self.dI[m, i]:
                                if (q, u, m) not in S or d >= q:
                                    dAu_dIW[m, i, d] = np.kron(P[:, q - d - 1].transpose(), np.zeros((self.layers[u - 1], self.layers[m - 1])))
                                else:
                                    dAu_dIW[m, i, d] = np.kron(P[:, q - d - 1].transpose(), S[q, u, m])
                                dAe_dw = np.append(dAe_dw, dAu_dIW[m, i, d], 1)

                    for l in self.L_f[m]:
                        for d in self.dL[m, l]:
                            if (q, u, m) not in S or d >= q:
                                dAu_dLW[m, l, d] = np.kron(a[q, l].transpose(), np.zeros((self.layers[u - 1], self.layers[m - 1])))
                            else:
                                dAu_dLW[m, l, d] = np.kron(a[q - d, l].transpose(), S[q, u, m])
                            dAe_dw = np.append(dAe_dw, dAu_dLW[m, l, d], 1)

                    if (q, u, m) not in S:
                        dAu_db[m] = np.zeros((self.layers[u - 1], self.layers[m - 1]))
                    else:
                        dAu_db[m] = S[q, u, m]
                    dAe_dw = np.append(dAe_dw, dAu_db[m], 1)

                dAd_dw = 0
                for x in CsX[u]:
                    sum_u_ = 0
                    for u_ in self.CU_LW[x]:
                        sum_d = 0
                        for d in self.dL[x, u_]:
                            if (q - d > 0) and (d > 0):
                                sum_d += np.dot(LW[x, u_, d], dA_dw[q - d, u_])
                        sum_u_ += sum_d

                    if isinstance(sum_u_, np.ndarray) or sum_u_ != 0:
                        dAd_dw += np.dot(S[q, u, x], sum_u_)

                dA_dw[q, u] = dAe_dw + dAd_dw

            J[range(((q - q0) - 1) * self.nn[-1], (q - q0) * self.nn[-1]), :] = -dA_dw[q, self.M]

            if q > self.dmax:
                new_dA_dw = dict(dA_dw)
                for key in dA_dw.keys():
                    if key[0] == q - self.dmax:
                        del new_dA_dw[key]
                dA_dw = new_dA_dw
            S = {}

        return J, E, e

    # def train_LM(self, P, Y, k_max=100, E_stop=1e-10, dampfac=3.0, dampconst=10.0, verbose=False, min_E_step=1e-09):
    #     data = self._prepare_data(P, Y)
    #     J, E, e = self._RTRL(data)
    #     k = 0
    #     ErrorHistory = np.zeros(k_max + 1)
    #     ErrorHistory[k] = E
    #     if verbose: print(f'Iteration: {k} \t Error: {E} \t scale factor: {dampfac}')

    #     early = 0
    #     while True:
    #         JJ = np.dot(J.transpose(), J)
    #         w = self.w
    #         while True:
    #             g = np.dot(J.transpose(), e)
    #             try:
    #                 G = np.linalg.inv(JJ + dampfac * np.eye(self.N))
    #             except np.linalg.LinAlgError:
    #                 w_delta = 1.0 / 1e10 * g
    #             else:
    #                 w_delta = np.dot(-G, g)

    #             self.w = w + w_delta
    #             Enew = self._calc_error(data)

    #             if Enew < E and abs(E - Enew) >= min_E_step:
    #                 dampfac = dampfac / dampconst
    #                 early = 0
    #                 break
    #             else:
    #                 dampfac = dampfac * dampconst
    #                 if abs(E - Enew) <= min_E_step:
    #                     early += 1
    #                     if verbose and early >= 5.0:
    #                         print('5 Times * E-Enew<=min_E_step Encountered!!')
    #                     break

    #         J, E, e = self._RTRL(data)
    #         k += 1
    #         ErrorHistory[k] = E
    #         if verbose: print(f'Iteration: {k} \t Error: {E} \t scale factor: {dampfac}')

    #         if k >= k_max or E <= E_stop or early >= 5.0:
    #             break

    #     self.ErrorHistory = ErrorHistory[:k]
    #     return self

    def train_LM(self, P, Y, P_val=None, Y_val=None, k_max=100, E_stop=1e-10, dampfac=3.0, dampconst=10.0, min_E_step=1e-09, patience=5):
        data = self._prepare_data(P, Y)
        val_data = self._prepare_data(P_val, Y_val) if P_val is not None and Y_val is not None else None

        J, E, e = self._RTRL(data)
        k = 0
        ErrorHistory = np.zeros(k_max + 1)
        ErrorHistory[k] = E

        best_val_loss = float('inf')
        best_w = self.w.copy()
        patience_counter = 0
        early = 0

        while True:
            JJ = np.dot(J.transpose(), J)
            w = self.w
            while True:
                g = np.dot(J.transpose(), e)
                try:
                    G = np.linalg.inv(JJ + dampfac * np.eye(self.N))
                except np.linalg.LinAlgError:
                    w_delta = 1.0 / 1e10 * g
                else:
                    w_delta = np.dot(-G, g)

                self.w = w + w_delta
                Enew = self._calc_error(data)

                if Enew < E and abs(E - Enew) >= min_E_step:
                    dampfac = dampfac / dampconst
                    early = 0
                    break
                else:
                    dampfac = dampfac * dampconst
                    if abs(E - Enew) <= min_E_step:
                        early += 1
                        break
            if val_data is not None:
                val_loss = self._calc_error(val_data)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_w = self.w.copy()
                    patience_counter = 0
                else:
                    patience_counter += 1

            J, E, e = self._RTRL(data)
            k += 1
            ErrorHistory[k] = E

            if k >= k_max or E <= E_stop or early >= 5.0 or (val_data is not None and patience_counter >= patience):
                if val_data is not None:
                    self.w = best_w 
                break

        self.ErrorHistory = ErrorHistory[:k]
        return self