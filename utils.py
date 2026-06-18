import numpy as np

def scale_to_range(y, feature_range=(-1, 1)):
    y_min, y_max = np.min(y), np.max(y)
    if y_max == y_min:
        return np.zeros_like(y)
    scale = (feature_range[1] - feature_range[0]) / (y_max - y_min)
    return feature_range[0] + (y - y_min) * scale

def fit_ls(x, y, c_val):
    s = 1.0

    ymin = np.min(y)
    ymax = np.max(y)

    if ymax > ymin:
        y = (y - ymin) * (2.0 * s) / (ymax - ymin) - s

    n, m = x.shape

    if n >= m:
        C = np.diag(
            np.concatenate(([0.0], np.ones(m - 1)))
        ) * c_val

        w = np.linalg.solve(
            x.T @ x + C,
            x.T @ y
        )

    else:
        C = np.eye(n) * c_val

        w = x.T @ np.linalg.solve(
            x @ x.T + C,
            y
        )

    return w


def locopt(y, step):
    l = len(y)

    lo = y[step:l-step] - y[0:l-2*step]
    hi = y[2*step:l] - y[step:l-step]

    lh = lo * hi

    yy = np.zeros((l, 1))

    yy[0] = -1
    yy[l - 1] = -1
    yy[step:l-step] = lh

    idx = np.where(yy <= 0)[0]

    return idx


def clustpoint(idx, y, eta):
    deltay = np.max(y) - np.min(y)

    l = len(idx)

    d = np.abs(
        y[idx[1:l]] -
        y[idx[0:l-1]]
    )

    iid = np.where(
        d >= eta * deltay
    )[0]

    return iid


def block_inv(inv_mat, u, H, h, t):
    cond = 1

    v = H.T @ h
    d = h.T @ h

    theta = inv_mat @ v

    alpha = d - v.T @ theta

    if abs(alpha[0, 0] / d[0, 0]) <= 1e-4:
        cond = 0
        return cond, inv_mat, u, H

    inv_s = 1.0 / alpha[0, 0]

    inv_c = -theta * inv_s

    inv_new = np.block([
        [
            inv_mat + inv_s * (theta @ theta.T),
            inv_c
        ],
        [
            inv_c.T,
            np.array([[inv_s]])
        ]
    ])

    H_new = np.hstack([H, h])

    u_new = np.vstack([
        u,
        h.T @ t
    ])

    return cond, inv_new, u_new, H_new


def sigm(x):
    return 1.0 / (1.0 + np.exp(-x))


def smooth(y, span):
    out = np.zeros_like(y)

    half = span // 2
    n = len(y)

    for i in range(n):
        w = min(i, n - 1 - i, half)

        out[i] = np.mean(
            y[i - w:i + w + 1]
        )

    return out

def mapminmax(x, ymin=-1.0, ymax=1.0):
    xmin = np.min(x, axis=1, keepdims=True)
    xmax = np.max(x, axis=1, keepdims=True)
    denom = xmax - xmin
    denom[denom == 0] = 1.0
    y = (ymax - ymin) * (x - xmin) / denom + ymin
    params = {'xmin': xmin, 'xmax': xmax, 'ymin': ymin, 'ymax': ymax}
    return y, params

def mapminmax_reverse(y, params):
    xmin = params['xmin']
    xmax = params['xmax']
    ymin = params['ymin']
    ymax = params['ymax']

    denom = ymax - ymin

    if isinstance(denom, np.ndarray):
        denom[denom == 0] = 1.0
    else:
        if denom == 0:
            denom = 1.0

    x = (y - ymin) * (xmax - xmin) / denom + xmin
    return x

def qr_cb_econ(A, B):
    Q, R = np.linalg.qr(A, mode='reduced')
    C = Q.T @ B
    return C, R

def qr_cb_full(A, B):
    Q, R = np.linalg.qr(A, mode='complete')
    C = Q.T @ B
    return C, R