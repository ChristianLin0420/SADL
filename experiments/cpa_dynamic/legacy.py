"""Original CPA branch alone when the unused legacy spectral solve fails."""

from .certificate import projection, history, fit_switch, np
from scipy.optimize import minimize


def cpa_only(obs, u):
    mu, q = projection(obs)
    h = history(u).reshape(-1, 4)
    whiten = lambda x: np.linalg.solve(np.linalg.cholesky(x.T @ x / len(x)), x.T).T
    h = whiten(h)
    z = obs - mu
    j, l = [s.reshape(-1, 192).T @ h / len(h) for s in [z[:, 2:-1], z[:, 3:]]]
    par = fit_switch(z, u, q.T)
    v = q @ par["q"].T
    # Incumbent proxies are leading directions of unconditional response off the switch plane.
    fixed = q @ par["reg"][-4:-2].T
    f = np.linalg.svd(fixed - v @ (v.T @ fixed), full_matrices=False)[0]
    raw = np.array(
        [j.T @ (np.outer(a, a) - np.outer(b, b)) @ l for a, b in zip(f.T, v.T)]
    )
    G = (raw + raw.transpose(0, 2, 1)) / 2
    eig, basis = np.linalg.eigh(G.mean(0))
    # Shared eigenbasis. Maximum aggregate and maximum minimum conditional contrast.
    w = np.array([np.diag(basis.T @ g @ basis) for g in G])
    w /= max(1.0e-12, np.abs(w).max())
    leak = np.array([np.square(basis.T @ x.T @ v).sum(1) for x in (j, l)])
    leak /= np.maximum(leak.sum(1, keepdims=True), 1.0e-15)

    def solve(ws):
        def con(a):
            return np.r_[
                2 - a[:4].sum(), 1 - 100 * leak @ a[:4] ** 2, ws @ a[:4] - a[4]
            ]

        r = minimize(
            lambda a: -a[-1],
            np.r_[np.zeros(4), -0.01],
            bounds=[(0, 1)] * 4 + [(None, None)],
            constraints=dict(type="ineq", fun=con),
            method="SLSQP",
            options={"maxiter": 500, "ftol": 1e-11},
        )
        if not r.success or con(r.x).min() < -1e-6:
            raise RuntimeError(r)
        return r.x[:4]

    return (basis * solve(w)) @ basis.T
