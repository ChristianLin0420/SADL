"""Reset calibration. Known gain assignments are weak supervision."""

from .mechanism import *
from mh_peira_svreg.adaptive import polar
from mh_peira_svreg.theory import moments, operator, plane
from mh_peira_svreg.direction import proposals


def projection(q):
    return q @ q.T


def contrast(y, signature, other):
    n = np.c_[np.ones(len(other)), other]
    r = signature - n @ np.linalg.lstsq(n, signature, rcond=None)[0]
    if np.linalg.norm(r) < 1.0e-8:
        return None
    return np.tensordot(r / (r @ r), y, axes=1)


def one(seed):
    rng = np.random.default_rng(seed)
    n = 16384
    o = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    x = rng.normal(size=(n, 6))
    a = rng.normal(size=(n, 2))
    v = np.square(x @ (U - V).T).sum(1) < -4 * np.log(0.95)
    f = np.square(x @ (U - F).T).sum(1) < -4 * np.log(0.95)
    y0 = (
        x @ A + (0.35 * a) @ U + np.sqrt(0.402) * a @ F + rng.normal(size=x.shape) * 0.4
    )
    s = np.array([-1, -1, 1, 1])
    z = np.array([-1, 1, -1, 1])
    noise = rng.normal(size=(4, n, 6)) * 0.08
    xv = x @ o
    # Paired resets share background innovations, leaving independent measurement errors.
    T = []
    deltas = []
    for y in [
        v[:, None] * a @ V @ o,
        f[:, None] * a @ F @ o,
        *[b @ o for b in noise],
        y0 @ o,
    ]:
        T.append(moments(xv, y, a)[0])
        deltas.append(y.T @ a / n)
    T = np.array(T)
    deltas = np.array(deltas)
    u = o.T @ U.T
    out = []
    for mode in "factorial near collinear absent swapped hidden shifted shared".split():
        g = z + 0.04 * s if mode == "near" else z if mode == "collinear" else s
        # g is the true target modulation, z is the competing modulation.
        if mode == "absent":
            g = s * 0
        tau = s if mode in ("swapped", "absent") else g

        def env(t):
            Y = (
                t[6] + t[2:6] + g[:, None, None, None] * t[0]
                if t.ndim == 4
                else t[6] + t[2:6] + g[:, None, None] * t[0]
            )
            expand = lambda a: a.reshape((4,) + (1,) * (t.ndim - 1))
            Y = Y + expand(z) * t[1]
            if mode == "swapped":
                Y = t[6] + t[2:6] + expand(z) * t[0] + expand(s) * t[1]
            if mode == "shifted":
                Y += 0.7 * expand(s) * t[1]
            if mode == "shared":
                Y = Y - t[2:6]
            return contrast(Y, tau, z)

        t = env(T)
        d = env(deltas)
        valid = t is not None and mode != "hidden"
        if valid:
            H = operator(t, t)
            R, gap = plane(H)
            e = np.linalg.norm(projection(R) - o.T @ Q @ Q.T @ o, 2)
            q = polar(d)
            signal = np.linalg.norm(d)
            active = signal > 0.025 and gap > 0.00035
            first = np.square(V @ o @ q).sum() / 2
            if mode == "factorial":
                rel = R
                direct = q
        else:
            gap = signal = e = first = np.nan
            active = False
        out.append(
            dict(
                seed=seed,
                case=mode,
                operator_error=e,
                first=first,
                gap=gap,
                signal=signal,
                active=int(active),
                identifiable=int(valid),
            )
        )
    # Independent randomized arm-only calibration with known additive Gaussian noise.
    a = rng.normal(size=(65536, 2))
    y = 0.35 * a @ u.T + 0.35 * rng.normal(size=(len(a), 6))
    an = []
    from scipy.stats import chi2

    for n in [4096, 16384, 32768, 65536]:
        d = np.linalg.lstsq(a[:n], y[:n], rcond=None)[0].T
        eta = 0.35 * np.sqrt(
            chi2.ppf(1 - 0.05 / 4, 12) / np.linalg.eigvalsh(a[:n].T @ a[:n])[0]
        )
        an.append(o @ polar(d))
        out.append(
            dict(
                seed=seed,
                case="arm" + str(n),
                eta=eta,
                error=np.linalg.norm(d - 0.35 * u),
                active=int(eta <= 0.035),
                first=np.square(u.T @ polar(d)).sum() / 2,
            )
        )
    return np.array(an), o @ rel, o @ direct, out


def run():
    rows = []
    selector = []
    (E / "cal").mkdir(exist_ok=True, parents=True)
    for s in range(18200, 18264):
        a, q, v, t = one(s)
        rows += t
        off = np.eye(6) - projection(a[-1])
        obj = projection(polar(off @ q))
        f = off - obj
        rng = np.random.default_rng(s + 800)
        masks = {}
        for case in ["sym", "asym", "shift"]:
            d, j, l, h, t, r = law(case)
            # Observable moment pilot in simulator coordinates. Use a random history basis.
            x = rng.normal(size=(65536, 6))
            z = rng.normal(size=(len(x), len(h)))
            u = rng.normal(size=(len(x), 2))
            y = (
                x @ A
                + u @ (d - p * V.T).T
                + (np.square(x @ (U - V).T).sum(1, keepdims=True) < -4 * np.log(0.95))
                * u
                @ V
                + z @ t.T
                + rng.normal(size=x.shape) @ r.T
            )
            rot = np.linalg.qr(rng.normal(size=h.shape))[0]
            hist = (x @ j + z @ h.T) @ rot
            je = x.T @ hist / len(x)
            le = y.T @ hist / len(x)
            m, _ = proposals(je, le, projection(a[-1]), f, obj, 0)
            sp = m["spectral"]
            if case == "sym":
                mm = sp
            else:
                # Estimate effective response along the two command axes. Known drift and p.
                response = y.T @ u / len(x)
                comp = polar(f @ response)
                b = np.diag(comp.T @ response) ** 2
                need = np.array([margin(np.clip(x, 0.36, 0.43)) for x in b]) / (
                    beta * gain
                )
                alloc, _ = solution(need)
                basis = polar(je.T @ comp)
                mm = (basis * alloc) @ basis.T
                for j0 in [je, le]:
                    w = j0.T @ obj
                    mm *= min(
                        1,
                        0.1 * np.linalg.norm(w) / max(1.0e-14, np.linalg.norm(mm @ w)),
                    )
            for name, mask in [("spectral", sp), ("CPA", mm), ("previous", m["raw"])]:
                masks[case + name] = rot @ mask @ rot.T
                selector.append(
                    dict(
                        seed=s,
                        case=case,
                        method=name,
                        trace=np.trace(mask),
                        leakage=max(
                            np.linalg.norm(mask @ b.T @ obj) / np.linalg.norm(b.T @ obj)
                            for b in (je, le)
                        ),
                    )
                )
        np.savez(E / "cal" / f"{s}.npz", arms=a, rel=q, direct=v, **masks)
    pd.DataFrame(rows).to_csv(E / "identification.csv", index=False)
    pd.DataFrame(selector).to_csv(E / "selector.csv", index=False)


if __name__ == "__main__":
    run()
