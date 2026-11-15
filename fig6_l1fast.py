"""Fast batched level-1 trainer for the Fig 2d basis (diagnostic for RF localization).
Same objective/dynamics as Fig6Net.learn_l1 but on batches of independent 8x8 patches.
usage: python fig6_l1fast.py name key=value ...   -> sweeps/l1/<name>.npz + prints metrics
"""
import rb99  # noqa
import sys, os, json, time
import numpy as np
import scipy.io as sio

P = dict(n1=32, alpha=0.044, sigma2=1.0, var_goal=1.0, scale=1.0, batch=100, n_batch=4000, k2=1.0, k2_tau=0.0,
         n_iter=200, lam=0.0, gain_exp=0.02, var_eta=0.01, seed=0, tanh=1, init_gain=0.0, patch=8, dc=0, floor=0)


def metrics(U, patch=8):
    W = U.T.reshape(-1, patch, patch)
    out = []
    for w in W:
        p = w ** 2 / np.sum(w ** 2)
        pr = 1.0 / np.sum(p ** 2) / patch ** 2                      # participation ratio (1 = fills patch)
        F = np.abs(np.fft.fft2(w)) ** 2
        F[0, 0] = 0
        fy = np.fft.fftfreq(patch)[:, None]; fx = np.fft.fftfreq(patch)[None, :]
        f = np.sqrt(fx ** 2 + fy ** 2)
        fpk = float(np.sum(F * f) / np.sum(F))
        fpr = 1.0 / np.sum((F / F.sum()) ** 2) / 2                  # spectral participation (symmetric pairs)
        out.append((pr, fpk, fpr))
    return np.array(out)


def run(name, **kw):
    p = dict(P); p.update(kw)
    rng = np.random.default_rng(p["seed"])
    arr = np.asarray(sio.loadmat("data/IMAGES.mat")["IMAGES"], np.float64) * p["scale"]
    n_in = p["patch"] ** 2
    n1 = p["n1"]
    g0 = p["init_gain"] or np.sqrt(n_in * arr.var() / (n1 * p["var_goal"]))
    U = rng.normal(0, 1, (n_in, n1)); U = g0 * U / np.linalg.norm(U, axis=0)
    gain = np.full(n1, g0); svar = np.full(n1, p["var_goal"])
    f = np.tanh if p["tanh"] else (lambda x: x)
    t0 = time.time()
    B = p["batch"]
    for t in range(p["n_batch"]):
        k2 = p["k2"] / (1 + t / p["k2_tau"]) if p["k2_tau"] else p["k2"]
        im = rng.integers(arr.shape[2], size=B)
        y = rng.integers(4, arr.shape[0] - p["patch"] - 4, size=B); x = rng.integers(4, arr.shape[1] - p["patch"] - 4, size=B)
        I = np.stack([arr[y[i]:y[i] + p["patch"], x[i]:x[i] + p["patch"], im[i]].ravel() for i in range(B)], axis=1)
        if p["dc"]:
            I = I - I.mean(axis=0)
        L = np.linalg.eigvalsh(U.T @ U).max() / p["sigma2"] + p["alpha"]
        eta = min(0.5, 1.0 / L)
        r = np.zeros((n1, B))
        for _ in range(p["n_iter"]):
            fx = f(U @ r)
            g = (1 - fx * fx) * (I - fx) if p["tanh"] else (I - fx)
            r = r + eta * (U.T @ g / p["sigma2"] - p["alpha"] * r / (1 + r * r))
        fx = f(U @ r)
        g = (1 - fx * fx) * (I - fx) if p["tanh"] else (I - fx)
        U = U + k2 * (g @ r.T / B / p["sigma2"] - p["lam"] * U)
        svar = (1 - p["var_eta"]) * svar + p["var_eta"] * np.mean(r * r, axis=1)
        gain = np.maximum(gain * (svar / p["var_goal"]) ** p["gain_exp"], np.sqrt(p["alpha"] * p["sigma2"]) if p["floor"] else 1e-3)
        U = U * (gain / np.linalg.norm(U, axis=0))
    m = metrics(U, p["patch"])
    kurt = float(np.mean(np.mean(r ** 4, axis=1) / np.maximum(np.mean(r ** 2, axis=1) ** 2, 1e-12)) - 3)
    rel = float(np.sum((I - fx) ** 2) / np.sum(I ** 2))
    res = dict(name=name, **{k: p[k] for k in kw}, pr_med=float(np.median(m[:, 0])), pr_lt35=int(np.sum(m[:, 0] < 0.35)),
               f_med=float(np.median(m[:, 1])), kurt=kurt, rel_err=rel, active=float(np.mean(np.abs(r) > 0.1 * np.sqrt(p["var_goal"]))),
               var_r=float(np.mean(r ** 2)), gain=[float(gain.min()), float(gain.max())], sec=round(time.time() - t0))
    os.makedirs("sweeps/l1", exist_ok=True)
    np.savez(f"sweeps/l1/{name}.npz", U=U, gain=gain)
    print(json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    kw = {}
    for it in sys.argv[2:]:
        k, v = it.split("=")
        kw[k] = type(P[k])(float(v)) if not isinstance(P[k], str) else v
    run(sys.argv[1], **kw)
