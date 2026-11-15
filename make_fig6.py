"""Fig 2d and Fig 6a/b/c for trained Fig 6 networks, plus a model-vs-paper table over seeds.

usage: python make_fig6.py [run dirs ...] [--out runs/fig6_summary]
       (default: every runs/fig6_s* directory)

Neuron-selection rule (one rule for every panel): in each network, the error-detecting neuron of the central
level-1 module with the largest response to the panel's centre-only stimulus (centre grating / single bar /
centre random texture), each neuron being probed with its own optimal stimulus parameters.
Population statistics use all "responsive" neurons: centre response >= 50% of the module's maximum.
"""
import rb99  # noqa: F401
import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rb99.fig6_model import Fig6Config, Fig6Net, Fig6Images
from rb99 import fig6_experiments as X

RESPONSIVE = 0.5


def tile(U, ncol=16):
    n = U.shape[1]
    p = int(np.sqrt(U.shape[0]))
    nrow = int(np.ceil(n / ncol))
    out = np.full((nrow * (p + 1) - 1, ncol * (p + 1) - 1), np.nan)
    for k in range(n):
        v = U[:, k] / (np.abs(U[:, k]).max() + 1e-12)
        i, j = divmod(k, ncol)
        out[i * (p + 1): i * (p + 1) + p, j * (p + 1): j * (p + 1) + p] = v.reshape(p, p)
    return out


def rf_stats(U):
    """Localisation: participation ratio of squared weights (pixels carrying the RF, of 64).
    Orientation: fraction of 2-D spectral power within +-22.5 deg of the dominant orientation."""
    p = int(np.sqrt(U.shape[0]))
    w2 = U ** 2
    pr = w2.sum(0) ** 2 / (w2 ** 2).sum(0)
    fy, fx = np.meshgrid(np.fft.fftfreq(p), np.fft.fftfreq(p), indexing="ij")
    ang = np.mod(np.arctan2(fy, fx), np.pi)
    nz = (fx ** 2 + fy ** 2) > 0
    conc = []
    for k in range(U.shape[1]):
        P = np.abs(np.fft.fft2(U[:, k].reshape(p, p))) ** 2
        best = 0
        for a in np.linspace(0, np.pi, 16, endpoint=False):
            d = np.abs(np.mod(ang - a + np.pi / 2, np.pi) - np.pi / 2)
            best = max(best, P[nz & (d <= np.pi / 8)].sum() / P[nz].sum())
        conc.append(best)
    return pr, np.array(conc)


def evaluate(run):
    cfg = Fig6Config.from_json(os.path.join(run, "config.json"))
    ims = Fig6Images(cfg)
    net = Fig6Net(cfg).load(os.path.join(run, "model.npz"))
    ga = X.gratings(net, ims, cfg)
    ga_nofb = X.gratings(net, ims, cfg, feedback=False)
    bt = X.bar_textures(net, ims, cfg)
    rt = X.random_textures(net, ims, cfg)
    pr, conc = rf_stats(net.U)
    fig, ax = plt.subplots(figsize=(12, 1.8))
    ax.imshow(tile(net.U), cmap="gray"); ax.axis("off")
    ax.set_title(f"Level 1 (sparse prior, tanh): all 32 basis vectors, seed {cfg.seed}")
    fig.savefig(os.path.join(run, "fig2d_rfs.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
    res = dict(run=run, seed=cfg.seed, ga=ga, ga_nofb=ga_nofb, bt=bt, rt=rt, rf_pr=pr, rf_conc=conc,
               eta=[net.eta(1), net.eta(2)])
    np.save(os.path.join(run, "fig6_eval.npy"), res, allow_pickle=True)
    return res


def stat(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(mean=None, min=None, max=None, n=0)
    return dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()), n=int(len(v)))


def summarise(results):
    tab = dict(selected={}, population={}, raw={}, per_seed=[])
    sel_vals = {k: [] for k in ("a", "a_nofb", "b", "c_t")}
    metric_keys = ("a_suppression_pct", "a_orth_enh_pct", "a_surround_rel", "b_popout_vs_single_pct",
                   "b_hom_vs_single_pct", "b_surround_rel", "c_tonic_diff_pct")
    bool_keys = ("a_order", "a_iso_lt_c", "a_orth_gt_c", "a_sur_lt_c", "b_popout_largest", "b_order",
                 "c_oc_gt_hom")
    sel = {k: [] for k in metric_keys + bool_keys}
    pop = {k: [] for k in metric_keys + bool_keys}
    nofb_sup = []
    for R in results:
        ga, bt, rt = R["ga"], R["bt"], R["rt"]
        m = X.panel_metrics(ga, bt, rt)
        pick = dict(a=int(np.argmax(ga["centre"])), b=int(np.argmax(bt["single"])), c=int(np.argmax(rt["centre"])))
        resp = dict(a=ga["centre"] >= RESPONSIVE * ga["centre"].max(),
                    b=bt["single"] >= RESPONSIVE * bt["single"].max(),
                    c=rt["centre"] >= RESPONSIVE * rt["centre"].max())
        row = dict(seed=R["seed"], picks=pick, n_responsive={k: int(v.sum()) for k, v in resp.items()})
        for k in metric_keys + bool_keys:
            panel = k[0]
            sel[k].append(m[k][pick[panel]])
            pop[k].extend(list(m[k][resp[panel]]))
            row[k] = float(m[k][pick[panel]])
        tab["per_seed"].append(row)
        a, b = pick["a"], pick["b"]
        sel_vals["a"].append([ga[k][a] for k in ("centre", "iso", "orth", "surround")])
        sel_vals["a_nofb"].append([R["ga_nofb"][k][a] for k in ("centre", "iso", "orth", "surround")])
        sel_vals["b"].append([bt[k][b] for k in ("single", "homogeneous", "popout", "surround")])
        sel_vals["c_t"].append(np.stack([rt["oc_t"][pick["c"]], rt["homogeneous_t"][pick["c"]]]))
        mn = X.panel_metrics(R["ga_nofb"], bt, rt)
        nofb_sup.append(mn["a_suppression_pct"][a])
    for k in metric_keys:
        tab["selected"][k] = dict(paper=X.PAPER.get(k), **stat(sel[k]))
        tab["population"][k] = dict(paper=X.PAPER.get(k), median=float(np.nanmedian(pop[k])), **stat(pop[k]))
    for k in bool_keys:
        tab["selected"][k] = dict(frac=float(np.mean(sel[k])), n=len(sel[k]))
        tab["population"][k] = dict(frac=float(np.mean(pop[k])), n=len(pop[k]))
    tab["selected"]["a_suppression_pct_without_feedback"] = stat(nofb_sup)
    tab["raw"]["a"] = dict(conds=["centre", "iso", "orth", "surround"], paper=list(X.PAPER["a"].values()),
                           mean=np.mean(sel_vals["a"], 0).tolist(), min=np.min(sel_vals["a"], 0).tolist(),
                           max=np.max(sel_vals["a"], 0).tolist(),
                           mean_without_feedback=np.mean(sel_vals["a_nofb"], 0).tolist())
    tab["raw"]["b"] = dict(conds=["single", "homogeneous", "popout", "surround"], paper=list(X.PAPER["b"].values()),
                           mean=np.mean(sel_vals["b"], 0).tolist(), min=np.min(sel_vals["b"], 0).tolist(),
                           max=np.max(sel_vals["b"], 0).tolist())
    tab["rf"] = dict(participation_ratio_median=float(np.median(np.concatenate([R["rf_pr"] for R in results]))),
                     orientation_concentration_median=float(np.median(np.concatenate([R["rf_conc"] for R in results]))))
    tab["eta"] = [[float(e) for e in R["eta"]] for R in results]
    return tab, sel_vals


def bars(ax, vals, labels, title, paper=None):
    vals = np.asarray(vals)
    x = np.arange(vals.shape[1])
    ax.bar(x, vals.mean(0), color="0.5", width=0.5, label="model mean")
    for v in vals:
        ax.plot(x, v, "k.", ms=5, alpha=0.6)
    if paper is not None:
        ax.plot(x, paper, "r_", ms=22, mew=2, label="paper (read from bars)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_ylabel("Response"); ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)


def figures(results, tab, sel_vals, out):
    os.makedirs(out, exist_ok=True)
    R0 = sorted(results, key=lambda r: r["seed"])[0]
    cfg = Fig6Config.from_json(os.path.join(R0["run"], "config.json"))
    net = Fig6Net(cfg).load(os.path.join(R0["run"], "model.npz"))
    fig, ax = plt.subplots(len(results), 1, figsize=(12, 1.3 * len(results)))
    for a, R in zip(np.atleast_1d(ax), sorted(results, key=lambda r: r["seed"])):
        c = Fig6Config.from_json(os.path.join(R["run"], "config.json"))
        U = Fig6Net(c).load(os.path.join(R["run"], "model.npz")).U
        a.imshow(tile(U, 32), cmap="gray"); a.axis("off"); a.set_title(f"seed {R['seed']}", fontsize=8)
    fig.suptitle("Fig 2d: level-1 basis vectors (8x8), sparse kurtotic prior + tanh")
    fig.savefig(os.path.join(out, "fig2d_rfs.png"), dpi=120, bbox_inches="tight"); plt.close(fig)

    n = len(results)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    bars(ax[0], sel_vals["a"], ["centre", "c+iso surr", "c+orth surr", "surr only"],
         f"Fig 6a gratings, selected neuron, {n} seeds", list(X.PAPER["a"].values()))
    bars(ax[1], sel_vals["a_nofb"], ["centre", "c+iso surr", "c+orth surr", "surr only"],
         "same neuron, feedback removed (error = r)")
    fig.savefig(os.path.join(out, "fig6a.png"), dpi=120, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars(ax, sel_vals["b"], ["single", "homog.", "pop-out", "surr only"],
         f"Fig 6b bar textures, selected neuron, {n} seeds", list(X.PAPER["b"].values()))
    fig.savefig(os.path.join(out, "fig6b.png"), dpi=120, bbox_inches="tight"); plt.close(fig)

    ct = np.array(sel_vals["c_t"])                     # (seeds, 2, T)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    t = np.arange(ct.shape[2])
    for k, (lab, st) in enumerate((("Orientation contrast", "k-"), ("Homogeneous", "k--"))):
        ax[0].plot(t, ct[:, k].mean(0), st, label=lab)
        ax[0].fill_between(t, ct[:, k].min(0), ct[:, k].max(0), color="0.85" if k else "0.7", alpha=0.6)
    ax[0].set_xlabel("Time (number of iterations)"); ax[0].set_ylabel("Response")
    ax[0].set_title(f"Fig 6c, selected neuron, mean & range over {n} seeds", fontsize=9); ax[0].legend(fontsize=8)
    for i in range(ct.shape[0]):
        ax[1].plot(t, ct[i, 0], "k-", lw=0.8); ax[1].plot(t, ct[i, 1], "k--", lw=0.8)
    ax[1].set_title("individual seeds", fontsize=9); ax[1].set_xlabel("Time (number of iterations)")
    fig.savefig(os.path.join(out, "fig6c.png"), dpi=120, bbox_inches="tight"); plt.close(fig)


def fmt(d):
    if d.get("mean") is None:
        return "n/a"
    return f"{d['mean']:+.1f} [{d['min']:+.1f}, {d['max']:+.1f}]"


def print_table(tab):
    print("\nMetric                      paper     selected neuron mean [range over seeds]   population median (n)")
    for k, v in tab["selected"].items():
        if "frac" in v:
            p = tab["population"][k]
            print(f"  {k:26s}            holds in {v['frac']*100:5.1f}% of seeds          {p['frac']*100:5.1f}% of {p['n']} neurons")
        elif k in tab["population"]:
            p = tab["population"][k]
            print(f"  {k:26s} {v['paper']:+7.1f}   {fmt(v):36s} {p['median']:+.1f} ({p['n']})")
        else:
            print(f"  {k:26s}           {fmt(v)}")
    for k in ("a", "b"):
        r = tab["raw"][k]
        print(f"  raw {k}: conds {r['conds']}\n      paper {r['paper']}\n      model mean {np.round(r['mean'], 3).tolist()}"
              f"  min {np.round(r['min'], 3).tolist()}  max {np.round(r['max'], 3).tolist()}")
    print(f"  RF participation ratio (median, of 64 px): {tab['rf']['participation_ratio_median']:.1f}; "
          f"orientation concentration (median): {tab['rf']['orientation_concentration_median']:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", default="runs/fig6_summary")
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    runs = a.runs or sorted(d for d in glob.glob("runs/fig6_s*") if os.path.isdir(d))
    with Pool(min(a.procs, len(runs))) as p:
        results = p.map(evaluate, runs)
    tab, sel_vals = summarise(results)
    figures(results, tab, sel_vals, a.out)
    with open(os.path.join(a.out, "fig6_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(tab, f, indent=1)
    print_table(tab)
    print(f"\nfigures + fig6_numbers.json written to {a.out}")
