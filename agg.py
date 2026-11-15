"""Seed-averaged summary of a sweep file: python agg.py file.jsonl [response]"""
import json, sys, collections, numpy as np
resp = sys.argv[2] if len(sys.argv) > 2 else "rect"
g = collections.defaultdict(list)
for l in open(sys.argv[1]):
    r = json.loads(l)
    if r.get("response") != resp or r.get("no_fb_mode") != "remove":
        continue
    p = {k: v for k, v in r["params"].items() if k not in ("seed", "n_train")}
    g[json.dumps(p)].append((r["n_fb"], r["n_nofb"], r["opt_len"], r["n_active"], r["score"]))
rows = sorted(g.items(), key=lambda kv: np.nanmean(np.array(kv[1], float)[:, 4]))
print("fb  nofb  opt  L1dims score | params")
for k, v in rows[:25]:
    m = np.nanmean(np.array(v, float), 0)
    print(f"{m[0]:4.1f} {m[1]:4.1f} {m[2]:4.1f} {m[3]:5.1f} {m[4]:5.1f} | {k}")
