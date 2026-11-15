"""Print the best rows of a sweep result file: python show.py out.jsonl [n] [filter-expr]"""
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if "score" in r and r["score"] == r["score"]]
if len(sys.argv) > 3:
    rows = [r for r in rows if eval(sys.argv[3], {}, dict(r, **r["params"]))]
rows.sort(key=lambda r: r["score"])
for r in rows[: int(sys.argv[2]) if len(sys.argv) > 2 else 25]:
    p = {k: v for k, v in r["params"].items() if k != "n_train"}
    print(f"{r['score']:5.1f} {p} {r['response']:8} {r['no_fb_mode']:7} fb={r['n_fb']:2} nofb={r['n_nofb']:2} "
          f"opt={r['opt_len']:.1f} act={r.get('n_active','?')} k1l={r.get('k1lmax',0):.1f} Uh={r['Uh_norm']:.2f} {r['hist_fb']} {r['hist_nofb']}")
