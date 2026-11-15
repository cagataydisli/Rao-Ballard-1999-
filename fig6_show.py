"""python fig6_show.py sweep.jsonl  -> one line per (config, centre size)"""
import json, sys
print("paper: a=[.76,.11,.91,.19] sup=85.3 orth=+19.1 | b=[1.15,1.03,1.36,.01] pop=+18.3 hom=-10.4 | c=+93.5")
for l in open(sys.argv[1]):
    r = json.loads(l)
    if "error" in r:
        print(r["ov"], "ERROR", r["error"][:80]); continue
    print(f"## {r['ov']}  seed={r['seed']} |Uh|={r['uh']:.2f}")
    for k in [k for k in r if k[0] == "c" and k[1].isdigit()]:
        d = r[k]
        print(f"   {k:14} a={d['a']} sup={d['a_sup']:6.1f} orth={d['a_orth']:6.1f} (pop {d['a_sup_pop']:5.1f}/{d['a_orth_pop']:5.1f})"
              f" | b={d['b']} pop={d['b_pop']:6.1f} hom={d['b_hom']:6.1f} | c={d['c']} diff={d['c_diff']:6.1f}")
