import json, sys
print("paper: a=[.76,.11,.91,.19] sup 85 orth +19 | b=[1.15,1.03,1.36,.01] pop +18 hom -10 | c +93.5")
for l in open(sys.argv[1]):
    d = json.loads(l)
    if "error" in d: print(d["spec"], "ERROR", d["error"][-200:]); continue
    print("==", d["spec"], "rel_td", d["rel_td"], "uh %.2f" % d["uh"])
    for k, v in d.items():
        if not isinstance(v, dict): continue
        if "b" in v:
            print(f"  {k:12s} a={v['a']} sup {v['a_sup']:6.1f} orth {v['a_orth']:+6.1f} (pop {v['a_sup_pop']:5.1f}/{v['a_orth_pop']:+5.1f}) | b={v['b']} pop {v['b_pop']:+6.1f} hom {v['b_hom']:+6.1f} | c={v['c']} {v['c_diff']:+6.1f}")
        else:
            a = v["a"]; print(f"  {k:12s} a={a} r={v['r']} sup {100*(1-a[1]/a[0]):6.1f} orth {100*(a[2]/a[0]-1):+6.1f}")
