"""Predictor as the start + EIGHT passes of the two pieces per data step, for the two-piece tasks that only had the one-pass predictor result
(nonlinear CT 30 / 60, masked phase retrieval, nonlinear deblur).  Existing predictors, full protocol, 107 CelebA-HQ test faces.  Run from PnP-CM/."""
exec(open("../mode_probe/abl_common.py").read()); RL = os.path.realpath(L)
def scale(ex, f): return " ".join(("SIGS=" + ",".join(f"{float(v) * f:.4f}" for v in tk[5:].split(","))) if tk.startswith("SIGS=") else tk for tk in ex.split())
J = {"ctnl30": ("CTNL_N=8", 1.0, "27.47/0.292", "27.91/0.293"), "ctnl60": ("CTNL_N=8", 1.0, "28.73/0.254", "29.10/0.256"), "prmask": ("PR2_N=8", 1.0, "28.19/0.276", "28.80/0.258"), "deblur_nl": ("MEC_N=8", 0.5, "26.25/0.337", "27.93/0.291")}
ps = []
for i, (t, (add, sc, _, _)) in enumerate(J.items()):
    ex = " ".join(tk for tk in FINAL[t][1].split() if not tk.startswith("CTNL_N=")); ps.append(launch(f"p8{t}", f"p8{t}", f"{FINAL[t][0]} {scale(ex, sc)} {add} STARTX=net NETFILE={RL}/startnet_{t}.pt", nstep=4, g0=2 * i))
[p.wait() for p in ps]
print("| Task | Ours, one pass, no predictor | Predictor + ours, one pass | Predictor + ours, 8 passes |\n|---|---|---|---|", flush=True)
for t, (add, sc, a, b) in J.items(): print(f"| {t} | {a} | {b} | {score(f'p8{t}test_zband8_p8{t}_{FINAL[t][0]}', 107)[3]} |", flush=True)
