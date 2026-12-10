"""Follow-up A: is 'a perfect start hurts' a schedule mismatch?  For the tasks whose start-transfer curve peaks away from the truth, the solver is started at the truth
(s = 0) and half-way (s = 0.5) with the schedule scaled by 1, 0.5, 0.25, 0.1.  If the mismatch explanation is right, a gentler schedule makes the true start the best.
48 tuning faces, no band combination.  Run from PnP-CM/."""
exec(open("../mode_probe/abl_common.py").read())
T = "onebit hdr blurclip jpeg sr_bicubic ctnl60 ct30 mri4".split(); SC = ["1", "0.5", "0.25", "0.1"]; ST = ["0", "0.5"]
def scale(ex, f): return " ".join(("SIGS=" + ",".join(f"{float(v) * f:.4f}" for v in tk[5:].split(","))) if tk.startswith("SIGS=") else tk for tk in ex.split())
jobs = [(lambda t=t, s_=s_, c=c: direct(f"fa_{t}_{s_}_{c}", FINAL[t][0], scale(FINAL[t][1], float(c)) + f" STARTX=mix STARTMIX={s_}", GEN, ["128:176"])) for t in T for s_ in ST for c in SC if not glob.glob(f"{L}/logs_x/fa_{t}_{s_}_{c}_128.out")]
pool(jobs, 20); os.system(f"rm -rf {L}/exp_fin_fa_*")
lg = lambda tag: (lambda ll: float([l for l in ll if "Total Average PSNR" in l][-1].split()[-1]) if any("Total Average PSNR" in l for l in ll) else float("nan"))(open(f"{L}/logs_x/{tag}_128.out").read().split("\n")) if os.path.exists(f"{L}/logs_x/{tag}_128.out") else float("nan")
print("| Task | usual start, usual schedule | true start: schedule x1 / x0.5 / x0.25 / x0.1 | half-way start: x1 / x0.5 / x0.25 / x0.1 | best |\n|---|---|---|---|---|", flush=True)
for t in T:
    u = lg(f"scv_{t}_1"); a = [lg(f"fa_{t}_0_{c}") for c in SC]; b = [lg(f"fa_{t}_0.5_{c}") for c in SC]; allv = {"usual": u, **{f"true start x{c}": v for c, v in zip(SC, a)}, **{f"half-way x{c}": v for c, v in zip(SC, b)}}
    print(f"| {t} | {u:.2f} | " + " / ".join(f"{v:.2f}" for v in a) + " | " + " / ".join(f"{v:.2f}" for v in b) + f" | {max(allv, key=lambda k: -1e9 if allv[k] != allv[k] else allv[k])} |", flush=True)
