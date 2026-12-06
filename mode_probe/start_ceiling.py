"""Does a better start image help the other tasks?  For every task: the final configuration (no band combination) from its usual start and from the TRUE image as the
start (diagnostic upper bound), 48 tuning faces, 4 calls.  Run from PnP-CM/."""
exec(open("../mode_probe/abl_common.py").read())
T = ["sr_bicubic", "deblur_gauss", "inpainting", "jpeg", "deblur_nl", "hdr", "quant", "onebit", "gamma", "blurq", "blurclip", "ct60", "ct30", "ctnl60", "ctnl30", "mri4", "mri8", "prmask", "cdp2"]
jobs = []
for t in T:
    deg, ex = FINAL[t][0], FINAL[t][1]
    jobs.append(lambda t=t, deg=deg, ex=ex: direct(f"sc_{t}_n", deg, ex, GEN, ["128:176"])); jobs.append(lambda t=t, deg=deg, ex=ex: direct(f"sc_{t}_t", deg, ex + " STARTX=truth", GEN, ["128:176"]))
pool(jobs, 10)
print("| Task | Usual start | True image as the start | Difference |\n|---|---|---|---|")
for t in T:
    r = []
    for v in "nt":
        try: S = json.load(open(f"{L}/exp_fin_sc_{t}_{v}_s128/stats.json")); r.append(float(np.mean([s["psnr"] for s in S])))
        except Exception: r.append(float("nan"))
    print(f"| {t} | {r[0]:.2f} | {r[1]:.2f} | {r[1] - r[0]:+.2f} |", flush=True)
