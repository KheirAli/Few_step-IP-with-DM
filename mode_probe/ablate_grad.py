"""Data-step ablation on the FINAL configurations (CelebA-HQ; run from PnP-CM/): the structured (separable) data step is replaced by PnP-CM's gradient solver on the
true operator, everything else unchanged (schedule, tilt, 4 calls, band combination refitted for the arm).  Learning rate (4 values) and iterations (100 / 400)
are chosen on 24 generated images; nonlinear CT also chooses the penalty scale (0.03 or 1).  107 test images once; time per image from the test run (shared GPUs)."""
exec(open("../mode_probe/abl_common.py").read())
rm = lambda ex, toks: " ".join(t for t in ex.split() if not any(t.startswith(k + "=") for k in toks))
RM = {"hdr": [], "quant": [], "onebit": ["OBMEAN"], "gamma": [], "blurclip": [], "blurq": ["SPLIT_EV"], "jpeg": ["JPROJ", "JCOLD", "JEV", "JEVS", "JEVFILE", "JFINAL"], "deblur_nl": ["WARMX", "NLKER", "MEC"],
      "ctnl30": ["CTNL_N", "CTNL_MU", "CTNL_SOLVER", "RHOX"], "cdp2": []}
GR = [(lr, n) for lr in ("0.005", "0.02", "0.05", "0.15") for n in ("100", "400")]; jobs = []; C = {}
for name, toks in RM.items():
    deg, ex, w, n, key = FINAL[name]; base = rm(ex, toks) + " SOLVER=repo"
    for rx in (("0.03", "1") if name == "ctnl30" else ("",)):
        for lr, it in GR:
            tag = f"agG{name}_{lr}_{it}_{rx}"; C[(name, lr, it, rx)] = tag
            jobs.append(lambda tag=tag, deg=deg, base=base, lr=lr, it=it, rx=rx: direct(tag, deg, f"{base} REPO_LR={lr} REPO_N={it}" + (f" RHOX={rx}" if rx else ""), GEN, ["0:24"]))
pool(jobs, int(os.environ.get("MAXP", "16"))); best = {}
for name in RM:
    R = {k[1:]: score(tag)[0:3] for k, tag in C.items() if k[0] == name}; ok = {k: v[0] for k, v in R.items() if v[2] == 24 and v[0] == v[0]}; best[name] = max(ok, key=ok.get) if ok else ("0.05", "100", "")
    print(f"GRADSEL {name}: worst {min(ok.values()):.2f}, best {max(ok.values()):.2f} dB over {len(ok)} settings || chosen lr {best[name][0]}, {best[name][1]} iterations" + (f", penalty x{best[name][2]}" if best[name][2] else ""), flush=True)
subprocess.run(f"rm -rf {L}/exp_fin_agG*", shell=True); jobs = []
for i, (name, toks) in enumerate(RM.items()):
    deg, ex, w, n, key = FINAL[name]; lr, it, rx = best[name]; cfg = f"{deg} {rm(ex, toks)} SOLVER=repo REPO_LR={lr} REPO_N={it}" + (f" RHOX={rx}" if rx else "")
    jobs.append(lambda name=name, key=key, cfg=cfg, i=i: launch(f"agT{name}", key, cfg, g0=2 * i))
pool(jobs, 10)
FULL = {"hdr": ("26.42/0.268", 0.19), "quant": ("31.33/0.177", 0.18), "onebit": ("29.56/0.227", 0.18), "gamma": ("33.22/0.147", 0.20), "blurclip": ("24.67/0.387", 0.20), "blurq": ("26.90/0.349", 0.20), "jpeg": ("27.38/0.324", 0.20),
        "deblur_nl": ("26.25/0.337", 0.20), "ctnl30": ("27.47/0.292", 0.24), "cdp2": ("34.45/0.126", 0.20)}
print("| Task | Structured step (ours) | Gradient solver, tuned | Chosen setting | Gradient-solver time per image (shared GPUs) | Ours, idle GPU |\n|---|---|---|---|---|---|", flush=True)
for name in RM:
    deg, ex, w, n, key = FINAL[name]; T = []
    for f in glob.glob(f"{L}/exp_fin_agT{name}test_zband8_{key}_{deg}_s*/stats.json"): T += [s_["time_total"] for s_ in json.load(open(f))[2:]]
    print(f"| {name} | {FULL[name][0]} | {score(f'agT{name}test_zband8_{key}_{deg}', 107)[3]} | lr {best[name][0]}, {best[name][1]} it" + (f", penalty x{best[name][2]}" if best[name][2] else "") + f" | {np.median(T):.2f} s | {FULL[name][1]:.2f} s |" if T else f"| {name} | {FULL[name][0]} | missing | | | |", flush=True)
