"""Posterior mean with the belief width MEASURED ON GENERATED IMAGES (run from PnP-CM/): HDR, 3-bit quantisation, tone curve.
1. Calibration: the final pipeline (minimiser, final combination weights) on generated images 0:64 records the rms error of the anchor at each step
   (HDR: also separately on saturated and unsaturated pixels).
2. Posterior mean with that width x factor (0.35, 0.5, 0.7, 1, 1.4); HDR also with the per-class widths.  Scored on generated images 128:176 next to the minimiser.
3. The best posterior-mean variant of each task on the 107 test images once."""
exec(open("../mode_probe/abl_common.py").read())
T = ["hdr", "quant", "gamma"]; FS = ["0.35", "0.5", "0.7", "1", "1.4"]
for t in T:
    for f in glob.glob(f"{L}/cal/pmc_{t}*.json"): os.remove(f)
pool([lambda t=t: direct(f"pmcC{t}", FINAL[t][0], f"{FINAL[t][1]} CALW=pmc_{t} LLE={os.path.realpath(L + '/lle/' + FINAL[t][2])}", GEN, ["0:64"]) for t in T], 4); subprocess.run(f"rm -rf {L}/exp_fin_pmcC*", shell=True)
for t in T:
    c = json.load(open(f"{L}/cal/pmc_{t}.json")); print(f"PMCAL {t}: rms error of the anchor per step " + " ".join(f"{c[k]['mse'] ** 0.5:.3f}" for k in sorted(c, key=int)) + (" | HDR saturated / unsaturated pixels " + " ".join(f"{(a[0] / max(a[1], 1)) ** 0.5:.3f}/{(a[2] / max(a[3], 1)) ** 0.5:.3f}" for k, a in sorted(json.load(open(f'{L}/cal/pmc_hdr_hdr.json')).items(), key=lambda q: int(q[0]))) if t == "hdr" else ""), flush=True)
V = {"hdr": {f"global x{f}": f"EVFIT=1 CALU=pmc_hdr EVS={f}" for f in FS} | {f"per class x{f}": f"EVFIT=1 CALU=pmc_hdr HDRCLS=1 EVS={f}" for f in FS}, "quant": {f"global x{f}": f"EVFIT=1 CALU=pmc_quant EVS={f}" for f in FS},
     "gamma": {f"global x{f}": f"PMPOINT=1 SPLIT_EV=1 CALU=pmc_gamma EVS={f}" for f in FS}}
jobs = []; g = 0; TAG = {}
for t in T:
    deg, ex, w, n, key = FINAL[t]; jobs.append(lambda t=t, deg=deg, ex=ex, key=key, g=g: launch(f"pmcG{t}min", key, f"{deg} {ex}", test=GEN, sh="128:152 152:176", g0=g)); g += 2
    for i, (name, add) in enumerate(V[t].items()):
        TAG[(t, name)] = f"pmcG{t}v{i}"; jobs.append(lambda t=t, deg=deg, ex=ex, key=key, add=add, tag=TAG[(t, name)], g=g: launch(tag, key, f"{deg} {ex} {add}", test=GEN, sh="128:152 152:176", g0=g)); g += 2
pool(jobs, int(os.environ.get("MAXP", "12"))); best = {}
for t in T:
    deg, ex, w, n, key = FINAL[t]; R = {name: score(f"{TAG[(t, name)]}test_zband8_{key}_{deg}") for name in V[t]}; m = score(f"pmcG{t}mintest_zband8_{key}_{deg}"); ok = {k: r[0] for k, r in R.items() if r[2] == 48}; best[t] = max(ok, key=ok.get)
    print(f"PMCSEL {t}: minimiser {m[3]} | " + " | ".join(f"{k}: {r[3]}" for k, r in R.items()) + f" || best posterior mean: {best[t]}", flush=True)
subprocess.run(f"rm -rf {L}/exp_fin_pmcG*", shell=True)
pool([lambda t=t, i=i: launch(f"pmcT{t}", FINAL[t][4], f"{FINAL[t][0]} {FINAL[t][1]} {V[t][best[t]]}", g0=2 * i) for i, t in enumerate(T)], 6)
FULL = {"hdr": "26.42/0.268", "quant": "31.33/0.177", "gamma": "33.22/0.147"}
print("| Task | Minimiser (final method) | Posterior mean, width from generated images | Variant |\n|---|---|---|---|", flush=True)
for t in T: deg, ex, w, n, key = FINAL[t]; print(f"| {t} | {FULL[t]} | {score(f'pmcT{t}test_zband8_{key}_{deg}', 107)[3]} | {best[t]} |", flush=True)
