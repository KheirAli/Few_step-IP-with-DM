"""Statistical view on every nonlinear task (CelebA-HQ; run from PnP-CM/): per-coordinate POSTERIOR MEAN against the nearest-point / minimiser rule, same pipeline.
Where the final method uses the minimiser, the posterior mean is added (belief-width factor chosen on generated images 128:176 among 0.03, 0.1, 0.3, 1);
where the final method uses the posterior mean, the minimiser is run instead.  107 test images once."""
exec(open("../mode_probe/abl_common.py").read())
rm = lambda ex, toks: " ".join(t for t in ex.split() if not any(t.startswith(k + "=") for k in toks))
ADD = {"hdr": "PMPOINT=1 SPLIT_EV={f}", "quant": "PMPOINT=1 SPLIT_EV={f}", "gamma": "PMPOINT=1 SPLIT_EV={f}", "blurclip": "SPLIT_EV={f}", "ctnl30": "SPLIT_EV={f}", "ctnl60": "SPLIT_EV={f}"}
REV = {"onebit": ["OBMEAN"], "jpeg": ["JEV", "JEVS", "JEVFILE"], "blurq": ["SPLIT_EV"]}; FS = ["0.03", "0.1", "0.3", "1"]; jobs = []; g = 0
for name, tpl in ADD.items():
    deg, ex, w, n, key = FINAL[name]
    for f in FS: jobs.append(lambda name=name, deg=deg, ex=ex, key=key, f=f, tpl=tpl, g=g: launch(f"pmG{name}f{f}", key, f"{deg} {ex} {tpl.format(f=f)}", test=GEN, sh="128:152 152:176", g0=g)); g += 2
for name, toks in REV.items():
    deg, ex, w, n, key = FINAL[name]; jobs.append(lambda name=name, deg=deg, ex=ex, key=key, toks=toks, g=g: launch(f"pmR{name}", key, f"{deg} {rm(ex, toks)}", g0=g)); g += 2
pool(jobs, int(os.environ.get("MAXP", "10"))); best = {}
for name in ADD:
    deg, ex, w, n, key = FINAL[name]; R = {f: score(f"pmG{name}f{f}test_zband8_{key}_{deg}") for f in FS}; ok = {f: r[0] for f, r in R.items() if r[2] == 48}; best[name] = max(ok, key=ok.get) if ok else "1"
    print(f"PMSEL {name}: " + " | ".join(f"x{f}: {R[f][3]}" for f in FS) + f" || chosen x{best[name]}", flush=True)
subprocess.run(f"rm -rf {L}/exp_fin_pmG*", shell=True)
pool([lambda name=name, i=i: launch(f"pmT{name}", FINAL[name][4], f"{FINAL[name][0]} {FINAL[name][1]} {ADD[name].format(f=best[name])}", g0=2 * i) for i, name in enumerate(ADD)], 10)
FULL = {"hdr": "26.42/0.268", "quant": "31.33/0.177", "gamma": "33.22/0.147", "blurclip": "24.67/0.387", "ctnl30": "27.47/0.292", "ctnl60": "28.73/0.254", "onebit": "29.56/0.227", "jpeg": "27.38/0.324", "blurq": "26.90/0.349"}
print("| Task | Minimiser / nearest point | Posterior mean | Final method uses |\n|---|---|---|---|", flush=True)
for name in ADD: deg, ex, w, n, key = FINAL[name]; print(f"| {name} | {FULL[name]} | {score(f'pmT{name}test_zband8_{key}_{deg}', 107)[3]} (width x{best[name]}) | minimiser |", flush=True)
for name in REV: deg, ex, w, n, key = FINAL[name]; print(f"| {name} | {score(f'pmR{name}test_zband8_{key}_{deg}', 107)[3]} | {FULL[name]} | posterior mean |", flush=True)
