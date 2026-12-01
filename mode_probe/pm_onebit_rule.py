"""The ONE-BIT RULE on the other pointwise tasks (run from PnP-CM/): truncated-Gaussian posterior mean whose width is a fixed fraction (1.0, 0.5, 0.3, 0.2) of each
step's noise level - exactly what the final one-bit step uses - applied to HDR, 3-bit quantisation and tone curve; overall factor 0.5 / 1 / 2 chosen on generated images."""
exec(open("../mode_probe/abl_common.py").read())
T = {"hdr": "EVFIT=1", "quant": "EVFIT=1", "gamma": "PMPOINT=1 SPLIT_EV=1"}; FS = ["0.5", "1", "2"]; jobs = []; g = 0
for t, add in T.items():
    deg, ex, w, n, key = FINAL[t]; jobs.append(lambda t=t, deg=deg, ex=ex, key=key, g=g: launch(f"orG{t}min", key, f"{deg} {ex}", test=GEN, sh="128:152 152:176", g0=g)); g += 2
    for f in FS: jobs.append(lambda t=t, deg=deg, ex=ex, key=key, add=add, f=f, g=g: launch(f"orG{t}f{f}", key, f"{deg} {ex} {add} EVSL=1.0,0.5,0.3,0.2 EVS={f}", test=GEN, sh="128:152 152:176", g0=g)); g += 2
pool(jobs, 12); best = {}
for t in T:
    deg, ex, w, n, key = FINAL[t]; R = {f: score(f"orG{t}f{f}test_zband8_{key}_{deg}") for f in FS}; m = score(f"orG{t}mintest_zband8_{key}_{deg}"); best[t] = max(R, key=lambda f: R[f][0] if R[f][2] == 48 else -1)
    print(f"ORSEL {t} on generated images: minimiser {m[3]} | one-bit rule " + " | ".join(f"x{f}: {R[f][3]}" for f in FS) + f" || best x{best[t]}", flush=True)
subprocess.run(f"rm -rf {L}/exp_fin_orG*", shell=True)
pool([lambda t=t, i=i: launch(f"orT{t}", FINAL[t][4], f"{FINAL[t][0]} {FINAL[t][1]} {T[t]} EVSL=1.0,0.5,0.3,0.2 EVS={best[t]}", g0=2 * i) for i, t in enumerate(T)], 6)
FULL = {"hdr": "26.42/0.268", "quant": "31.33/0.177", "gamma": "33.22/0.147"}
print("| Task | Minimiser (final method) | One-bit rule (fractions of the noise level) | Factor |\n|---|---|---|---|", flush=True)
for t in T: deg, ex, w, n, key = FINAL[t]; print(f"| {t} | {FULL[t]} | {score(f'orT{t}test_zband8_{key}_{deg}', 107)[3]} | x{best[t]} |", flush=True)
