"""One-bit with the SAME rule as tested on HDR / quantisation: truncated-Gaussian posterior mean with the belief width s_t MEASURED on generated images
(rms error of the anchor at step t), times a factor.  The final method instead uses fixed fractions (1.0, 0.5, 0.3, 0.2) of each step's noise level.  Run from PnP-CM/."""
exec(open("../mode_probe/abl_common.py").read())
rm = lambda ex, toks: " ".join(t for t in ex.split() if not any(t.startswith(k + "=") for k in toks)); deg, ex, w, n, key = FINAL["onebit"]; FS = ["0.5", "0.7", "1", "1.4", "2"]
for f in glob.glob(f"{L}/cal/pmc_onebit*.json"): os.remove(f)
[p.wait() for p in direct("pmcConebit", deg, f"{ex} CALW=pmc_onebit LLE={os.path.realpath(L + '/lle/' + w)}", GEN, ["0:64"])]; subprocess.run(f"rm -rf {L}/exp_fin_pmcConebit*", shell=True)
c = json.load(open(f"{L}/cal/pmc_onebit.json")); st = [c[k]["mse"] ** 0.5 for k in sorted(c, key=int)]; sig = [float(v) for v in [t for t in ex.split() if t.startswith("SIGS=")][0][5:].split(",")]
print("OBST measured s_t per step: " + " ".join(f"{v:.3f}" for v in st) + " | widths used by the final method (fraction x noise level): " + " ".join(f"{a * b:.3f}" for a, b in zip((1.0, 0.5, 0.3, 0.2), sig)), flush=True)
base = rm(ex, ["OBMEAN"]); jobs = [lambda g=0: launch("obG_min", key, f"{deg} {ex}", test=GEN, sh="128:152 152:176", g0=0)]
for i, f in enumerate(FS): jobs.append(lambda f=f, i=i: launch(f"obG_{i}", key, f"{deg} {base} OBMEAN=cal CALU=pmc_onebit EVS={f}", test=GEN, sh="128:152 152:176", g0=2 * i + 2))
pool(jobs, 6); R = {f: score(f"obG_{i}test_zband8_{key}_{deg}") for i, f in enumerate(FS)}; m = score(f"obG_mintest_zband8_{key}_{deg}"); b = max(R, key=lambda f: R[f][0] if R[f][2] == 48 else -1)
print(f"OBST generated images: final method {m[3]} | measured s_t " + " | ".join(f"x{f}: {R[f][3]}" for f in FS) + f" || best x{b}", flush=True); subprocess.run(f"rm -rf {L}/exp_fin_obG*", shell=True)
launch("obT", key, f"{deg} {base} OBMEAN=cal CALU=pmc_onebit EVS={b}").wait()
print(f"OBST TEST one-bit, measured s_t x{b}: {score(f'obTtest_zband8_{key}_{deg}', 107)[3]} | final method (fixed fractions) 29.56/0.227", flush=True)
