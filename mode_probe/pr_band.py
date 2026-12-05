"""Unmasked phase retrieval with a COARSE-TO-FINE data step (PRD_BAND=1): at step n the measured magnitudes are imposed only below a frequency cut that grows over the
steps; above it the model's image is kept.  Full protocol: weights refitted on generated images; scored on generated images 128:176 and the 107 test images (one noise draw).
Run from PnP-CM/."""
exec(open("../mode_probe/abl_common.py").read())
sw = lambda ex: " ".join(t for t in ex.split() if not t.startswith("PRD_SOFT=")) + " PRD_SOFT=0 PRD_BAND=1"
d4 = FINAL["pr_unmasked_noniter_4"]; n4 = FINAL["pr_unmasked_4"]; n8 = FINAL["pr_unmasked_8"]; d8 = " ".join(t for t in d4[1].split() if not t.startswith(("SIGS=", "SIGPOS=", "SIGTOLD="))) + " SIGS=" + ",".join(f"{v:.4f}" for v in gs(1.0, 8))
V = {"non-iterative start, 4 calls": (4, d4[1], "23.65"), "non-iterative start, 8 calls": (8, d8, "about 25.0 (3 draws)"), "predictor in the fit, 4 calls": (4, n4[1], "24.59"), "predictor in the fit, 8 calls": (8, n8[1], "25.59")}
jobs = []
for i, (name, (N, ex, _)) in enumerate(V.items()):
    jobs.append(lambda i=i, N=N, ex=ex: launch(f"pbG{i}", f"prb{i}", f"deblur_nl {sw(ex)}", nstep=N, test=GEN, sh="128:152 152:176", g0=4 * i))
    jobs.append(lambda i=i, N=N, ex=ex: launch(f"pbT{i}", f"prb{i}", f"deblur_nl {sw(ex)}", nstep=N, g0=4 * i + 2))
pool(jobs, 8)
print("| Version | Coarse-to-fine: generated images | Coarse-to-fine: test (one noise draw) | Current method: test (one noise draw) |\n|---|---|---|---|", flush=True)
for i, (name, (N, ex, prev)) in enumerate(V.items()): print(f"| {name} | {score(f'pbG{i}test_zband8_prb{i}_deblur_nl', 48)[3]} | {score(f'pbT{i}test_zband8_prb{i}_deblur_nl', 107)[3]} | {prev} |", flush=True)
