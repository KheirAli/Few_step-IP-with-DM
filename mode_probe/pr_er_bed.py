"""LSUN bedroom, unmasked phase retrieval with the new start (predictor, then 200 plain alternating passes).  Full protocol (run from PnP-CM/): schedules as tuned on
generated bedroom images, combination weights refitted on generated bedroom images, 58 test images (one noise draw) and generated images 128:176."""
import os
os.environ.update(DSET="bedroom", MEANFACE="mean_bed_gen.pt", CALDATA="../mode_probe/data_bedgen")
exec(open("../mode_probe/abl_common.py").read()); exec(open("../mode_probe/bedpr_cfg.py").read())
tv0 = lambda c: " ".join(t for t in c.split() if not t.startswith("PRD_TV=")) + " PRD_TV=0 PRD_CLASSIC=er PRD_CLN=200"; J = {t: (c, int(n), d) for t, k, c, n, d in JOBS}
V = {"predictor + 200 plain passes, 4 calls": ("bedprD4", "16.79 (predictor only, 3 draws)"), "predictor + 200 plain passes, 8 calls": ("bedprD8", "16.83"), "predictor in the fit + 200 plain passes, 4 calls": ("bedprN4", "16.85 (with the TV loop)")}
jobs = []
for i, (name, (tag, _)) in enumerate(V.items()):
    c, N, _d = J[tag]
    jobs.append(lambda i=i, c=c, N=N: launch(f"pbeG{i}", f"prbe{i}", tv0(c), nstep=N, test=f"{L}/data_bedgen", sh="128:152 152:176", g0=4 * i))
    jobs.append(lambda i=i, c=c, N=N: launch(f"pbeT{i}", f"prbe{i}", tv0(c), nstep=N, test=f"{L}/data_bed", sh="0:29 29:58", g0=4 * i + 2))
pool(jobs, 6)
print("| Version | Generated bedroom images (48) | Test (58, one noise draw) | Previous test result |\n|---|---|---|---|", flush=True)
for i, (name, (tag, prev)) in enumerate(V.items()): print(f"| {name} | {score(f'pbeG{i}test_zband8_prbe{i}_deblur_nl', 48)[3]} | {score(f'pbeT{i}test_zband8_prbe{i}_deblur_nl', 58)[3]} | {prev} |", flush=True)
