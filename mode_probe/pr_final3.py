"""Unmasked phase retrieval, final configuration (predictor + 200 plain passes + 10-pass phase search in the data step), THREE measurement-noise draws on the test set.
Run from PnP-CM/:  pr_final3.py faces | bed.   Combination weights: those fitted in pr_er5.py / pr_er_bed5.py on generated images."""
import os, sys
W = sys.argv[1]; ONE = len(sys.argv) > 2 and sys.argv[2] == "one"; INN = "" if ONE else " PRD_INNER=10"; FT = "f1" if ONE else "f3"
if W == "bed": os.environ.update(DSET="bedroom", MEANFACE="mean_bed_gen.pt", CALDATA="../mode_probe/data_bedgen")
exec(open("../mode_probe/abl_common.py").read())
if W == "bed":
    exec(open("../mode_probe/bedpr_cfg.py").read()); J = {t: (c, int(n), d) for t, k, c, n, d in JOBS}
    tv0 = lambda c: " ".join(t for t in c.split() if not t.startswith("PRD_TV=") and not t.startswith("PRD_NET=")) + " PRD_TV=0 PRD_CLASSIC=er PRD_CLN=200 PRD_NET=v3k8" + INN
    V = {4: (tv0(J["bedprD4"][0]), "pb3T0_zband8_prb30.pt" if ONE else "pb5T0_zband8_prb50.pt"), 8: (tv0(J["bedprD8"][0]), "pb3T1_zband8_prb31.pt" if ONE else "pb5T1_zband8_prb51.pt")}; data, shards, n = f"{L}/data_bed", ["0:29", "29:58"], 58
else:
    tv0 = lambda ex: " ".join(t for t in ex.split() if not t.startswith(("PRD_TV=", "PRD_NET="))) + " PRD_TV=0 PRD_CLASSIC=er PRD_CLN=200 PRD_NET=v5k8" + INN
    d4 = FINAL["pr_unmasked_noniter_4"][1]; d8 = " ".join(t for t in d4.split() if not t.startswith(("SIGS=", "SIGPOS=", "SIGTOLD="))) + " SIGS=" + ",".join(f"{v:.4f}" for v in gs(1.0, 8))
    V = {4: (tv0(d4), "p5T0_zband8_pr50.pt" if ONE else "p5T2_zband8_pr52.pt"), 8: (tv0(d8), "p5T1_zband8_pr51.pt" if ONE else "p5T3_zband8_pr53.pt")}; data, shards, n = TEST, ["0:54", "54:107"], 107
jobs = []
for N, (cfg, w) in V.items():
    cfg = " ".join(c for c in cfg.split()[1:]) if cfg.split()[0] == "deblur_nl" else cfg
    for m in (0, 1, 2): jobs.append(lambda N=N, cfg=cfg, w=w, m=m: direct(f"{FT}{W}{N}m{m}", "deblur_nl", cfg + f" MEAS_SEED={m} LLE={os.path.realpath(L)}/lle/{w}", data, shards))
pool(jobs, 6)
print(f"| {W}{' ONE PASS' if ONE else ''}, calls | draw 0 | draw 1 | draw 2 | mean of three draws | time per image |\n|---|---|---|---|---|---|", flush=True)
for N in V:
    R = [score(f"{FT}{W}{N}m{m}", n) for m in (0, 1, 2)]; T = []
    for f in glob.glob(f"{L}/exp_fin_{FT}{W}{N}m*_s*/stats.json"): T += [s_["time_total"] for s_ in json.load(open(f))[2:]]
    print(f"| {N} | " + " | ".join(r[3] for r in R) + f" | {np.mean([r[0] for r in R]):.2f}/{np.mean([r[1] for r in R]):.3f} | {np.median(T):.2f} s |", flush=True)
