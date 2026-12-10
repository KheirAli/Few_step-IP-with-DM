"""Unmasked phase retrieval: a calibrated DISTRIBUTION around the anchor in the data step (run from PnP-CM/).
1. calibrate: with the final configuration, record on tuning faces 0:128 the model's squared error per radial frequency and step (needs the true image; generated faces only)
2. use it on tuning faces 128:176: 'map' = frequency-dependent rho from the calibrated belief; 'box' = measured magnitude clipped to the high-probability interval
No band combination; 4 calls."""
exec(open("../mode_probe/abl_common.py").read()); RL = os.path.realpath(L)
ex = FINAL["pr_unmasked_4"][1]; nin = " ".join(t for t in ex.split() if not t.startswith("PRD_INNER="))
cd = f"{RL}/rcal_tmp"; os.system(f"rm -rf {cd}")
ps = direct("rc_cal", "deblur_nl", ex + f" PRD_RCAL=cal PRD_RCALDIR={cd}", GEN, ["0:64", "64:128"]); [p.wait() for p in ps]
S = {}
for f in glob.glob(f"{cd}/*.pt"): S.setdefault(int(f.rsplit("_", 1)[1][:-3]), []).append(torch.load(f))
R = torch.stack([torch.stack(S[k]).mean(0) for k in sorted(S)]); torch.save(R, f"{L}/phase_rcal_v5k8.pt"); os.system(f"rm -rf {cd} {L}/exp_fin_rc_cal_*")
print("calibrated error (std) per step at radial bins ~2, 8, 30, 120 cycles:", [[round(float(R[k][b].sqrt()), 3) for b in (5, 15, 25, 35)] for k in range(R.shape[0])], "| images per step:", len(S[0]), flush=True)
V = {"final (scalar rho), 10 passes": ex, "final (scalar rho), 1 pass": nin}
for x in (0.25, 0.5, 1, 2, 4): V[f"map x{x}, 10 passes"] = ex + f" PRD_RCAL=map PRD_RCALFILE={RL}/phase_rcal_v5k8.pt PRD_RCALX={x}"
for x in (0.5, 1, 2): V[f"map x{x}, 1 pass"] = nin + f" PRD_RCAL=map PRD_RCALFILE={RL}/phase_rcal_v5k8.pt PRD_RCALX={x}"
for x in (0.5, 1, 2, 3): V[f"box +-{x} s, 10 passes"] = ex + f" PRD_RCAL=box PRD_RCALFILE={RL}/phase_rcal_v5k8.pt PRD_RCALX={x}"
ps = []
for i, (n, e) in enumerate(V.items()): ps += direct(f"rc{i}", "deblur_nl", e, GEN, ["128:176"])
[p.wait() for p in ps]
for i, n in enumerate(V):
    try: Sx = json.load(open(f"{L}/exp_fin_rc{i}_s128/stats.json")); print(f"RC {n}: {np.mean([s['psnr'] for s in Sx]):.2f} dB (n={len(Sx)})", flush=True)
    except Exception as e: print("RC", n, "failed", str(e)[:60], flush=True)
os.system(f"rm -rf {L}/exp_fin_rc*")
