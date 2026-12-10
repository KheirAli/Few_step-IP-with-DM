"""Unmasked phase retrieval with the calibrated-belief data step (PRD_RCAL=map, width factor 2): calibration for the 8-call schedule, then the full protocol
(weights refitted on tuning faces 0:128, 107 test faces, one noise draw) at 4 and 8 calls, with 10 passes and with 1 pass.  Run from PnP-CM/."""
exec(open("../mode_probe/abl_common.py").read()); RL = os.path.realpath(L)
e4 = FINAL["pr_unmasked_4"][1]; e8 = FINAL["pr_unmasked_8"][1]; nin = lambda ex: " ".join(t for t in ex.split() if not t.startswith("PRD_INNER="))
if not os.path.exists(f"{L}/phase_rcal_v5k8_8.pt"):
    cd = f"{RL}/rcal_tmp8"; os.system(f"rm -rf {cd}"); ps = direct("rc_cal8", "deblur_nl", e8 + f" PRD_RCAL=cal PRD_RCALDIR={cd}", GEN, ["0:64", "64:128"]); [p.wait() for p in ps]; S = {}
    for f in glob.glob(f"{cd}/*.pt"): S.setdefault(int(f.rsplit("_", 1)[1][:-3]), []).append(torch.load(f))
    torch.save(torch.stack([torch.stack(S[k]).mean(0) for k in sorted(S)]), f"{L}/phase_rcal_v5k8_8.pt"); os.system(f"rm -rf {cd} {L}/exp_fin_rc_cal8_*")
b4 = f" PRD_RCAL=map PRD_RCALFILE={RL}/phase_rcal_v5k8.pt PRD_RCALX=2"; b8 = f" PRD_RCAL=map PRD_RCALFILE={RL}/phase_rcal_v5k8_8.pt PRD_RCALX=2"
V = {"calibrated belief, 10 passes, 4 calls": (4, e4 + b4, "26.36/0.315"), "calibrated belief, 10 passes, 8 calls": (8, e8 + b8, "27.66/0.274"),
     "calibrated belief, 1 pass, 4 calls": (4, nin(e4) + b4, "26.13/0.319"), "calibrated belief, 1 pass, 8 calls": (8, nin(e8) + b8, "27.14/0.287")}
jobs = [(lambda i=i, N=N, ex=ex: launch(f"pbl{i}", f"pbl{i}", f"deblur_nl {ex}", nstep=N, g0=2 * i)) for i, (n, (N, ex, _)) in enumerate(V.items())]; pool(jobs, 4)
print("| Version | Test (107, one noise draw) | Scalar rho, same passes and calls (one draw) |\n|---|---|---|", flush=True)
for i, (n, (N, ex, prev)) in enumerate(V.items()): print(f"| {n} | {score(f'pbl{i}test_zband8_pbl{i}_deblur_nl', 107)[3]} | {prev} |", flush=True)
