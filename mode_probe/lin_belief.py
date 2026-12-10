"""Calibrated normal belief around the anchor in the exact LINEAR data step (one rho per component, from the anchor's measured error) for the tasks solved through the
operator's decomposition: super-resolution, Gaussian deblur, inpainting.  Calibration on tuning faces 0:128, test on 128:176 (no band combination).  Run from PnP-CM/."""
exec(open("../mode_probe/abl_common.py").read()); RL = os.path.realpath(L); T = os.environ.get("TASKS", "sr_bicubic deblur_gauss inpainting").split()
ps = []
for t in T:
    os.system(f"rm -rf {RL}/lrc_{t}"); ps += direct(f"lc_{t}", FINAL[t][0], FINAL[t][1] + f" LINRCAL=cal LINRCALDIR={RL}/lrc_{t}", GEN, ["0:64", "64:128"])
[p.wait() for p in ps]
for t in T:
    S = {}
    for f in glob.glob(f"{RL}/lrc_{t}/*.pt"): S.setdefault(int(f.rsplit("_", 1)[1][:-3]), []).append(torch.load(f))
    R = torch.stack([torch.stack(S[k]).mean(0) for k in sorted(S)]); torch.save(R, f"{L}/lin_rcal_{t}.pt"); os.system(f"rm -rf {RL}/lrc_{t} {L}/exp_fin_lc_{t}_*"); nb = R.shape[1]
    print(f"LB {t}: calibrated error (std) per step at component bins 0, 32, 96, 200 of 256:", [[round(float(R[k][b].sqrt()), 3) for b in (0, nb // 8, 3 * nb // 8, 3 * nb // 4)] for k in range(R.shape[0])], f"| images {len(S[0])} | noise {0.1}", flush=True)
V = {"ref": "", "x0.25": "LINRCALX=0.25", "x0.5": "LINRCALX=0.5", "x1": "LINRCALX=1", "x2": "LINRCALX=2", "x4": "LINRCALX=4", "x8": "LINRCALX=8"}; ps = []
for t in T:
    for k, v in V.items(): ps += direct(f"lb_{t}_{k}", FINAL[t][0], FINAL[t][1] + (f" LINRCAL=use LINRCALFILE={RL}/lin_rcal_{t}.pt {v}" if v else ""), GEN, ["128:176"])
[p.wait() for p in ps]
def lg(tag):
    try: ll = open(f"{L}/logs_x/{tag}_128.out").read().split("\n"); return "%s/%s" % ([l for l in ll if "Total Average PSNR" in l][-1].split()[-1], [l for l in ll if "Total Average LPIPS" in l][-1].split()[-1])
    except Exception: return "failed"
print("| Task | Scalar rho (current) | " + " | ".join(f"belief {k}" for k in list(V)[1:]) + " |\n|" + "---|" * (len(V) + 1), flush=True)
for t in T: print(f"| {t} | " + " | ".join(lg(f"lb_{t}_{k}") for k in V) + " |", flush=True)
os.system(f"rm -rf {L}/exp_fin_lb_*")
