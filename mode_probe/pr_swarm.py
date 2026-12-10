"""Unmasked phase retrieval: swarm of anchors built from the loop's own history, combined per Fourier coefficient by evidence; no extra model calls (run from PnP-CM/).
48 tuning faces, 4 calls, no band combination."""
exec(open("../mode_probe/abl_common.py").read()); RL = os.path.realpath(L); ex = FINAL["pr_unmasked_4"][1]; rc = f" PRD_RCALFILE={RL}/phase_rcal_v5k8.pt"
V = {"final (reference)": ex}
for t in (0.25, 1, 4, 16): V[f"swarm, temperature {t}, last 3 images"] = ex + rc + f" PRD_SWARM={t}"
for m in (1, 2, 6): V[f"swarm, temperature 1, last {m} images"] = ex + rc + f" PRD_SWARM=1 PRD_SWARMM={m}"
V["swarm 1 + calibrated belief x2"] = ex + rc + " PRD_SWARM=1 PRD_RCAL=map PRD_RCALX=2"; V["calibrated belief x2 (reference)"] = ex + rc + " PRD_RCAL=map PRD_RCALX=2"
ps = []
for i, (n, e) in enumerate(V.items()): ps += direct(f"sw{i}", "deblur_nl", e, GEN, ["128:176"])
[p.wait() for p in ps]
for i, n in enumerate(V):
    try: Sx = json.load(open(f"{L}/exp_fin_sw{i}_s128/stats.json")); print(f"SW {n}: {np.mean([s['psnr'] for s in Sx]):.2f} dB (n={len(Sx)})", flush=True)
    except Exception as e:
        ll = open(f"{L}/logs_x/sw{i}_128.out").read().split("\\n"); print("SW", n, "failed:", [l for l in ll if "Error" in l][-1:], flush=True)
os.system(f"rm -rf {L}/exp_fin_sw*_s128")
