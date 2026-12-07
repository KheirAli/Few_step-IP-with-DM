"""Are the band-combination weights task-specific?  Every task run with (a) its own weights, (b) ONE shared set = the average of all tasks' weights, (c) another
task's weights (super-resolution's), (d) no combination.  48 tuning faces 128:176 (weights were fitted on faces 0:128).  Run from PnP-CM/."""
exec(open("../mode_probe/abl_common.py").read())
T = "sr_bicubic deblur_gauss inpainting jpeg deblur_nl hdr quant onebit gamma blurq blurclip ct60 ct30 ctnl60 ctnl30 mri4 mri8 prmask cdp2".split(); RL = os.path.realpath(L)
D = {t: torch.load(f"{L}/lle/{FINAL[t][2]}", map_location="cpu") for t in T}; sh = {k: dict(D["sr_bicubic"][k]) for k in ("1", "2", "3")}
for k in sh: sh[k]["W"] = torch.stack([D[t][k]["W"] for t in T]).mean(0)
torch.save(sh, f"{L}/lle/shared_mean_zband8.pt")
for k in ("1", "2", "3"):
    W = torch.stack([D[t][k]["W"] for t in T]); print(f"step {k}: spread of the weights across tasks (std / mean absolute value): {float(W.std(0).mean() / W.abs().mean()):.2f}", flush=True)
V = {"own": lambda t: f" LLE={RL}/lle/{FINAL[t][2]}", "mean": lambda t: f" LLE={RL}/lle/shared_mean_zband8.pt", "sr": lambda t: f" LLE={RL}/lle/{FINAL['sr_bicubic'][2]}"}
jobs = [(lambda t=t, k=k, v=v: direct(f"sw_{t}_{k}", FINAL[t][0], FINAL[t][1] + v(t), GEN, ["128:176"])) for t in T for k, v in V.items() if not glob.glob(f"{L}/logs_x/sw_{t}_{k}_128.out")]
pool(jobs, 16); os.system(f"rm -rf {L}/exp_fin_sw_*")
def lg(tag):
    try: ll = open(f"{L}/logs_x/{tag}_128.out").read().split("\n"); return float([l for l in ll if "Total Average PSNR" in l][-1].split()[-1]), float([l for l in ll if "Total Average LPIPS" in l][-1].split()[-1])
    except Exception: return float("nan"), float("nan")
print("| Task | No combination | Own weights | ONE shared set (average of all tasks) | Super-resolution's weights |\n|---|---|---|---|---|", flush=True); G = {k: [] for k in ("own", "mean", "sr")}
for t in T:
    b = lg(f"sc_{t}_n"); r = {k: lg(f"sw_{t}_{k}") for k in V}; [G[k].append(r[k][0] - b[0]) for k in V]
    print(f"| {t} | {b[0]:.2f}/{b[1]:.3f} | " + " | ".join(f"{r[k][0]:.2f}/{r[k][1]:.3f}" for k in V) + " |", flush=True)
print("| mean gain over no combination | - | " + " | ".join(f"{np.nanmean(G[k]):+.2f} dB" for k in V) + " |", flush=True)
