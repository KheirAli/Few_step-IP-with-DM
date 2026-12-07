"""Can the trained start be replaced WITHOUT training?  The trained network outputs (approximately) the posterior mean.  Training-free counterparts, all from the
consistency model itself (run from PnP-CM/; 48 tuning faces, final configurations, no band combination):
  cm-mean alone      : average of K model outputs from the first data-step image (no loop)
  cm-mean as start   : that average replaces the first data-step image, then the usual 4 calls
  average last step  : the usual loop, with K outputs averaged at the LAST step
  average every step : K outputs averaged at every step"""
exec(open("../mode_probe/abl_common.py").read())
T = os.environ.get("TASKS", "sr_bicubic deblur_gauss inpainting jpeg deblur_nl hdr quant onebit gamma blurq blurclip ct60 ct30 ctnl60 ctnl30 mri4 mri8 prmask cdp2").split()
V = {"al4": "STARTX=cmavgonly CMAVG_K=4", "al8h": "STARTX=cmavgonly CMAVG_K=8 CMAVG_F=0.5", "st4": "STARTX=cmavg CMAVG_K=4", "st4h": "STARTX=cmavg CMAVG_K=4 CMAVG_F=0.5", "last4": "ENS=4 ENSSTEPS=3", "last8": "ENS=8 ENSSTEPS=3", "all2": "ENS=2", "all4": "ENS=4"}
jobs = [(lambda t=t, k=k, v=v: direct(f"fp_{t}_{k}", FINAL[t][0], FINAL[t][1] + " " + v, GEN, ["128:176"])) for t in T for k, v in V.items() if not glob.glob(f"{L}/logs_x/fp_{t}_{k}_128.out")]
pool(jobs, 24); os.system(f"rm -rf {L}/exp_fin_fp_*")
def lg(tag):
    try: ll = open(f"{L}/logs_x/{tag}_128.out").read().split("\n"); return float([l for l in ll if "Total Average PSNR" in l][-1].split()[-1]), float([l for l in ll if "Total Average LPIPS" in l][-1].split()[-1])
    except Exception: return float("nan"), float("nan")
print("| Task | Ours (4 calls) | CM mean alone, K=4 (4 calls) | K=8, half noise (8) | CM mean as start + ours (8 calls) | same, half noise (8) | average 4 at last step (7) | average 8 at last step (11) | average 2 every step (8) | average 4 every step (16) |\n|---|---|---|---|---|---|---|---|---|---|", flush=True)
for t in T:
    b = lg(f"sc_{t}_n"); print(f"| {t} | {b[0]:.2f}/{b[1]:.3f} | " + " | ".join("%.2f/%.3f" % lg(f"fp_{t}_{k}") for k in V) + " |", flush=True)
