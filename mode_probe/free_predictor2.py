"""Averaging K model outputs at the LAST step, on top of the full method (band combination with the final weights): tuning faces 128:176 (run from PnP-CM/)."""
exec(open("../mode_probe/abl_common.py").read())
T = "sr_bicubic deblur_gauss inpainting jpeg deblur_nl hdr quant onebit gamma blurq blurclip ct60 ct30 ctnl60 ctnl30 mri4 mri8 prmask cdp2".split(); RL = os.path.realpath(L)
V = {"b": "", "l2": "ENS=2 ENSSTEPS=3", "l4": "ENS=4 ENSSTEPS=3"}
jobs = [(lambda t=t, k=k, v=v: direct(f"fq_{t}_{k}", FINAL[t][0], FINAL[t][1] + f" LLE={RL}/lle/{FINAL[t][2]} " + v, GEN, ["128:176"])) for t in T for k, v in V.items() if os.path.exists(f"{L}/lle/{FINAL[t][2]}") and not glob.glob(f"{L}/logs_x/fq_{t}_{k}_128.out")]
pool(jobs, 12); os.system(f"rm -rf {L}/exp_fin_fq_*")
def lg(tag):
    try: ll = open(f"{L}/logs_x/{tag}_128.out").read().split("\n"); return "%.2f/%.3f" % (float([l for l in ll if "Total Average PSNR" in l][-1].split()[-1]), float([l for l in ll if "Total Average LPIPS" in l][-1].split()[-1]))
    except Exception: return "missing"
print("| Task | Full method (4 calls) | + average of 2 at the last step (5 calls) | + average of 4 at the last step (7 calls) |\n|---|---|---|---|", flush=True)
for t in T: print(f"| {t} | {lg(f'fq_{t}_b')} | {lg(f'fq_{t}_l2')} | {lg(f'fq_{t}_l4')} |", flush=True)
