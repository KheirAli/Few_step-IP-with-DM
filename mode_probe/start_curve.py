"""START-TRANSFER CURVE for every task (run from PnP-CM/): the solver is started at truth + s x (usual start - truth) for s = 0 .. 1.5 and the final error is recorded.
A flat curve = the start does not matter; a curve that rises with s = the result is limited by the start; a jump = a basin boundary.
For the measurements with a sign or rotation symmetry the solver is also started from the transformed truth (a consistent wrong solution), and the output is compared with both.
48 tuning faces, final configurations, no band combination."""
exec(open("../mode_probe/abl_common.py").read())
T = "sr_bicubic deblur_gauss inpainting jpeg deblur_nl hdr quant onebit gamma blurq blurclip ct60 ct30 ctnl60 ctnl30 mri4 mri8 prmask cdp2 pr_unmasked_4".split(); SS = ["0", "0.25", "0.5", "0.75", "1", "1.5"]
jobs = [(lambda t=t, s_=s_: direct(f"scv_{t}_{s_}", FINAL[t][0], FINAL[t][1] + f" STARTX=mix STARTMIX={s_}", GEN, ["128:176"])) for t in T for s_ in SS if not glob.glob(f"{L}/logs_x/scv_{t}_{s_}_128.out")]
SYM = [("prmask", "neg"), ("pr_unmasked_4", "rot"), ("pr_unmasked_4", "neg"), ("sr_bicubic", "neg"), ("sr_bicubic", "rot"), ("quant", "neg"), ("mri8", "rot"), ("inpainting", "rot")]
jobs += [(lambda t=t, k=k: direct(f"scs_{t}_{k}", FINAL[t][0], FINAL[t][1] + f" STARTX={k}", GEN, ["128:176"])) for t, k in SYM]
pool(jobs, 24)
def raws(tag):
    d = f"{L}/exp_fin_{tag}_s128"; X = {}; G = {}
    for rf in glob.glob(d + "/raw_*.pt"):
        i = int(re.findall(r"raw_(\\d+)\\.pt", rf)[0]); X[i] = torch.load(rf)["x_raw"][0].float().clamp(-1, 1); G[i] = torch.from_numpy(np.asarray(Image.open(glob.glob(f"{d}/image_samples/*/labels/orig_{i}.png")[0]).convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1) * 2 - 1
    return X, G
ps = lambda a, b: float(10 * torch.log10(1 / (((a - b) / 2) ** 2).mean()))
print("| Task | s = 0 (truth) | 0.25 | 0.5 | 0.75 | 1 (usual start) | 1.5 | spread over s (dB) |\n|---|---|---|---|---|---|---|---|", flush=True)
for t in T:
    row = []
    for s_ in SS:
        X, G = raws(f"scv_{t}_{s_}"); row.append(np.mean([ps(X[i], G[i]) for i in X]) if X else float("nan"))
    print(f"| {t} | " + " | ".join(f"{v:.2f}" for v in row) + f" | {np.nanmax(row) - np.nanmin(row):.2f} |", flush=True)
print("\n| Task | Start | PSNR against the truth | PSNR against the transformed truth | Lands on |\n|---|---|---|---|---|", flush=True)
for t, k in SYM:
    X, G = raws(f"scs_{t}_{k}")
    if not X: print(f"| {t} | {k} | missing |", flush=True); continue
    tr = (lambda g: -g) if k == "neg" else (lambda g: torch.flip(g, dims=(1, 2))); a = np.mean([ps(X[i], G[i]) for i in X]); b = np.mean([ps(X[i], tr(G[i])) for i in X])
    print(f"| {t} | {'sign-flipped truth' if k == 'neg' else 'truth rotated by 180 degrees'} | {a:.2f} | {b:.2f} | {'the truth' if a > b + 3 else ('the transformed copy' if b > a + 3 else 'neither clearly')} |", flush=True)
os.system(f"rm -rf {L}/exp_fin_scv_* {L}/exp_fin_scs_*")
