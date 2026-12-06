"""How small can the per-task start model be?  (run from PnP-CM/)  For six tasks: U-Nets of four sizes trained on 4000 model samples, and a LINEAR model fitted in closed
form (one complex gain per frequency and colour channel, i.e. a Wiener filter from the first data-step image to the clean image, plus the mean image).
All scored ALONE on the 107 test faces."""
exec(open("../mode_probe/abl_common.py").read())
T = os.environ.get("TASKS", "sr_bicubic inpainting hdr blurclip ct30 mri8").split(); RL = os.path.realpath(L); BK = f"{L}/data_bank8k"
SZ = {"_p": "2,4,8,16", "_n": "4,8,16,32", "_t": "8,16,32,64", "_s": "16,32,64,128", "_m": "32,64,128,256"}
jobs = [(lambda t=t: direct(f"dmp_{t}", FINAL[t][0], FINAL[t][1] + f" STARTX=dump DUMPDIR={RL}/dump_tr_{t}", BK, [f"{a}:{a + 500}" for a in range(0, 4000, 500)])) for t in T if len(glob.glob(f"{L}/dump_tr_{t}/*.pt")) < 4000]
pool(jobs, 24); os.system(f"rm -rf {L}/exp_fin_dmp_*")
jobs = [(lambda t=t, sf=sf, ch=ch: [subprocess.Popen(["bash", f"{L}/gpurun.sh", f"{L}/logs_x/sttrain_{t}{sf}.out", P, f"{L}/start_train.py", t], env=dict(os.environ, MINFREE="10000", CH=ch, SFX=sf, EP="12"))]) for t in T for sf, ch in SZ.items() if not os.path.exists(f"{L}/startnet_{t}{sf}.json")]
pool(jobs, 14)
import lpips; lp = lpips.LPIPS(net="vgg", verbose=False).cuda(); ps = lambda a, b: 10 * torch.log10(1 / (((a - b) / 2) ** 2).mean(dim=(1, 2, 3)))
def load(d):
    D = []
    for f in sorted(glob.glob(f"{L}/{d}/*.pt")):
        try: D.append(torch.load(f))
        except Exception: pass
    return (torch.stack([x["z"] for x in D]).float() - 127.5) / 85, torch.stack([x["gt"] for x in D]).float() / 127.5 - 1
print("| Task | Ours, no trained model | Linear filter (closed form) | U-Net 0.04M | 0.16M | 0.64M | 2.6M | 10M | 23M (ablation) |\n|---|---|---|---|---|---|---|---|---|", flush=True)
OURS = {"sr_bicubic": "28.28/0.297", "inpainting": "29.98/0.205", "hdr": "26.42/0.268", "blurclip": "24.67/0.387", "ct30": "30.03/0.223", "mri8": "27.89/0.293"}
for t in T:
    Z, G = load(f"dump_tr_{t}"); Z, G = Z.cuda(), G.cuda(); mz, mg = Z.mean(0, keepdim=True), G.mean(0, keepdim=True); num = 0; den = 0
    for i in range(0, len(Z), 250): Fz = torch.fft.fft2(Z[i:i + 250] - mz); Fg = torch.fft.fft2(G[i:i + 250] - mg); num = num + (Fz.conj() * Fg).sum(0); den = den + (Fz.abs() ** 2).sum(0)
    Wf = num / (den + 1e-3 * den.mean()); zt, gt = load(f"dump_te_{t}"); zt, gt = zt.cuda(), gt.cuda(); o = (torch.fft.ifft2(torch.fft.fft2(zt - mz) * Wf).real + mg).clamp(-1, 1)
    with torch.no_grad(): lin = f"{float(ps(o, gt).mean()):.2f}/{float(torch.cat([lp(o[i:i + 16], gt[i:i + 16]).flatten() for i in range(0, len(o), 16)]).mean()):.3f}"
    row = []
    for sf in list(SZ) + [""]:
        try: R = json.load(open(f"{L}/startnet_{t}{sf}.json")); row.append(f"{R['test']['net_psnr']:.2f}/{R['test']['net_lpips']:.3f}")
        except Exception: row.append("missing")
    print(f"| {t} | {OURS.get(t, '')} | {lin} | " + " | ".join(row) + " |", flush=True); del Z, G
for t in T: os.system(f"rm -rf {L}/dump_tr_{t}")
