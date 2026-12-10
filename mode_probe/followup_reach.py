"""Follow-up B: the reach condition on a second problem with coarse null-space content - a square hole (96 or 160 pixels wide) in the image.
Starts: zeros, and the blurred fill.  Schedules with first noise level from 0.33 to 12.  For each run: the start's error along the worst null direction tried
(the mean of the hole, per colour), the total reach sum_n (injected rms + told level), and the result.  The condition predicts failure whenever error > reach.
48 tuning faces, no band combination.  Run from PnP-CM/."""
exec(open("../mode_probe/abl_common.py").read())
SCH = {"0.33": "0.327,0.132,0.015,0.010", "1": "1.0,0.35,0.08,0.015", "3": "3.0,0.9,0.2,0.02", "6": "6.0,1.8,0.4,0.03", "12": "12.0,3.0,0.5,0.03"}
base = " ".join(t for t in FINAL["inpainting"][1].split() if not t.startswith(("SIGS=", "LINSTART=")))
def go(tag, side, start, sch):
    env = dict(os.environ, DATA=os.path.realpath(GEN), SHARD="128:176", SAMPLE_SEED="1", RESTART="never", NOISE="white", NOLOG="1", MODE="unified", TILT="0.5", OMP_NUM_THREADS="4", FASTFILL="1", NBLUR_SD="1,2,4,8,16,32,64", LINSTART=start)
    env.update(dict(kv.split("=", 1) for kv in (base + " SIGS=" + SCH[sch]).split()))
    return [subprocess.Popen(["bash", f"{L}/gpurun.sh", f"{L}/logs_x/{tag}_128.out", P, f"{L}/unified.py", f"fin_{tag}", "--deg=inpainting", f"--inpainting_mask_path=box{side}_mask.npy"], env=env)]
jobs = [(lambda side=side, st=st, sc=sc: go(f"fb_{side}_{st}_{sc}", side, st, sc)) for side in (96, 160) for st in ("zeros", "nblur") for sc in SCH if not glob.glob(f"{L}/logs_x/fb_{side}_{st}_{sc}_128.out")]
pool(jobs, 20)
# start error along the hole-mean direction, measured on the same images
fs = sorted(glob.glob(f"{GEN}/**/*.png", recursive=True))[128:176]; X = torch.stack([torch.from_numpy(np.asarray(Image.open(f).convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1) for f in fs]).cuda() * 2 - 1
def fill(Xm, M):
    out = Xm.clone(); need = 1 - M
    for sd in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
        k = torch.arange(-int(4 * sd), int(4 * sd) + 1, device=Xm.device).float(); g1 = torch.exp(-0.5 * (k / sd) ** 2); g1 = g1 / g1.sum()
        bl = lambda t: torch.nn.functional.conv2d(torch.nn.functional.conv2d(t, g1.view(1, 1, 1, -1).expand(t.shape[1], 1, 1, -1), padding=(0, len(g1) // 2), groups=t.shape[1]), g1.view(1, 1, -1, 1).expand(t.shape[1], 1, -1, 1), padding=(len(g1) // 2, 0), groups=t.shape[1])
        num = bl(Xm * M); den = bl(M.expand_as(Xm)[:, :1]); ok = (den > 0.05) & (need > 0); out = torch.where(ok, num / den.clamp(min=1e-6), out); need = need * (~ok).float()
    return out
n = 256; f = torch.fft.fftfreq(n) * n; w = ((f[:, None] ** 2 + f[None, :] ** 2).sqrt().clamp(min=0.5) ** 0.5); w0 = float((w / w.mean()).min()) ** 0.5       # injected rms factor at the lowest frequencies under the tilt
print("| Hole | Start | Error of the start along the hole mean (rms) | First noise level: 0.33 | 1 | 3 | 6 | 12 |\n|---|---|---|---|---|---|---|---|", flush=True)
print("| | | total reach of the schedule -> | " + " | ".join(f"{sum(float(v) * (w0 + 1.2) for v in SCH[sc].split(',')):.1f}" for sc in SCH) + " |", flush=True)
for side in (96, 160):
    a = (256 - side) // 2; M = torch.ones(1, 1, 256, 256, device="cuda"); M[..., a:a + side, a:a + side] = 0; d = (1 - M) / (1 - M).pow(2).sum().sqrt()          # unit vector: the mean of the hole
    for st in ("zeros", "nblur"):
        x0 = torch.zeros_like(X) if st == "zeros" else fill(X * M, M); err = float((((x0 - X) * d).sum(dim=(2, 3))).pow(2).mean().sqrt()); row = []
        for sc in SCH:
            try: ll = open(f"{L}/logs_x/fb_{side}_{st}_{sc}_128.out").read().split("\n"); row.append(f"{float([l for l in ll if 'Total Average PSNR' in l][-1].split()[-1]):.2f}")
            except Exception: row.append("failed")
        print(f"| {side} px | {'zeros' if st == 'zeros' else 'blurred fill'} | {err:.1f} | " + " | ".join(row) + " |", flush=True)
os.system(f"rm -rf {L}/exp_fin_fb_*")
