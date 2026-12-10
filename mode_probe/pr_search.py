"""Unmasked phase retrieval: SEARCH over other probable solutions around the start, instead of trusting one (run from PnP-CM/).
Candidates = the start with its Fourier phases randomly perturbed in the band where they are uncertain (4-32 cycles), each refined by plain passes (FFTs only, one batch);
the candidate that fits the measured magnitudes best is kept.  No model calls.  Reports, on 48 tuning faces, the start quality: base | chosen by magnitude fit |
best by the truth (upper bound of any selection rule) | average of the 4 best fits."""
exec(open("../mode_probe/abl_common.py").read()); import sys; sys.path.insert(0, os.getcwd()); import functions.fft_util as FU
RL = os.path.realpath(L); wc = f"{RL}/w0c_v5"; dev = "cuda"
if len(glob.glob(f"{wc}/*.pt")) < 48:
    os.makedirs(wc, exist_ok=True); ps = direct("srch_w0", "deblur_nl", FINAL["pr_unmasked_4"][1] + f" PRD_W0CACHE={wc}", GEN, ["128:176"]); [p.wait() for p in ps]; os.system(f"rm -rf {L}/exp_fin_srch_w0_*")
fs = sorted(glob.glob(f"{GEN}/**/*.png", recursive=True)); ld = lambda f: torch.from_numpy(np.asarray(Image.open(f).convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1).to(dev)
pad = lambda x: torch.nn.functional.pad(x, (64, 64, 64, 64)); ii = torch.arange(384, device=dev).float() - 192; rad = (ii[:, None] ** 2 + ii[None, :] ** 2).sqrt()
S = torch.zeros(384, 384, dtype=torch.bool, device=dev); S[64:320, 64:320] = True; ps_ = lambda a, b: 10 * torch.log10(1 / ((a - b) ** 2).mean(dim=(-3, -2, -1)))
def er(g, amp, n):
    for _ in range(n): G = FU.fft2_m(g); g = torch.where(S, FU.ifft2_m(amp * G / (G.abs() + 1e-8)).real.clamp(0, 1), torch.zeros_like(g))
    return g
K = int(os.environ.get("K", "64")); NER = int(os.environ.get("NER", "150")); gen = torch.Generator(device=dev).manual_seed(0); lowm = (rad < 64).float()
CFG = [(lo, hi, sg) for (lo, hi) in ((4, 32), (2, 16), (8, 48)) for sg in (0.3, 0.7, 1.2)]; R = {c: {k: [] for k in ("base", "sel", "sel_low", "orc", "top4", "corr")} for c in CFG}
files = sorted(glob.glob(f"{wc}/*.pt")); nimg = 0
for f in files:
    k = int(re.findall(r"w0_(\d+)_", f)[0]); x = ld(fs[k + 1 - 0]) if False else None
    w0 = (torch.load(f, map_location=dev)["w0"].float()[0] * 0.5 + 0.5).clamp(0, 1)
    # the cache is keyed by the sampler's image counter; find the matching truth among the neighbours (off-by-one seen before)
    cand = [ld(fs[j]) for j in (k, k + 1) if j < len(fs)]; x = max(cand, key=lambda c: float(ps_(w0, c))); nimg += 1
    amp = (FU.fft2_m(pad(x[None])).abs() + 0.05 * torch.randn(1, 3, 384, 384, device=dev, generator=gen)).clamp(min=0); G0 = FU.fft2_m(pad(w0[None]))
    for (lo, hi, sg) in CFG:
        band = ((rad >= lo) & (rad < hi)).float(); dphi = sg * torch.randn(K, 3, 384, 384, device=dev, generator=gen) * band; dphi[0] = 0                    # candidate 0 = the start itself
        g = FU.ifft2_m(amp * (G0 / (G0.abs() + 1e-8)) * torch.exp(1j * dphi)).real; g = torch.where(S, g.clamp(0, 1), torch.zeros_like(g)); g = er(g, amp, NER)
        Gg = FU.fft2_m(g).abs(); res = ((Gg - amp) ** 2).mean(dim=(1, 2, 3)); resl = (((Gg - amp) ** 2) * lowm).mean(dim=(1, 2, 3)); im = g[..., 64:320, 64:320]; p = ps_(im, x[None])
        r = R[(lo, hi, sg)]; r["base"].append(float(p[0])); r["sel"].append(float(p[res.argmin()])); r["sel_low"].append(float(p[resl.argmin()])); r["orc"].append(float(p.max()))
        r["top4"].append(float(ps_(im[torch.argsort(resl)[:4]].mean(0), x))); r["corr"].append(float(np.corrcoef(resl.cpu().numpy(), p.cpu().numpy())[0, 1]))
print(f"SRCH images {nimg}, {K} candidates each, {NER} plain passes; start quality in dB", flush=True)
for c in CFG:
    r = R[c]; print(f"SRCH band {c[0]}-{c[1]} cycles, phase noise {c[2]} rad: base {np.mean(r['base']):.2f} | chosen by magnitude fit {np.mean(r['sel']):.2f} | by low-frequency fit {np.mean(r['sel_low']):.2f} | best by truth {np.mean(r['orc']):.2f} | mean of 4 best fits {np.mean(r['top4']):.2f} | corr(fit, quality) {np.mean(r['corr']):+.2f}", flush=True)
