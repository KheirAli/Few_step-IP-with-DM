"""Unmasked phase retrieval start by LOOK-UP, no training (run from PnP-CM/): a bank of model samples is indexed by its low-frequency log-magnitudes; for a measurement
the nearest bank images give the start phases.  Variants: nearest image; kernel-weighted mean of the K nearest; the K nearest each refined by plain passes, best
magnitude fit kept.  Reports start quality and phase agreement by band on the 48 held-out generated faces, and stores the starts."""
import glob, sys, os, time, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.getcwd()); import functions.fft_util as FU
dev = "cuda"; L = "../mode_probe"; NPART = int(os.environ.get("NPART", "32")); HB = int(os.environ.get("HB", "16")); TAG = os.environ.get("TAG", "a")
pad = lambda x, p: torch.nn.functional.pad(x, (p, p, p, p)); feat = lambda amp: torch.log1p(amp[..., 192 - HB:192 + HB, 192 - HB:192 + HB]).flatten(1)
bf = f"{L}/knn_bank_{NPART}_{HB}.pt"
if not os.path.exists(bf):
    Fs, Is = [], []
    for p in range(NPART):
        X = torch.load(f"{L}/bank64k/part_{p}.pt")
        for i in range(0, X.shape[0], 500):
            x = X[i:i + 500].to(dev).float() / 255; Fs.append(feat(FU.fft2_m(pad(x, 64)).abs()).half().cpu()); Is.append((torch.nn.functional.avg_pool2d(x, 4) * 255).round().byte().cpu())
        del X; print("part", p, flush=True)
    torch.save({"F": torch.cat(Fs), "I": torch.cat(Is)}, bf)
Bk = torch.load(bf); Fb = Bk["F"].to(dev).float(); Ib = Bk["I"].to(dev); m_, s_ = Fb.mean(0), Fb.std(0).clamp(min=1e-3); Fb = ((Fb - m_) / s_).half(); print("bank", tuple(Fb.shape), flush=True)
fs = sorted(glob.glob(f"{L}/" + os.environ.get("GENDIR", "data_gen512") + "/**/*.png", recursive=True)); ld = lambda f: torch.from_numpy(np.asarray(Image.open(f).convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1).to(dev)
ii = torch.arange(384, device=dev).float() - 192; rad = (ii[:, None] ** 2 + ii[None, :] ** 2).sqrt(); bands = ((0, 4), (4, 8), (8, 16), (16, 32), (32, 192)); ps = lambda a, b: float(10 * torch.log10(1 / ((a - b) ** 2).mean()))
def coh(a, b): Ga, Gb = FU.fft2_m(pad(a, 64)), FU.fft2_m(pad(b, 64)); return [float((Ga * Gb.conj())[..., (rad >= lo) & (rad < hi)].real.sum() / (Ga.abs() * Gb.abs())[..., (rad >= lo) & (rad < hi)].sum()) for lo, hi in bands]
S = torch.zeros(384, 384, dtype=torch.bool, device=dev); S[64:320, 64:320] = True
def passes(g0, amp, n):
    g = pad(g0.clamp(0, 1), 64)
    for _ in range(n): G = FU.fft2_m(g); g = torch.where(S, FU.ifft2_m(amp * G / (G.abs() + 1e-8)).real.clamp(0, 1), torch.zeros_like(g))
    return g[..., 64:320, 64:320]
res = lambda g, amp: ((FU.fft2_m(pad(g, 64)).abs() - amp) ** 2).mean(dim=(1, 2, 3))
up = lambda z: torch.nn.functional.interpolate(z.float() / 255, size=256, mode="bilinear", align_corners=False)
gen = torch.Generator(device=dev).manual_seed(0); V = ("nearest", "mean of 8", "mean of 64", "best of 16 after passes", "best of 64 after passes"); A = {v: {"ps": [], "c": []} for v in V}; T = []; out = {}
for idx in range(*[int(v) for v in os.environ.get("RNG", "128,176").split(",")]):
    x = ld(fs[idx])[None]; amp = (FU.fft2_m(pad(x, 64)).abs() + 0.05 * torch.randn(1, 3, 384, 384, device=dev, generator=gen)).clamp(min=0); t0 = time.time()
    q = ((feat(amp) - m_) / s_).half(); d = torch.cat([((Fb[i:i + 32768].float() - q.float()) ** 2).mean(1) for i in range(0, Fb.shape[0], 32768)]); _ex = os.environ.get("EXCL", "")
    if _ex: e0, e1 = [int(v) for v in _ex.split(",")]; d[e0:e1] = 1e9
    dk, ik = torch.topk(d, 64, largest=False)
    cand = up(Ib[ik]); w8 = torch.softmax(-dk[:8] / dk[:8].min(), 0); w64 = torch.softmax(-dk / dk.min(), 0)
    st = {"nearest": cand[:1], "mean of 8": (w8[:, None, None, None] * cand[:8]).sum(0, keepdim=True), "mean of 64": (w64[:, None, None, None] * cand).sum(0, keepdim=True)}
    R = {k: passes(v, amp, 200) for k, v in st.items()}; T.append(time.time() - t0)
    pe = passes(cand, amp, 200); r = res(pe, amp); R["best of 16 after passes"] = pe[int(r[:16].argmin())][None]; R["best of 64 after passes"] = pe[int(r.argmin())][None]
    for k in V: A[k]["ps"].append(ps(R[k], x)); A[k]["c"].append(coh(R[k], x))
    out[idx] = {k: R[k][0].cpu() for k in V}
torch.save(out, f"{L}/knn_start_{TAG}.pt")
for k in V: p = np.array(A[k]["ps"]); print(f"KNN bank {Fb.shape[0]} block {2*HB}: {k} + 200 plain passes: start {p.mean():.2f} dB (below 18: {(p < 18).sum()}) | phase agreement " + " | ".join(f"{lo}-{hi}: {v:.3f}" for (lo, hi), v in zip(bands, np.mean(A[k]['c'], 0))))
print(f"KNN time per image (look-up + passes for the first three variants): {np.median(T):.2f} s")
