"""Unmasked phase retrieval with the image constraint stated in ANOTHER TRANSFORM (run from PnP-CM/): plain / feedback passes in which, besides the window and the value
range, the image is made sparse in the Haar wavelet transform (soft threshold on the detail coefficients, threshold decreasing) or in its gradient (sparse edges).
Starts: the closed-form regression image, and a random image.  No network.  48 held-out generated faces; start quality and phase agreement by band."""
import glob, sys, os, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.getcwd()); import functions.fft_util as FU
dev = "cuda"; L = "../mode_probe"; pad = lambda x: torch.nn.functional.pad(x, (64, 64, 64, 64))
def haar(x, lv):
    out = []
    for _ in range(lv):
        a = x[..., 0::2, 0::2]; b = x[..., 0::2, 1::2]; c = x[..., 1::2, 0::2]; d = x[..., 1::2, 1::2]; out.append(((a + b - c - d) / 2, (a - b + c - d) / 2, (a - b - c + d) / 2)); x = (a + b + c + d) / 2
    return x, out
def ihaar(x, out):
    for h, v, d in reversed(out):
        a = (x + h + v + d) / 2; b = (x + h - v - d) / 2; c = (x - h + v - d) / 2; e = (x - h - v + d) / 2; y = torch.zeros(*x.shape[:-2], x.shape[-2] * 2, x.shape[-1] * 2, device=x.device)
        y[..., 0::2, 0::2] = a; y[..., 0::2, 1::2] = b; y[..., 1::2, 0::2] = c; y[..., 1::2, 1::2] = e; x = y
    return x
soft = lambda t, tau: torch.sign(t) * (t.abs() - tau).clamp(min=0)
def wsparse(x, tau, lv=5): lo, det = haar(x, lv); return ihaar(lo, [tuple(soft(t, tau) for t in tr) for tr in det])
def wsparse_ti(x, tau): return (wsparse(x, tau) + torch.roll(wsparse(torch.roll(x, (1, 1), (-2, -1)), tau), (-1, -1), (-2, -1))) / 2     # two shifts, to avoid block artefacts
S = torch.zeros(384, 384, dtype=torch.bool, device=dev); S[64:320, 64:320] = True
def run(g0, amp, n, mode, tau0):
    g = pad(g0.clamp(0, 1))
    for it in range(n + 30):
        G = FU.fft2_m(g); gp = FU.ifft2_m(amp * G / (G.abs() + 1e-8)).real; ok = S & (gp >= 0) & (gp <= 1)
        gn = torch.where(ok, gp, g - 0.9 * gp) if (mode.startswith("hio") and it < n) else torch.where(S, gp.clamp(0, 1), torch.zeros_like(gp))
        if tau0 > 0 and it < n:
            tau = tau0 * (1 - it / n); inner = gn[..., 64:320, 64:320].clone(); gn[..., 64:320, 64:320] = wsparse_ti(inner, tau).clamp(0, 1) if not mode.startswith("hio") else wsparse_ti(inner, tau)
        g = gn
    return g[..., 64:320, 64:320].clamp(0, 1)
fs = sorted(glob.glob(f"{L}/data_gen512/**/*.png", recursive=True)); ld = lambda f: torch.from_numpy(np.asarray(Image.open(f).convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1).to(dev)
B0 = torch.load(f"{L}/pca_cm.pt"); mu0, U0 = B0["mu"].to(dev), B0["U"].to(dev).flatten(1); Rg = torch.load(f"{L}/reg_best.pt"); W, m_, s_ = Rg["W"].to(dev), Rg["m"].to(dev), Rg["s"].to(dev)
ii = torch.arange(384, device=dev).float() - 192; rad = (ii[:, None] ** 2 + ii[None, :] ** 2).sqrt(); bands = ((4, 8), (8, 16), (16, 32)); ps = lambda a, b: float(10 * torch.log10(1 / ((a - b) ** 2).mean()))
def coh(a, b): Ga, Gb = FU.fft2_m(pad(a)), FU.fft2_m(pad(b)); return [float((Ga * Gb.conj())[..., (rad >= lo) & (rad < hi)].real.sum() / (Ga.abs() * Gb.abs())[..., (rad >= lo) & (rad < hi)].sum()) for lo, hi in bands]
V = [("regression start", "er", 0.0), ("regression start", "er", 0.05), ("regression start", "er", 0.15), ("regression start", "er", 0.4), ("regression start", "hio", 0.0), ("regression start", "hio", 0.05), ("regression start", "hio", 0.15),
     ("random start", "hio", 0.0), ("random start", "hio", 0.05), ("random start", "hio", 0.15), ("random start", "hio", 0.4)]
gen = torch.Generator(device=dev).manual_seed(0); A = {v: ([], []) for v in V}
for idx in range(128, 176):
    x = ld(fs[idx])[None]; amp = (FU.fft2_m(pad(x)).abs() + 0.05 * torch.randn(1, 3, 384, 384, device=dev, generator=gen)).clamp(min=0)
    cr0 = ((torch.log1p(amp)[..., 160:224, 160:224].flatten(1) - m_) / s_ @ W)[0]; x0 = (mu0 + (cr0 @ U0[:cr0.numel()]).view(1, 3, 256, 256)).clamp(0, 1); xr = torch.rand(1, 3, 256, 256, device=dev, generator=gen)
    for v in V:
        o = run(x0 if v[0].startswith("reg") else xr, amp, 300 if v[0].startswith("reg") else 1000, v[1], v[2])
        if v[0].startswith("random"): o = max((o, torch.flip(o, (-2, -1))), key=lambda z: ps(z, x))             # flip resolved by the truth (upper bound)
        A[v][0].append(ps(o, x)); A[v][1].append(coh(o, x))
for v in V: p = np.array(A[v][0]); print(f"WAV {v[0]}, {'feedback' if v[1] == 'hio' else 'plain'} passes, wavelet threshold {v[2]}: {p.mean():.2f} dB (above 20: {(p > 20).sum()} of 48) | phase agreement " + " | ".join(f"{lo}-{hi}: {c:.2f}" for (lo, hi), c in zip(bands, np.mean(A[v][1], 0))))
