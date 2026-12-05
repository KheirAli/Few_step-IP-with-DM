"""Unmasked phase retrieval solved IN IMAGE SPACE from coarse to fine, with no statistics and no network (run from PnP-CM/).
The low-frequency block of the measured magnitudes is exactly the magnitude measurement of a SMOOTH, small version of the image (n x n pixels on a 1.5n grid).
Level n=16: 256 unknowns per colour, so K random starts of the classical feedback loop are run in one batch and the best magnitude fit is kept.
Each next level (32, 64, 128, 256) starts from the previous image, enlarged, and runs plain passes with that level's magnitudes.
Colour channels are solved separately; their 180-degree flips are aligned by correlation with the red channel.  The remaining global flip is resolved (a) by the
truth (upper bound) and (b) by correlation with the mean generated face.  48 held-out generated faces (128:176)."""
import glob, sys, os, time, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.getcwd()); import functions.fft_util as FU
dev = "cuda"; L = "../mode_probe"; K = int(os.environ.get("K", "1024")); T = int(os.environ.get("T", "8")); N0 = int(os.environ.get("N0", "16")); IT0 = int(os.environ.get("IT0", "400")); ITU = int(os.environ.get("ITU", "100")); UPMODE = os.environ.get("UPMODE", "er")
fs_all = sorted(glob.glob(f"{L}/data_gen512/**/*.png", recursive=True)); ld = lambda f: torch.from_numpy(np.asarray(Image.open(f).convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1).to(dev)
meanf = torch.stack([ld(f) for f in fs_all[176:432]]).mean(0)
def lvl(amp, n): M = 3 * n // 2; return amp[..., 192 - M // 2:192 + M // 2, 192 - M // 2:192 + M // 2] * (M / 384.0)
def sup(n, M): S = torch.zeros(M, M, dtype=torch.bool, device=dev); S[M // 2 - n // 2:M // 2 + n // 2, M // 2 - n // 2:M // 2 + n // 2] = True; return S
def res(g, a, S): gc = torch.where(S, g.clamp(0, 1), torch.zeros_like(g)); return ((FU.fft2_m(gc).abs() - a) ** 2).mean(dim=(-2, -1)), gc
def loop(g, a, S, n_hio, n_er, beta=0.9):
    for it in range(n_hio + n_er):
        G = FU.fft2_m(g); gp = FU.ifft2_m(a * G / (G.abs() + 1e-8)).real; ok = S & (gp >= 0) & (gp <= 1)
        g = torch.where(ok, gp, g - beta * gp) if it < n_hio else torch.where(S, gp.clamp(0, 1), torch.zeros_like(gp))
    return g
def up(g):                                                    # enlarge 2x by zero-filling the spectrum
    M = g.shape[-1]; G = FU.fft2_m(g); Z = torch.zeros(*g.shape[:-2], 2 * M, 2 * M, dtype=G.dtype, device=dev); Z[..., M // 2:M // 2 + M, M // 2:M // 2 + M] = G; return FU.ifft2_m(Z).real * 2.0
flip = lambda x: torch.flip(x, dims=(-2, -1))
ps = lambda a, b: float(10 * torch.log10(1 / ((a - b) ** 2).mean()))
gen = torch.Generator(device=dev).manual_seed(0); R = {k: [] for k in ("oracle", "mean", "lowres", "t")}; out = {}
for idx in range(128, 176):
    x = ld(fs_all[idx]); amp = (FU.fft2_m(torch.nn.functional.pad(x[None], (64, 64, 64, 64))).abs() + 0.05 * torch.randn(1, 3, 384, 384, device=dev, generator=gen)).clamp(min=0)[0]; t0 = time.time()
    n = N0; M = 3 * n // 2; a = lvl(amp, n)[None]; S = sup(n, M)                        # a: 1 x 3 x M x M
    g = FU.ifft2_m(a * torch.exp(2j * np.pi * torch.rand(K, 3, M, M, device=dev, generator=gen))).real; g = loop(g, a, S, IT0, 30); r, gc = res(g, a, S)   # K x 3
    top = torch.argsort(r, dim=0)[:T]; g = torch.stack([gc[top[:, c], c] for c in range(3)], 1)                                                   # T x 3 x M x M, per channel best T
    lowres_fit = float(r.min(0).values.mean())
    while n < 256:
        n *= 2; M = 3 * n // 2; a = lvl(amp, n)[None]; S = sup(n, M); g = up(g); g = loop(g, a, S, ITU if UPMODE == "hio" else 0, ITU if UPMODE == "er" else 30)
    g = loop(g, a, S, 0, int(os.environ.get("ITF", "200"))); r, gc = res(g, a, S); best = r.argmin(0); im = torch.stack([gc[best[c], c] for c in range(3)])[:, 64:320, 64:320]
    for c in (1, 2):                                                                     # align the channels' flips with red
        if (flip(im[c]) * im[0]).mean() - im[c].mean() * im[0].mean() > (im[c] * im[0]).mean() - im[c].mean() * im[0].mean(): im[c] = flip(im[c])
    po, pf = ps(im, x), ps(flip(im), x); cm = lambda z: float(((z - z.mean()) * (meanf - meanf.mean())).mean()); chosen = im if cm(im) >= cm(flip(im)) else flip(im)
    R["oracle"].append(max(po, pf)); R["mean"].append(ps(chosen, x)); R["lowres"].append(lowres_fit); R["t"].append(time.time() - t0); out[idx] = chosen.cpu()
torch.save(out, f"{L}/pyr_start_{os.environ.get('TAG', 'a')}.pt")
o = np.array(R["oracle"]); m = np.array(R["mean"])
print(f"PYR K={K} T={T} N0={N0} IT0={IT0} up={UPMODE}x{ITU}: start image, flip by truth {o.mean():.2f} dB (below 18 dB: {(o < 18).sum()} of 48; above 22: {(o > 22).sum()}) | flip by mean face {m.mean():.2f} dB | {np.median(R['t']):.2f} s per image")
