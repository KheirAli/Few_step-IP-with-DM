"""Network-free start for unmasked phase retrieval with a RICHER closed-form image model (run from PnP-CM/).
Diagnosis: the 512 eigen-images at full resolution leave the 4-32 cycle phases inexact, and the consistency model cannot repair those (it repairs high frequencies).
Here: principal components of 64x64 versions of model samples (closed form, up to several thousand components), fitted to the low-frequency block of the magnitudes
(96x96 = the exact magnitude measurement of the 64x64 image), many restarts in one batch, coarse to fine in the number of components.  Then enlarged, plain passes.
Output: start images for the 48 held-out generated faces (mode_probe/pca64_start_<TAG>.pt, keyed by dataset position) and their quality."""
import glob, sys, os, time, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.getcwd()); import functions.fft_util as FU
dev = "cuda"; L = "../mode_probe"; NPART = int(os.environ.get("NPART", "16")); KS = [int(v) for v in os.environ.get("KS", "64,128,256,512,1024,2048").split(",")]; R = int(os.environ.get("R", "32")); BIT = int(os.environ.get("BIT", "200")); TAG = os.environ.get("TAG", "a")
pad = lambda x, p: torch.nn.functional.pad(x, (p, p, p, p))
def down(x):                                                  # x: B x 3 x 256 x 256 in [0,1] -> 64x64 image whose padded 96x96 transform is the low-frequency block of the measurement
    G = FU.fft2_m(pad(x, 64))[..., 144:240, 144:240] * 0.25; return FU.ifft2_m(G).real[..., 16:80, 16:80]
def up(z):                                                    # 64x64 -> 256x256 by zero-filling the spectrum
    G = FU.fft2_m(pad(z, 16)); Z = torch.zeros(*z.shape[:-2], 384, 384, dtype=G.dtype, device=dev); Z[..., 144:240, 144:240] = G; return FU.ifft2_m(Z).real[..., 64:320, 64:320] * 4.0
pf = f"{L}/pca64_cm.pt"
if not os.path.exists(pf):
    s1 = torch.zeros(12288, dtype=torch.float64, device=dev); s2 = torch.zeros(12288, 12288, dtype=torch.float64, device=dev); n = 0
    for p in range(NPART):
        X = torch.load(f"{L}/bank64k/part_{p}.pt")
        for i in range(0, X.shape[0], 500):
            z = down(X[i:i + 500].to(dev).float() / 255).flatten(1).double(); s1 += z.sum(0); s2 += z.T @ z; n += z.shape[0]
        del X
    mu = s1 / n; C = s2 / n - mu[:, None] * mu[None, :]; ev, V = torch.linalg.eigh(C); ev, V = ev.flip(0)[:4096].clamp(min=1e-12), V.flip(1)[:, :4096]
    torch.save({"mu": mu.float().cpu(), "U": V.T.float().cpu(), "var": ev.float().cpu(), "n": n}, pf); print("pca64 built from", n, "samples", flush=True)
Bp = torch.load(pf); mu, U, var = Bp["mu"].to(dev), Bp["U"].to(dev), Bp["var"].to(dev)
B0 = torch.load(f"{L}/pca_cm.pt"); mu0, U0 = B0["mu"].to(dev), B0["U"].to(dev).flatten(1); Rg = torch.load(f"{L}/reg_best.pt"); W, m_, s_ = Rg["W"].to(dev), Rg["m"].to(dev), Rg["s"].to(dev)
fs = sorted(glob.glob(f"{L}/data_gen512/**/*.png", recursive=True)); ld = lambda f: torch.from_numpy(np.asarray(Image.open(f).convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1).to(dev)
ii = torch.arange(384, device=dev).float() - 192; rad = (ii[:, None] ** 2 + ii[None, :] ** 2).sqrt(); bands = ((0, 4), (4, 8), (8, 16), (16, 32), (32, 192)); ps = lambda a, b: float(10 * torch.log10(1 / ((a - b) ** 2).mean()))
def coh(a, b): Ga, Gb = FU.fft2_m(pad(a, 64)), FU.fft2_m(pad(b, 64)); return [float((Ga * Gb.conj())[..., (rad >= lo) & (rad < hi)].real.sum() / (Ga.abs() * Gb.abs())[..., (rad >= lo) & (rad < hi)].sum()) for lo, hi in bands]
def passes(g0, amp, n):
    g = pad(g0.clamp(0, 1), 64); S = torch.zeros(384, 384, dtype=torch.bool, device=dev); S[64:320, 64:320] = True
    for _ in range(n): G = FU.fft2_m(g); g = torch.where(S, FU.ifft2_m(amp * G / (G.abs() + 1e-8)).real.clamp(0, 1), torch.zeros_like(g))
    return g[..., 64:320, 64:320]
gen = torch.Generator(device=dev).manual_seed(0); A = {k: [] for k in ("orc", "orc_c", "fit", "fit_c", "er", "er_c", "t", "fit64")}; out = {}
for idx in range(128, 176):
    x = ld(fs[idx])[None]; amp = (FU.fft2_m(pad(x, 64)).abs() + 0.05 * torch.randn(1, 3, 384, 384, device=dev, generator=gen)).clamp(min=0); a64 = amp[..., 144:240, 144:240] * 0.25; t0 = time.time()
    cr0 = ((torch.log1p(amp)[..., 160:224, 160:224].flatten(1) - m_) / s_ @ W)[0]; x0 = (mu0 + (cr0 @ U0[:cr0.numel()]).view(1, 3, 256, 256)).clamp(0, 1)          # closed-form regression image (fixes the flip)
    c0 = (down(x0).flatten(1) - mu) @ U.T; C = c0.repeat(R, 1); C[1:] += torch.randn(R - 1, C.shape[1], device=dev, generator=gen) * var.sqrt() * float(os.environ.get("JIT", "0.5")) * (torch.arange(C.shape[1], device=dev) < 256)
    FC = [float(v) for v in os.environ.get("FC", "").split(",") if v]; LOSS = os.environ.get("LOSS", "amp"); i96 = torch.arange(96, device=dev).float() - 48; r96 = (i96[:, None] ** 2 + i96[None, :] ** 2).sqrt()
    def lossf(im, msk):
        Gm = FU.fft2_m(pad(im, 16)).abs()
        d = (torch.log(Gm + 0.02) - torch.log(a64 + 0.02)) ** 2 if LOSS == "log" else ((Gm + 1e-6).sqrt() - (a64 + 1e-6).sqrt()) ** 2 if LOSS == "sqrt" else (Gm - a64) ** 2
        return (d * msk).sum(dim=(1, 2, 3)) / msk.sum() / 3
    # FREQUENCY CONTINUATION (FC = growing radii, in cycles): at each stage only the magnitudes inside the radius are fitted, with a number of components that grows
    # with the number of fitted coefficients; each stage starts from the previous solution.  Low frequencies first makes each stage a small step from a good point.
    stages = [(r_, min(KS[-1], max(16, int(float(os.environ.get("KPER", "1.5")) * r_ * r_)))) for r_ in FC] if FC else [(1e9, k) for k in KS]
    with torch.enable_grad():
        for r_, k in stages:
            msk = (r96 < r_).float(); ck = C[:, :k].detach().clone().requires_grad_(True); opt = torch.optim.LBFGS([ck], max_iter=BIT, history_size=30, line_search_fn="strong_wolfe")
            def closure():
                opt.zero_grad(); im = (mu + ck @ U[:k]).view(-1, 3, 64, 64); loss = lossf(im, msk).sum() + float(os.environ.get("LAM", "1e-4")) * (ck ** 2 / var[:k]).mean(1).sum(); loss.backward(); return loss
            opt.step(closure); C = torch.cat([ck.detach(), torch.zeros_like(C[:, k:])], 1)
            if os.environ.get("PRUNE", "0") == "1" and C.shape[0] > 4:                    # keep the better half of the restarts at each stage
                with torch.no_grad(): keep = torch.argsort(lossf((mu + C[:, :k] @ U[:k]).view(-1, 3, 64, 64), msk))[:max(4, C.shape[0] // 2)]; C = C[keep]
    ims = (mu + C[:, :KS[-1]] @ U[:KS[-1]]).view(-1, 3, 64, 64); ls = lossf(ims, torch.ones_like(r96)); b = int(ls.argmin()); z = ims[b:b + 1]
    w = up(z).clamp(0, 1); we = passes(w, amp, int(os.environ.get("NER", "200"))); A["t"].append(time.time() - t0)
    xo = up((mu + ((down(x).flatten(1) - mu) @ U[:KS[-1]].T) @ U[:KS[-1]]).view(1, 3, 64, 64)).clamp(0, 1)
    A["orc"].append(ps(xo, x)); A["orc_c"].append(coh(xo, x)); A["fit"].append(ps(w, x)); A["fit_c"].append(coh(w, x)); A["er"].append(ps(we, x)); A["er_c"].append(coh(we, x)); A["fit64"].append(ps(z, down(x))); out[idx] = (w[0].cpu(), we[0].cpu())
torch.save(out, f"{L}/pca64_start_{TAG}.pt"); f = np.array(A["fit"]); e = np.array(A["er"])
fmt = lambda c: " | ".join(f"{lo}-{hi}: {v:.3f}" for (lo, hi), v in zip(bands, np.mean(c, 0)))
print(f"P64 {TAG} K={KS[-1]} R={R}: truth projected on the components {np.mean(A['orc']):.2f} dB [{fmt(A['orc_c'])}]")
print(f"P64 {TAG}   fitted start {f.mean():.2f} dB (64px: {np.mean(A['fit64']):.2f}; below 18 dB: {(f < 18).sum()}) [{fmt(A['fit_c'])}] | + plain passes {e.mean():.2f} dB [{fmt(A['er_c'])}] | {np.median(A['t']):.1f} s per image")
