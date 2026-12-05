"""Statistics of the Fourier phase GIVEN the magnitudes, measured on generated images (run from PnP-CM/).  For every frequency: how well the phase predicted by the
closed-form regression (low-frequency log-magnitudes -> eigen-image coefficients -> image) agrees with the true phase, R(f) = |mean exp(i(true - predicted))|, turned
into a von Mises concentration k(f).  Images 176:512 of the generated set (128:176 stay held out).  Output: mode_probe/phase_stat.pt"""
import glob, sys, os, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.getcwd()); import functions.fft_util as FU
dev = "cuda"; L = "../mode_probe"; fs = sorted(glob.glob(f"{L}/data_gen512/**/*.png", recursive=True))[176:512]; pad = lambda x: torch.nn.functional.pad(x, (64, 64, 64, 64))
Bp = torch.load(f"{L}/pca_cm.pt"); mu, U = Bp["mu"].to(dev), Bp["U"].to(dev).flatten(1); Rg = torch.load(f"{L}/reg_best.pt"); W, m_, s_ = Rg["W"].to(dev), Rg["m"].to(dev), Rg["s"].to(dev)
acc = torch.zeros(3, 384, 384, dtype=torch.complex64, device=dev); accm = torch.zeros_like(acc); g = torch.Generator(device=dev).manual_seed(0); ps = []
for f in fs:
    x = torch.from_numpy(np.asarray(Image.open(f).convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev); G = FU.fft2_m(pad(x)); amp = G.abs() + 0.05 * torch.randn(G.shape, device=dev, generator=g)
    cr = ((torch.log1p(amp.clamp(min=0))[..., 160:224, 160:224].flatten(1) - m_) / s_ @ W)[0]; xr = (mu + (cr @ U[:cr.numel()]).view(1, 3, 256, 256)).clamp(0, 1); Gr = FU.fft2_m(pad(xr))
    acc += (G / (G.abs() + 1e-8) * (Gr / (Gr.abs() + 1e-8)).conj())[0]; accm += (G / (G.abs() + 1e-8))[0]; ps.append(float(10 * torch.log10(1 / ((xr - x) ** 2).mean())))
R = (acc / len(fs)).abs().clamp(max=0.999); Ru = (accm / len(fs)).abs(); kap = R * (2 - R ** 2) / (1 - R ** 2); kap = torch.where(R > 2.5 / len(fs) ** 0.5, kap, torch.zeros_like(kap))      # below the noise floor of the estimate: no prior
torch.save({"kap_reg": kap[None].cpu(), "R_reg": R[None].cpu()}, f"{L}/phase_stat.pt"); ii = torch.arange(384, device=dev).float() - 192; rad = (ii[:, None] ** 2 + ii[None, :] ** 2).sqrt()
print(f"regression image vs truth on these generated images: {np.mean(ps):.2f} dB (n={len(fs)})")
print("phase agreement by frequency band:  regression given the magnitudes | unconditional (same phase for every image) | share of coefficients with a usable prior")
for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 192)):
    mk = (rad >= lo) & (rad < hi); print(f"{lo:>3}-{hi:<3}: {float(R[:, mk].mean()):.2f} | {float(Ru[:, mk].mean()):.2f} | {float((kap[:, mk] > 0).float().mean()) * 100:.0f}%")
