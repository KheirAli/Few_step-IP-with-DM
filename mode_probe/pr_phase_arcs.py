"""CIRCULAR INTERVALS for the phase from statistics (run from PnP-CM/).  On generated faces 176:512: for every Fourier coefficient the error of the statistical phase
(closed-form regression given the magnitudes) is recorded and grouped by radial frequency (24 log-spaced bins) and by how large the measured magnitude is relative to
the typical magnitude at that frequency (4 bins).  For each group the half-width of the arc that contains 80 / 90 / 95 / 99 % of the true phases is stored.
Groups with a narrow arc are the regions where the statistics pin the phase down.  Output: added to mode_probe/phase_stat.pt"""
import glob, sys, os, math, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.getcwd()); import functions.fft_util as FU
dev = "cuda"; L = "../mode_probe"; fs = sorted(glob.glob(f"{L}/data_gen512/**/*.png", recursive=True))[176:512]; pad = lambda x: torch.nn.functional.pad(x, (64, 64, 64, 64))
Bp = torch.load(f"{L}/pca_cm.pt"); mu, U = Bp["mu"].to(dev), Bp["U"].to(dev).flatten(1); Rg = torch.load(f"{L}/reg_best.pt"); W, m_, s_ = Rg["W"].to(dev), Rg["m"].to(dev), Rg["s"].to(dev)
ii = torch.arange(384, device=dev).float() - 192; rad = (ii[:, None] ** 2 + ii[None, :] ** 2).sqrt(); RE = torch.tensor([0.0] + list(np.geomspace(1.5, 272, 24)), device=dev); rb = (torch.bucketize(rad, RE[1:-1])).clamp(max=23)   # 24 radial bins
g = torch.Generator(device=dev).manual_seed(0); D = []; A = []
for f in fs:
    x = torch.from_numpy(np.asarray(Image.open(f).convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev); G = FU.fft2_m(pad(x)); amp = G.abs() + 0.05 * torch.randn(G.shape, device=dev, generator=g)
    cr = ((torch.log1p(amp.clamp(min=0))[..., 160:224, 160:224].flatten(1) - m_) / s_ @ W)[0]; Gr = FU.fft2_m(pad((mu + (cr @ U[:cr.numel()]).view(1, 3, 256, 256)).clamp(0, 1)))
    D.append(torch.angle(G * Gr.conj())[0].abs().half().cpu()); A.append(amp[0].clamp(min=0).half().cpu())
D = torch.stack(D).float(); A = torch.stack(A).float(); med = A.median(0).values.to(dev)                       # typical magnitude per coefficient
ME = torch.tensor([0.5, 1.0, 2.0], device=dev); COV = (0.8, 0.9, 0.95, 0.99); arc = {c: torch.full((24, 4), math.pi) for c in COV}; rbc = rb.cpu().expand(3, -1, -1)
for r in range(24):
    sel = rbc == r; d_ = D[:, sel]; mb = torch.bucketize(A[:, sel].to(dev) / med[sel].clamp(min=1e-6), ME).cpu()
    for b in range(4):
        v = d_[mb == b]
        if v.numel() >= 2000:
            v = v[torch.randperm(v.numel())[:400000]]
            for c in COV: arc[c][r, b] = float(torch.quantile(v, c))
T = torch.load(f"{L}/phase_stat.pt"); T.update(arc={str(c): a for c, a in arc.items()}, rad_edges=RE.cpu(), mag_edges=ME.cpu(), med=med[None].cpu()); torch.save(T, f"{L}/phase_stat.pt")
print("half-width (degrees) of the arc around the statistical phase that contains 90% of the true phases; 180 = the whole circle, i.e. no information")
print("radial band (cycles) | magnitude < 0.5x typical | 0.5-1x | 1-2x | > 2x typical")
for r in range(0, 24, 2): print(f"{float(RE[r]):6.1f}-{float(RE[r + 1]):<6.1f} | " + " | ".join(f"{math.degrees(float(arc[0.9][r, b])):5.0f}" for b in range(4)))
print("share of all coefficients whose 90% arc is narrower than 90 degrees half-width: %.1f%%; narrower than 45 degrees: %.1f%%" % tuple(100 * float(sum(float((rbc[0] == r).sum()) for r in range(24) for b in range(4) if arc[0.9][r, b] < math.radians(w)) / 4 / rbc[0].numel()) for w in (90, 45)))
