"""Real face images for training the phase predictor, with the 107 CelebA-HQ TEST faces removed (run with the project python).
Sources: CelebA-HQ 256 (train 28k + val 2k, BAM/data) and FFHQ 256 (70k, CVPR/data; a different dataset).  A source image is dropped if it matches ANY test face
(64x64 comparison, either orientation, PSNR above 26 dB - far above the ~15 dB of two different faces).  Output: bank_real/part_<i>.pt, uint8 [N,3,256,256], 8000 per part."""
import numpy as np, torch, glob, os
from PIL import Image
L = "/usr/scratch/akheirandish3/PNP/mode_probe"; dev = "cuda"; out = f"{L}/bank_real"; os.makedirs(out, exist_ok=True)
T = torch.stack([torch.from_numpy(np.asarray(Image.open(f).convert("RGB"))).permute(2, 0, 1) for f in sorted(glob.glob(f"{L}/data_paper/**/*.png", recursive=True))]).to(dev).float() / 255
t64 = torch.nn.functional.avg_pool2d(T, 4).flatten(1); t64 = torch.cat([t64, torch.nn.functional.avg_pool2d(torch.flip(T, dims=(3,)), 4).flatten(1)])        # test faces and their mirror images
part = []; npart = 0; kept = 0
def flush(force=False):
    global part, npart
    while part and (sum(p.shape[0] for p in part) >= 8000 or force):
        X = torch.cat(part); torch.save(X[:8000].clone(), f"{out}/part_{npart}.pt"); npart += 1; part = [X[8000:]] if X.shape[0] > 8000 else []
        if force and not part: break
for name, path in (("CelebA-HQ train", "/usr/scratch/akheirandish3/BAM/data/celebahq256_train.npy"), ("CelebA-HQ val", "/usr/scratch/akheirandish3/BAM/data/celebahq256_val.npy"), ("FFHQ", "/usr/scratch/akheirandish3/CVPR/data/ffhq256_u8.npy")):
    A = np.load(path, mmap_mode="r"); drop = 0; best = []
    for i in range(0, A.shape[0], 1000):
        x = torch.from_numpy(np.ascontiguousarray(A[i:i + 1000])).permute(0, 3, 1, 2); x64 = torch.nn.functional.avg_pool2d(x.to(dev).float() / 255, 4).flatten(1)
        d = ((x64[:, None, :] - t64[None, :, :]) ** 2).mean(2); ps = 10 * torch.log10(1 / d.clamp(min=1e-10)); mx = ps.max(1).values; keep = (mx < 26.0).cpu(); best.append(mx.cpu())
        drop += int((~keep).sum()); part.append(x[keep]); kept += int(keep.sum()); flush()
    best = torch.cat(best); print(f"{name}: {A.shape[0]} images, dropped {drop} that match a test face | closest remaining image to any test face: {float(best[best < 26].max()):.1f} dB | test faces found in this source: {int((best >= 26).sum())}", flush=True)
flush(force=True); print("kept", kept, "parts", npart, flush=True)
