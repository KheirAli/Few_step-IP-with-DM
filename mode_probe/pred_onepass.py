"""The EXISTING predictors of the two blur tasks (trained earlier), used as the start with ONE pass per data step instead of 8.  No retraining.  Full protocol
(weights refitted on tuning faces, 107 test faces).  Also the existing predictor ALONE on the one-pass first data-step image.  Run from PnP-CM/."""
exec(open("../mode_probe/abl_common.py").read())
import sys; sys.path.insert(0, os.path.abspath(L)); from start_net import UNet
RL = os.path.realpath(L); SC = {"blurq": 0.5, "blurclip": 0.25}
def scale(ex, f): return " ".join(("SIGS=" + ",".join(f"{float(v) * f:.4f}" for v in tk[5:].split(","))) if tk.startswith("SIGS=") else tk for tk in ex.split())
ps = [launch(f"p1{t}", f"p1{t}", f"deblur_nl {scale(FINAL[t + '1'][1], SC[t])} STARTX=net NETFILE={RL}/startnet_{t}.pt", nstep=4, g0=4 * i) for i, t in enumerate(SC)]
[p.wait() for p in ps]; import lpips; lp = lpips.LPIPS(net="vgg", verbose=False).cuda(); pf = lambda a, b: 10 * torch.log10(1 / (((a - b) / 2) ** 2).mean(dim=(1, 2, 3)))
print("| Task | Ours, one pass, no predictor | Existing predictor alone (one-pass input) | Existing predictor as the start + ours, ONE pass | Same with 8 passes (earlier) |\n|---|---|---|---|---|", flush=True)
B = {"blurq": ("26.20/0.368", "28.36/0.315"), "blurclip": ("23.22/0.428", "27.35/0.335")}
for t in SC:
    D = [torch.load(f) for f in sorted(glob.glob(f"{L}/dump_te_{t}1/*.pt"))]; z = ((torch.stack([d["z"] for d in D]).float() - 127.5) / 85).cuda(); g = (torch.stack([d["gt"] for d in D]).float() / 127.5 - 1).cuda()
    n = UNet().cuda(); n.load_state_dict(torch.load(f"{L}/startnet_{t}.pt", map_location="cuda")); n.eval()
    with torch.no_grad(): o = torch.cat([n(z[i:i + 16]).clamp(-1, 1) for i in range(0, len(z), 16)]); al = f"{float(pf(o, g).mean()):.2f}/{float(torch.cat([lp(o[i:i + 16], g[i:i + 16]).flatten() for i in range(0, len(o), 16)]).mean()):.3f}"
    print(f"| {t} | {B[t][0]} | {al} | {score(f'p1{t}test_zband8_p1{t}_deblur_nl', 107)[3]} | {B[t][1]} |", flush=True)
