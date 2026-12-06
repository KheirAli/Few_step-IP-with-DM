"""Train the per-task start network (run from PnP-CM/): start_train.py <task>.  Data: mode_probe/dump_tr_<task> (image after the first data step, true image) for 8000
model samples of bank part 0 (not the tuning faces, not the test faces).  Also scores the network ALONE on the test and tuning dumps."""
import sys, os, glob, json, time, numpy as np, torch
sys.path.insert(0, os.path.abspath("../mode_probe")); from start_net import UNet
t = sys.argv[1]; L = "../mode_probe"; dev = "cuda"; EP = int(os.environ.get("EP", "8")); BS = 16; CH = tuple(int(v) for v in os.environ.get("CH", "48,96,192,384").split(",")); SFX = os.environ.get("SFX", ""); out = f"{L}/startnet_{t}{SFX}.pt"
def load(d):
    fs = sorted(glob.glob(f"{L}/{d}/*.pt")); D = []
    for f in fs:
        try: D.append(torch.load(f))
        except Exception: pass                                 # a file cut short by a full disk
    return torch.stack([x["z"] for x in D]), torch.stack([x["gt"] for x in D])
fz = lambda z: (z.to(dev).float() - 127.5) / 85; fg = lambda g: g.to(dev).float() / 127.5 - 1; ps = lambda a, b: 10 * torch.log10(1 / (((a - b) / 2) ** 2).mean(dim=(1, 2, 3)))
net = UNet(CH).to(dev)
if not os.path.exists(out):
    Z, G = load(f"dump_tr_{t}"); N = Z.shape[0] - 200; print(t, "pairs", Z.shape[0], "params (M)", sum(p.numel() for p in net.parameters()) / 1e6, flush=True)
    opt = torch.optim.AdamW(net.parameters(), 2e-4, weight_decay=1e-4); steps = EP * (N // BS); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, total_steps=steps, pct_start=0.05); t0 = time.time()
    for ep in range(EP):
        net.train(); perm = torch.randperm(N)
        for i in range(0, N - BS + 1, BS):
            j = perm[i:i + BS]; z, g = fz(Z[j]), fg(G[j])
            with torch.autocast("cuda", dtype=torch.bfloat16): p = net(z)
            l = (p.float() - g).abs().mean(); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        net.eval()
        with torch.no_grad(): v = torch.cat([ps(net(fz(Z[i:i + 50])).clamp(-1, 1), fg(G[i:i + 50])) for i in range(N, N + 200, 50)]); v0 = torch.cat([ps(fz(Z[i:i + 50]).clamp(-1, 1), fg(G[i:i + 50])) for i in range(N, N + 200, 50)])
        print(f"{t} epoch {ep + 1}: held-out model samples: input {float(v0.mean()):.2f} dB -> network {float(v.mean()):.2f} dB | {time.time() - t0:.0f}s", flush=True)
    torch.save(net.state_dict(), out); del Z, G
net.load_state_dict(torch.load(out, map_location=dev)); net.eval(); import lpips; lp = lpips.LPIPS(net="vgg", verbose=False).to(dev); R = {}
for name, d in (("test", f"dump_te_{t}"), ("tune", f"dump_tu_{t}")):
    Z, G = load(d)
    with torch.no_grad(): z, g = fz(Z), fg(G); o = torch.cat([net(z[i:i + 16]).clamp(-1, 1) for i in range(0, len(z), 16)]); zc = z.clamp(-1, 1)
    with torch.no_grad(): R[name] = {"params_M": sum(p.numel() for p in net.parameters()) / 1e6, "n": len(z), "in_psnr": float(ps(zc, g).mean()), "net_psnr": float(ps(o, g).mean()), "net_lpips": float(torch.cat([lp(o[i:i + 16], g[i:i + 16]).flatten() for i in range(0, len(z), 16)]).mean())}
json.dump(R, open(f"{L}/startnet_{t}{SFX}.json", "w")); print(t, "DONE", R, flush=True)
