"""LSUN bedroom with ONE data-step solve per model call (run from PnP-CM/): the rows whose tuned configuration used the frequency-weighted fit are re-run with the
single-solve variant, with that variant's own schedule (tuned on generated bedroom images) and weights refitted on generated bedroom images. 58 test images.
Masked phase retrieval: the in-class single-solve step with the face-tuned schedule (as the other transferred rows) and the mean of generated bedroom images."""
import json, subprocess, os, glob, re, itertools, numpy as np, torch, lpips
from PIL import Image
L = "../mode_probe"; src = open(f"{L}/clean_protocol.py").read(); exec(src[src.index("LIN = ["):src.index("PREV = {")])
sg = lambda r: f"SIGS={','.join(f'{v:.4f}' for v in r['sig'])} SIGPOS=0,1,2,3 SIGTOLD={r['told']}"; J = {}
for t, var in (("sr_bicubic", "plain"), ("deblur_gauss", "plain"), ("inpainting", "plain"), ("deblur_nl", "plain"), ("onebit", "ev")):
    deg, ex = [(d, e) for n, d, e, b in CAND[t] if n == var][0]; J[t] = (t, f"{deg} {ex} {sg(json.load(open(f'{L}/sched_cd2_bed{t}__{var}.json'))['4'])}")
x = json.load(open(f"{L}/sched_cfg_extra.json"))["prmask__p2_0.1_plain"]; J["prmask"] = ("prmask", f"phase_retrieval {x[1]} {sg(json.load(open(f'{L}/sched_cd2_prmask__p2_0.1_plain.json'))['4'])}")
E_ = dict(DSET="bedroom", MEANFACE="mean_bed_gen.pt")
ps = [subprocess.Popen(["bash", f"{L}/launch_llewd.sh"], env=dict(os.environ, TAG=f"osb{t}", KEY=k, CFGSTR=cfg, NSTEP="4", MODES="zband8", CALSH="0:64 64:128", TESTSH="0:29 29:58", CALDATA=f"{L}/data_bedgen", TESTDATA=f"{L}/data_bed", NGPU="8", PAR="2", GOFF=str(2 * i), **E_), stdout=open(f"{L}/logs_x/launch_osb{t}.log", "w"), stderr=subprocess.STDOUT, cwd=L) for i, (t, (k, cfg)) in enumerate(J.items())]
[p.wait() for p in ps]; lp = lpips.LPIPS(net="vgg", verbose=False).cuda(); F = {"sr_bicubic": "24.81/0.362", "deblur_gauss": "26.71/0.283", "inpainting": "27.08/0.244", "deblur_nl": "24.08/0.392", "onebit": "28.41/0.236", "prmask": "24.74/0.386 (reduction to inpainting)"}
print("| Task | One solve per step | Previous (7 solves) |\n|---|---|---|", flush=True)
for t, (k, cfg) in J.items():
    Ps = []; Ls = []
    for rf in glob.glob(f"{L}/exp_fin_osb{t}test_zband8_{k}_*_s*/raw_*.pt"):
        d = os.path.dirname(rf); i = int(re.findall(r"raw_(\d+)\.pt", rf)[0]); lab = glob.glob(f"{d}/image_samples/*/labels/orig_{i}.png"); gt = torch.from_numpy(np.asarray(Image.open(lab[0]).convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1) * 2 - 1; xr = torch.load(rf)["x_raw"][0].float().clamp(-1, 1)
        with torch.no_grad(): Ps.append(float(10 * torch.log10(1 / (((xr - gt) / 2) ** 2).mean()))); Ls.append(float(lp(xr[None].cuda(), gt[None].cuda())))
    print(f"| {t} | {np.mean(Ps):.2f}/{np.mean(Ls):.3f}" + ("" if len(Ps) == 58 else f" (n={len(Ps)})") + f" | {F[t]} |" if Ps else f"| {t} | missing | {F[t]} |", flush=True)
