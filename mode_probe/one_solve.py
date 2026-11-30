"""ONE data-step solve per model call on every task (run from PnP-CM/): the tasks whose final configuration uses the frequency-weighted fit (7 solves per step)
are re-run with the plain single-solve variant, with that variant's own schedule (tuned on generated images) and refitted weights; blur then clip with one pass.
107 CelebA-HQ test images."""
import json, subprocess, os, glob, re, numpy as np, torch, lpips
from PIL import Image
L = "../mode_probe"; src = open(f"{L}/clean_protocol.py").read(); exec(src[src.index("LIN = ["):src.index("PREV = {")])
sg = lambda r: f"SIGS={','.join(f'{v:.4f}' for v in r['sig'])} SIGPOS=0,1,2,3 SIGTOLD={r['told']}"; J = {}
for t, var in (("deblur_gauss", "plain"), ("inpainting", "plain"), ("deblur_nl", "plain"), ("quant", "plain"), ("onebit", "ev")):
    deg, ex = [(d, e) for n, d, e, b in CAND[t] if n == var][0]; J[t] = (t, f"{deg} {ex} {sg(json.load(open(f'{L}/sched_cd2_{t}__{var}.json'))['4'])}")
x = json.load(open(f"{L}/sched_cfg_extra.json"))["prmask__p2_0.1_plain"]; J["prmask"] = ("prmask", f"phase_retrieval {x[1]} {sg(json.load(open(f'{L}/sched_cd2_prmask__p2_0.1_plain.json'))['4'])}")
c = json.load(open(f"{L}/clean_protocol_choices.json")); J["blurclip"] = ("blurclip", f"deblur_nl NEWOP=blurclip SPLIT_N=1 SPLIT_MU=8 {sg(c['blurclip'])}")
ps = [subprocess.Popen(["bash", f"{L}/launch_llewd.sh"], env=dict(os.environ, TAG=f"os{t}", KEY=k, CFGSTR=cfg, NSTEP="4", MODES="zband8", CALSH="0:64 64:128", NGPU="8", PAR="2", GOFF=str(2 * i)), stdout=open(f"{L}/logs_x/launch_os{t}.log", "w"), stderr=subprocess.STDOUT, cwd=L) for i, (t, (k, cfg)) in enumerate(J.items())]
[p.wait() for p in ps]; lp = lpips.LPIPS(net="vgg", verbose=False).cuda(); F = {"deblur_gauss": "29.98/0.253 (7 solves)", "inpainting": "30.29/0.207 (7 solves)", "deblur_nl": "26.35/0.333 (7 solves)", "quant": "31.31/0.182 (7 solves)", "onebit": "30.30/0.213 (7 solves)", "prmask": "28.57/0.270 (7 solves)", "blurclip": "24.67/0.387 (8 passes)"}
print("| Task | One solve per step | Final configuration |\n|---|---|---|", flush=True)
for t, (k, cfg) in J.items():
    Ps = []; Ls = []
    for rf in glob.glob(f"{L}/exp_fin_os{t}test_zband8_{k}_*_s*/raw_*.pt"):
        d = os.path.dirname(rf); i = int(re.findall(r"raw_(\d+)\.pt", rf)[0]); lab = glob.glob(f"{d}/image_samples/*/labels/orig_{i}.png"); gt = torch.from_numpy(np.asarray(Image.open(lab[0]).convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1) * 2 - 1; xr = torch.load(rf)["x_raw"][0].float().clamp(-1, 1)
        with torch.no_grad(): Ps.append(float(10 * torch.log10(1 / (((xr - gt) / 2) ** 2).mean()))); Ls.append(float(lp(xr[None].cuda(), gt[None].cuda())))
    print(f"| {t} | {np.mean(Ps):.2f}/{np.mean(Ls):.3f}" + ("" if len(Ps) == 107 else f" (n={len(Ps)})") + f" | {F[t]} |" if Ps else f"| {t} | missing | {F[t]} |", flush=True)
