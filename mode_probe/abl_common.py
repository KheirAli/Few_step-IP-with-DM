import json, subprocess, os, glob, re, sys, time, numpy as np, torch
from PIL import Image
L = "../mode_probe"; P = "../pnpcm_env/bin/python"; exec(open(f"{L}/final_cfg.py").read())
GEN = f"{L}/data_gen512"; TEST = f"{L}/data_paper"
def launch(tag, key, cfg, modes="zband8", test=None, sh=None, nstep=4, g0=0):
    env = dict(os.environ, TAG=tag, KEY=key, CFGSTR=cfg, NSTEP=str(nstep), MODES=modes, CALSH="0:64 64:128", NGPU="8", PAR="2", GOFF=str(g0))
    if test: env.update(TESTDATA=test, TESTSH=sh)
    return subprocess.Popen(["bash", f"{L}/launch_llewd.sh"], env=env, stdout=open(f"{L}/logs_x/launch_{tag}.log", "w"), stderr=subprocess.STDOUT, cwd=L)
def direct(tag, deg, envs, data, shards):
    ps = []
    for sh in shards:
        env = dict(os.environ, DATA=os.path.realpath(data), SHARD=sh, SAMPLE_SEED="1", RESTART="never", NOISE="white", NOLOG="1", MODE="unified", TILT="0.5", OMP_NUM_THREADS="4"); env.update(dict(kv.split("=", 1) for kv in envs.split()))
        ps.append(subprocess.Popen(["bash", f"{L}/gpurun.sh", f"{L}/logs_x/{tag}_{sh.split(':')[0]}.out", P, f"{L}/unified.py", f"fin_{tag}", f"--deg={deg}"], env=env))
    return ps
def pool(jobs, maxp):          # jobs: list of callables returning a list of Popen; keeps at most maxp process groups alive
    run = []
    for j in jobs:
        while len([p for grp in run for p in grp if p.poll() is None]) >= maxp: time.sleep(3)
        r = j(); run.append(r if isinstance(r, list) else [r])
    [p.wait() for grp in run for p in grp]
_lp = {}
def score(pat, need=None):
    import lpips
    if "m" not in _lp: _lp["m"] = lpips.LPIPS(net="vgg", verbose=False).cuda()
    Ps = []; Ls = []
    for rf in glob.glob(f"{L}/exp_fin_{pat}_s*/raw_*.pt"):
        d = os.path.dirname(rf); i = int(re.findall(r"raw_(\d+)\.pt", rf)[0]); lab = glob.glob(f"{d}/image_samples/*/labels/orig_{i}.png"); gt = torch.from_numpy(np.asarray(Image.open(lab[0]).convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1) * 2 - 1; x = torch.load(rf)["x_raw"][0].float().clamp(-1, 1)
        with torch.no_grad(): Ps.append(float(10 * torch.log10(1 / (((x - gt) / 2) ** 2).mean()))); Ls.append(float(_lp["m"](x[None].cuda(), gt[None].cuda())))
    if not Ps: return float("nan"), float("nan"), 0, "missing"
    return float(np.mean(Ps)), float(np.mean(Ls)), len(Ps), f"{np.mean(Ps):.2f}/{np.mean(Ls):.3f}" + ("" if (need is None or len(Ps) == need) else f" (n={len(Ps)})")
TASKS = [t for t in FINAL if t not in ("pr_unmasked_4", "pr_unmasked_8", "pr_unmasked_free_4")]
