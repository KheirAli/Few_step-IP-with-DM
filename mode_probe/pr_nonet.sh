#!/bin/bash
# Unmasked phase retrieval WITHOUT a network: (1) the fitted start (regression + 16 eigen-image fits) with the low-noise schedule that suits a good start, at 4 and 8 calls;
# (2) several runs with different random restarts, choosing per image the output that fits the measured magnitudes best (no truth used).  48 held-out generated faces.
cd /usr/scratch/akheirandish3/PNP/PnP-CM; P=../pnpcm_env/bin/python
B="NEWOP=prdaps PRD_K=0 PRD_FINAL=0 PRD_SOFT=1 PRD_BATCH=1 PRD_OFFSET=1 TILT=0.5 PRD_INIT=regfit4 PRD_NSTART=16 SIGTOLD=1.0"
SF="SIGS=1.8000,0.3107,0.1738,0.0900 SIGPOS=0,1,2,3"; SD="SIGS=0.7000,0.4409,0.1543,0.0150 SIGPOS=0,1,2,3"; SM="SIGS=1.1000,0.3700,0.1600,0.0400 SIGPOS=0,1,2,3"
L8=$($P -c "import numpy as np; print(','.join(f'{v:.4f}' for v in np.geomspace(0.7,0.015,8)))"); H8=$($P -c "import numpy as np; print(','.join(f'{v:.4f}' for v in np.geomspace(1.8,0.05,8)))")
run() { n=$1; seed=$2; shift 2; MINFREE=8000 bash ../mode_probe/gpurun.sh ../mode_probe/logs_x/nn_$n.out env DATA=$(realpath ../mode_probe/data_gen512) SHARD=128:176 SAMPLE_SEED=$seed RESTART=never NOISE=white MODE=unified $B "$@" $P ../mode_probe/unified.py fin_nn_$n --deg=deblur_nl > /dev/null 2>&1 & }
for s in 1 2 3 4; do run hi_$s $s PRD_TV=80 $SF; run lo_$s $s PRD_TV=80 $SD; done
run mid_1 1 PRD_TV=80 $SM; run loer_1 1 PRD_TV=0 PRD_CLASSIC=er $SD; run lo8_1 1 PRD_TV=80 SIGS=$L8; run hi8_1 1 PRD_TV=80 SIGS=$H8; run lo8er_1 1 PRD_TV=0 PRD_CLASSIC=er SIGS=$L8
wait
CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1) $P - <<'PY' 2>/dev/null
import json, glob, re, os, sys, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.getcwd()); import functions.fft_util as FU
L="../mode_probe"; dev="cuda"
def load(tag):
    d=f"{L}/exp_fin_nn_{tag}_s128"; X={}; G={}
    for rf in glob.glob(d+"/raw_*.pt"):
        i=int(re.findall(r"raw_(\d+)\.pt",rf)[0]); X[i]=torch.load(rf)["x_raw"][0].float().clamp(-1,1).to(dev); lab=glob.glob(f"{d}/image_samples/*/labels/orig_{i}.png"); G[i]=(torch.from_numpy(np.asarray(Image.open(lab[0]).convert("RGB")).astype(np.float32)/255).permute(2,0,1)*2-1).to(dev)
    return X,G
ps=lambda a,b: float(10*torch.log10(1/(((a-b)/2)**2).mean())); A=lambda z: FU.fft2_m(torch.nn.functional.pad(z[None]*0.5+0.5,(64,64,64,64))).abs()
for t,name in (("hi_1","high-noise schedule (as before), 4 calls"),("mid_1","middle schedule, 4 calls"),("lo_1","low-noise schedule, 4 calls"),("loer_1","low-noise schedule, plain passes in place of the smoothing loop, 4 calls"),("hi8_1","high-noise schedule, 8 calls"),("lo8_1","low-noise schedule, 8 calls"),("lo8er_1","low-noise schedule, plain passes, 8 calls")):
    try: X,G=load(t); v=[ps(X[i],G[i]) for i in X]; print(f"NN fitted start, {name}: {np.mean(v):.2f} dB (n={len(v)}; below 20 dB: {sum(p<20 for p in v)})")
    except Exception as e: print("NN",name,"failed",str(e)[:80])
for fam,name in (("hi","high-noise schedule"),("lo","low-noise schedule")):
    try:
        R=[load(f"{fam}_{s}") for s in range(1,5)]; ids=sorted(set.intersection(*[set(r[0]) for r in R])); G=R[0][1]; g=torch.Generator(device=dev).manual_seed(0)
        Y={i:(A(G[i])+0.05*torch.randn(1,3,384,384,device=dev,generator=g)) for i in ids}; res=lambda z,i: float(((A(z)-Y[i])**2).mean())
        one=np.mean([[ps(r[0][i],G[i]) for i in ids] for r in R]); row=[f"one run {one:.2f}"]
        for Kk in (2,4):
            pick=[min(range(Kk),key=lambda k: res(R[k][0][i],i)) for i in ids]; row.append(f"best magnitude fit of {Kk} runs {np.mean([ps(R[pick[j]][0][i],G[i]) for j,i in enumerate(ids)]):.2f} (below 20 dB: {sum(ps(R[pick[j]][0][i],G[i])<20 for j,i in enumerate(ids))})"); row.append(f"average of {Kk} {np.mean([ps(torch.stack([R[k][0][i] for k in range(Kk)]).mean(0),G[i]) for i in ids]):.2f}"); row.append(f"best of {Kk} by the truth {np.mean([max(ps(R[k][0][i],G[i]) for k in range(Kk)) for i in ids]):.2f}")
        print(f"NN selection, {name} (n={len(ids)}): "+" | ".join(row))
    except Exception as e: print("NN selection",name,"failed",str(e)[:100])
PY
rm -rf ../mode_probe/exp_fin_nn_*
