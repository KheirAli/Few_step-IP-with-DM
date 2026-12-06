#!/bin/bash
# Unmasked phase retrieval: making the chains more diverse and combining them.  48 tuning faces (not seen by predictor v4k8), 4 calls per chain, phase search in the update.
cd /usr/scratch/akheirandish3/PNP/PnP-CM; P=../pnpcm_env/bin/python; L=../mode_probe
B="NEWOP=prdaps PRD_K=0 PRD_FINAL=0 PRD_SOFT=1 PRD_BATCH=1 PRD_OFFSET=1 TILT=0.5 PRD_TV=0 SIGTOLD=1.0 SIGPOS=0,1,2,3 PRD_NET=v4k8 PRD_INIT=netdirect PRD_NETR=32 PRD_CLASSIC=er PRD_INNER=10"
SD="SIGS=0.7000,0.4409,0.1543,0.0150"; SH="SIGS=1.2000,0.5000,0.2000,0.0200"; SV="SIGS=2.0000,0.7000,0.2500,0.0300"
run() { n=$1; seed=$2; shift 2; MINFREE=8000 bash $L/gpurun.sh $L/logs_x/dv_$n.out env DATA=$(realpath $L/data_gen512) SHARD=128:176 SAMPLE_SEED=$seed RESTART=never NOISE=white MODE=unified $B "$@" $P $L/unified.py fin_dv_$n --deg=deblur_nl > /dev/null 2>&1 & }
for s in 1 2 3 4; do run lo_$s $s $SD; run hi_$s $s $SH; run vh_$s $s $SV; run hi2_$s $s $SH PRD_RS=2; done
for j in 1 2 3; do run head_$j 1 $SD PRD_HEADRANK=$j; done
run lo_rs2 1 $SD PRD_RS=2; run lo_rs4 1 $SD PRD_RS=4; run vh_rs4 1 $SV PRD_RS=4
wait
CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1) $P - <<'PY' 2>/dev/null
import json, glob, re, os, sys, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.getcwd()); import functions.fft_util as FU
L="../mode_probe"; dev="cuda"
def load(tag):
    d=f"{L}/exp_fin_dv_{tag}_s128"; X={}; G={}
    for rf in glob.glob(d+"/raw_*.pt"):
        i=int(re.findall(r"raw_(\d+)\.pt",rf)[0]); X[i]=torch.load(rf)["x_raw"][0].float().clamp(-1,1).to(dev); G[i]=(torch.from_numpy(np.asarray(Image.open(glob.glob(f"{d}/image_samples/*/labels/orig_{i}.png")[0]).convert("RGB")).astype(np.float32)/255).permute(2,0,1)*2-1).to(dev)
    return X,G
ps=lambda a,b: float(10*torch.log10(1/(((a-b)/2)**2).mean())); A=lambda z: FU.fft2_m(torch.nn.functional.pad(z[None]*0.5+0.5,(64,64,64,64))).abs()
def combo(R, name):
    ids=sorted(set.intersection(*[set(r[0]) for r in R])); G=R[0][1]; g=torch.Generator(device=dev).manual_seed(0); Y={i:(A(G[i])+0.05*torch.randn(1,3,384,384,device=dev,generator=g)) for i in ids}; res=lambda z,i: float(((A(z)-Y[i])**2).mean())
    one=np.mean([[ps(r[0][i],G[i]) for i in ids] for r in R]); sp=np.mean([np.std([ps(r[0][i],G[i]) for r in R]) for i in ids]); row=[f"one chain {one:.2f} (first {np.mean([ps(R[0][0][i],G[i]) for i in ids]):.2f})", f"spread {sp:.2f} dB"]
    for K in sorted({2,len(R)}):
        av=np.mean([ps(torch.stack([R[k][0][i] for k in range(K)]).mean(0),G[i]) for i in ids]); pk=[min(range(K),key=lambda k: res(R[k][0][i],i)) for i in ids]; sel=np.mean([ps(R[pk[j]][0][i],G[i]) for j,i in enumerate(ids)]); orc=np.mean([max(ps(R[k][0][i],G[i]) for k in range(K)) for i in ids])
        row.append(f"{K} chains: average {av:.2f} | best magnitude fit {sel:.2f} | best by truth {orc:.2f}")
    print(f"DV {name} (n={len(ids)}): "+" | ".join(row))
for fam,name in (("lo","low noise (current schedule), different noise"),("hi","higher noise, different noise"),("vh","much higher noise, different noise"),("hi2","higher noise, stronger tie to the model output")):
    try: combo([load(f"{fam}_{s}") for s in range(1,5)], name)
    except Exception as e: print("DV",name,"failed",str(e)[:100])
try: combo([load("lo_1")]+[load(f"head_{j}") for j in (1,2,3)], "different predictor candidates (best, 2nd, 3rd, 4th)")
except Exception as e: print("DV heads failed",str(e)[:100])
for t,name in (("lo_rs2","current schedule, tie to the model output x2"),("lo_rs4","current schedule, tie x4"),("vh_rs4","much higher noise, tie x4")):
    try: X,G=load(t); print(f"DV {name}: {np.mean([ps(X[i],G[i]) for i in X]):.2f} dB (n={len(X)})")
    except Exception as e: print("DV",name,"failed",str(e)[:80])
PY
rm -rf $L/exp_fin_dv_*
