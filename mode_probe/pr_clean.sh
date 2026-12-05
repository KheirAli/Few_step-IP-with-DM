#!/bin/bash
# The generated faces used for tuning and scoring (data_gen512) turned out to be part 30 of the bank the predictor was trained on.  This makes a FRESH set of 512 model
# samples (seed 90777, in no bank) and re-scores the phase-retrieval starts on its first 48 images.
cd /usr/scratch/akheirandish3/PNP/PnP-CM; P=../pnpcm_env/bin/python; L=../mode_probe
if [ ! -d $L/data_genclean ]; then
  MINFREE=12000 bash $L/gpurun.sh $L/logs_x/genclean.out $P $L/gen_bank.py 777 512; mv $L/bank64k/part_777.pt $L/genclean_777.pt
  $P - <<'PY'
import torch, os
from PIL import Image
X = torch.load("../mode_probe/genclean_777.pt"); d = "../mode_probe/data_genclean/celeba_hq/celeba_hq"; os.makedirs(d, exist_ok=True)
for i, x in enumerate(X): Image.fromarray(x.permute(1, 2, 0).numpy()).save(f"{d}/{i:05d}.png")
print("clean set", len(X))
PY
fi
B="NEWOP=prdaps PRD_K=0 PRD_FINAL=0 PRD_SOFT=1 PRD_BATCH=1 PRD_OFFSET=1 TILT=0.5 SIGTOLD=1.0 SIGPOS=0,1,2,3"; SD="SIGS=0.7000,0.4409,0.1543,0.0150"; SF="SIGS=1.8000,0.3107,0.1738,0.0900"; NE="PRD_INIT=netdirect PRD_NETR=32 PRD_TV=0 PRD_CLASSIC=er $SD"
run() { n=$1; shift; MINFREE=8000 bash $L/gpurun.sh $L/logs_x/cl_$n.out env DATA=$(realpath $L/data_genclean) SHARD=0:48 SAMPLE_SEED=1 RESTART=never NOISE=white MODE=unified $B "$@" $P $L/unified.py fin_cl_$n --deg=deblur_nl > /dev/null 2>&1 & }
run v2 PRD_NET=v2k8 $NE; run v3 PRD_NET=v3k8 $NE; run v3in PRD_NET=v3k8 $NE PRD_INNER=10; run v2in PRD_NET=v2k8 $NE PRD_INNER=10; run reg PRD_INIT=regfit4 PRD_NSTART=16 PRD_TV=80 $SF; run regin PRD_INIT=regfit4 PRD_NSTART=16 PRD_TV=80 $SD PRD_INNER=10
MINFREE=14000 bash $L/gpurun.sh $L/logs_x/knn_clean.out env TAG=clean GENDIR=data_genclean RNG=0,48 $P $L/pr_knn.py > /dev/null 2>&1 &
wait
$P - <<'PY'
import json, numpy as np
for t, name, old in (("v2","predictor (16 passes) + plain passes","26.54"),("v2in","same + phase search","26.74"),("v3","predictor (48 passes) + plain passes","27.30"),("v3in","same + phase search","27.50"),("reg","fitted start (no network)","24.39"),("regin","fitted start + phase search, low-noise schedule","24.29 (24 images)")):
    try: S=json.load(open(f"../mode_probe/exp_fin_cl_{t}_s0/stats.json")); print(f"CLEAN {name}: fresh generated faces {np.mean([s['psnr'] for s in S]):.2f} dB (start {np.mean([s['ref'] for s in S]):.2f}; below 20 dB: {sum(s['psnr']<20 for s in S)}; n={len(S)}) | old generated set {old}")
    except Exception as e: print("CLEAN",name,"failed",str(e)[:80])
PY
grep -h "^KNN" $L/logs_x/knn_clean.out | cut -c1-300; rm -rf $L/exp_fin_cl_*
