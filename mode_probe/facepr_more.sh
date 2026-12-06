#!/bin/bash
# Faces phase predictor with twice the training data: generate bank parts 32..63 (256k more model samples, seeds 90032..90063), then train the same network on
# all parts except part 30 (= the tuning faces data_gen512).  Output: phase_net_v5k8.pt
cd /usr/scratch/akheirandish3/PNP/PnP-CM; P=../pnpcm_env/bin/python; L=../mode_probe
w() { for p in "$@"; do [ -f $L/bank64k/part_$p.pt ] || MINFREE=12000 bash $L/gpurun.sh $L/logs_x/facegen_$p.out $P $L/gen_bank.py $p 8000; done; }
w 32 33 34 35 36 & w 37 38 39 40 41 & w 42 43 44 45 46 & w 47 48 49 50 51 & w 52 53 54 55 & w 56 57 58 59 & w 60 61 62 63 & wait
echo "parts: $(ls $L/bank64k | wc -l)"
MINFREE=30000 SKIPPARTS=30 NPARTS=64 KH=8 EP=16 TAG2=v5k8 VAL=$(realpath $L/datacal) NIMG=20 bash $L/gpurun.sh $L/logs_x/phnet_v5k8.out $P $L/phase_net2.py
grep "^bank\|held-out" $L/logs_x/phnet_v5k8.out | sed -n '1p;5p;9p;13p;$p' | cut -c1-170; ls -la $L/phase_net_v5k8.pt | awk '{print $5}'
