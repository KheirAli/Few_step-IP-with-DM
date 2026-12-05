#!/bin/bash
# Bedroom phase predictor with 4x the training images: generate parts 8..31 (196k more model samples; 256k in total, as for faces), then train the same network on all 32 parts.
cd /usr/scratch/akheirandish3/PNP/PnP-CM; P=../pnpcm_env/bin/python; L=../mode_probe
w() { for p in "$@"; do DSET=bedroom BS=32 MINFREE=12000 bash $L/gpurun.sh $L/logs_x/bedpr_gen3_$p.out $P $L/bedpr_genbank.py $p; done; }
w 8 9 10 11 & w 12 13 14 15 & w 16 17 18 19 & w 20 21 22 23 & w 24 25 26 27 & w 28 29 30 31 & wait
echo "parts: $(ls $L/bank64k_bed | wc -l)"
DSET=bedroom NPARTS=32 EP=16 MINFREE=30000 bash $L/gpurun.sh $L/logs_x/bedpr_phnet3.out $P $L/bedpr_phase_net3.py
grep "held-out" $L/logs_x/bedpr_phnet3.out | sed -n '4p;8p;12p;$p' | cut -c1-170; ls -la $L/phase_net_v3k8_bed.pt | awk '{print $5}'
