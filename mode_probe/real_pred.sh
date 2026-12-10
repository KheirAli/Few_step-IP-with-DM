#!/bin/bash
# Phase predictor trained on REAL faces (CelebA-HQ + FFHQ, the 107 test faces removed): real only (v6r), and real + model samples (v6m).  Then the full protocol with each.
cd /usr/scratch/akheirandish3/PNP/PnP-CM; P=../pnpcm_env/bin/python; L=../mode_probe
( MINFREE=30000 BANKSPEC=bank_real:0-12 KH=8 EP=32 TAG2=v6rk8 VAL=$(realpath $L/datacal) NIMG=20 bash $L/gpurun.sh $L/logs_x/phnet_v6rk8.out $P $L/phase_net2.py ) &
( MINFREE=30000 BANKSPEC=bank_real:0-12,bank64k:0-63 SKIPPARTS=30 KH=8 EP=16 TAG2=v6mk8 VAL=$(realpath $L/datacal) NIMG=20 bash $L/gpurun.sh $L/logs_x/phnet_v6mk8.out $P $L/phase_net2.py ) &
wait
for t in v6rk8 v6mk8; do echo "PRED $t: $(grep '^bank' $L/logs_x/phnet_$t.out | head -1) | $(grep 'held-out' $L/logs_x/phnet_$t.out | tail -1 | cut -c1-140)"; done
for t in v6rk8 v6mk8; do sed -e "s/PRD_NET=v5k8/PRD_NET=$t/" -e "s/\"p5G{i}\"/\"p${t}G{i}\"/; s/\"p5T{i}\"/\"p${t}T{i}\"/; s/\"pr5{i}\"/\"pr${t}{i}\"/g; s/p5T{i}test_zband8_pr5{i}/p${t}T{i}test_zband8_pr${t}{i}/; s/p5G{i}test_zband8_pr5{i}/p${t}G{i}test_zband8_pr${t}{i}/" -e "s/predictor on twice the data/predictor $t/" $L/pr_er5.py > $L/pr_er_$t.py; grep -c "$t" $L/pr_er_$t.py > /dev/null; $P $L/pr_er_$t.py 2>&1 | grep "^|" | cut -c1-260; done
