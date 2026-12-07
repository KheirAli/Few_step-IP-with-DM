"""ONE data-step pass per model call for the two blur tasks (blur then quantise, blur then clip) that still used 8 alternations of their two closed-form pieces:
SPLIT_N=1 (one per-coordinate update, one linear solve, coupling 8).  Full protocol: weights refitted on generated images of the same dataset, test set once.  Run from PnP-CM/."""
import subprocess, os, glob, re, json, time, sys, numpy as np, torch
from PIL import Image
exec(open("../mode_probe/abl_common.py").read())
cb = json.load(open(f"{L}/clean_protocol_choicesbed.json")); sgc = lambda c: f"SIGS={','.join(f'{v:.4f}' for v in c['sig'])} SIGPOS=0,1,2,3 SIGTOLD={c['told']}"; ONE = " SPLIT_N=1 SPLIT_MU=8"
bed = dict(DSET="bedroom", MEANFACE="mean_bed_gen.pt", CALDATA=f"{L}/data_bedgen", TESTDATA=f"{L}/data_bed", TESTSH="0:29 29:58")
J = [("op1fq", "blurq", "deblur_nl " + FINAL["blurq"][1] + ONE, {}, 107), ("op1fc", "blurclip", "deblur_nl " + FINAL["blurclip"][1] + ONE, {}, 107),
     ("op1bq", "blurq", f"deblur_nl NEWOP=blurq SPLIT_EV=0.3 {sgc(cb['blurq'])}" + ONE, bed, 58), ("op1bc", "blurclip", f"deblur_nl NEWOP=blurclip SPLIT_EV=0.3 {sgc(cb['blurclip'])}" + ONE, bed, 58)]
ps = [subprocess.Popen(["bash", f"{L}/launch_llewd.sh"], env=dict(os.environ, TAG=tag, KEY=key, CFGSTR=cfg, NSTEP="4", MODES="zband8", CALSH="0:64 64:128", NGPU="8", PAR="2", GOFF=str(2 * i), **e), stdout=open(f"{L}/logs_x/launch_{tag}.log", "w"), stderr=subprocess.STDOUT, cwd=L) for i, (tag, key, cfg, e, n) in enumerate(J)]
[p.wait() for p in ps]
print("| Row | One pass per model call | 8 passes (previous table row) |\n|---|---|---|", flush=True)
PREV = {"op1fq": "26.90/0.349", "op1fc": "24.67/0.387", "op1bq": "23.90/0.410", "op1bc": "22.60/0.442"}; NM = {"op1fq": "CelebA-HQ, blur then quantise", "op1fc": "CelebA-HQ, blur then clip", "op1bq": "bedroom, blur then quantise", "op1bc": "bedroom, blur then clip"}
for tag, key, cfg, e, n in J: print(f"| {NM[tag]} | {score(f'{tag}test_zband8_{key}_deblur_nl', n)[3]} | {PREV[tag]} |", flush=True)
