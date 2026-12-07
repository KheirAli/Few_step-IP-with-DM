"""The tasks that are NOT one closed-form step (linear map not distance-preserving, or a learned operator) written as TWO closed-form pieces and run with 10 passes of the
two pieces per model call.  Full protocol on both datasets (weights refitted on generated images, test set once), then wall clock on one GPU, one image at a time,
for 1 pass and 10 passes.  Run from PnP-CM/."""
import subprocess, os, glob, re, json, time, sys, numpy as np, torch
from PIL import Image
exec(open("../mode_probe/abl_common.py").read())
src = open(f"{L}/clean_protocol.py").read(); exec(src[src.index("LIN = ["):src.index("PREV = {")])
cb = json.load(open(f"{L}/clean_protocol_choicesbed.json")); sgc = lambda c: f"SIGS={','.join(f'{v:.4f}' for v in c['sig'])} SIGPOS=0,1,2,3 SIGTOLD={c['told']}"
bed = dict(DSET="bedroom", MEANFACE="mean_bed_gen.pt", CALDATA=f"{L}/data_bedgen", TESTDATA=f"{L}/data_bed", TESTSH="0:29 29:58")
nd = lambda ex, k: " ".join(t for t in ex.split() if not t.startswith(k))
base8 = {t: nd(nd(FINAL.get(t + "_8pass", FINAL[t])[1], "SPLIT_N="), "SPLIT_MU=") for t in ("blurq", "blurclip")}
dn_b = [(d, e) for n, d, e, b in CAND["deblur_nl"] if n == "plain"][0][1] + " " + sgc(json.load(open(f"{L}/sched_cd2_beddeblur_nl__plain.json"))["4"])
x_ = json.load(open(f"{L}/sched_cfg_extra.json"))["prmask__p2_0.1_plain"]; pm_b = f"{x_[1]} {sgc(json.load(open(f'{L}/sched_cd2_prmask__p2_0.1_plain.json'))['4'])}"
# (tag, key, deg, env string for ONE pass, extra for TEN passes, launch env, n test, table value)
J = [("tpfq", "blurq", "deblur_nl", base8["blurq"] + " SPLIT_N=1 SPLIT_MU=8", "SPLIT_N=10", {}, 107, "26.90/0.349 (8 passes)"),
     ("tpfc", "blurclip", "deblur_nl", base8["blurclip"] + " SPLIT_N=1 SPLIT_MU=8", "SPLIT_N=10", {}, 107, "24.67/0.387 (8 passes)"),
     ("tpfn3", "ctnl30", "deblur_nl", FINAL["ctnl30"][1], "CTNL_N=10", {}, 107, "27.47/0.292 (1 pass)"), ("tpfn6", "ctnl60", "deblur_nl", FINAL["ctnl60"][1], "CTNL_N=10", {}, 107, "28.73/0.254 (1 pass)"),
     ("tpfm", "prmask", "phase_retrieval", FINAL["prmask"][1], "PR2_N=10", {}, 107, "28.19/0.276 (1 pass)"), ("tpfd", "deblur_nl", "deblur_nl", FINAL["deblur_nl"][1], "MEC_N=10", {}, 107, "26.25/0.337 (1 pass)"),
     ("tpbq", "blurq", "deblur_nl", f"NEWOP=blurq SPLIT_EV=0.3 {sgc(cb['blurq'])} SPLIT_N=1 SPLIT_MU=8", "SPLIT_N=10", bed, 58, "23.90/0.410 (8 passes)"),
     ("tpbc", "blurclip", "deblur_nl", f"NEWOP=blurclip SPLIT_EV=0.3 {sgc(cb['blurclip'])} SPLIT_N=1 SPLIT_MU=8", "SPLIT_N=10", bed, 58, "22.60/0.442 (8 passes)"),
     ("tpbn3", "ctnl30", "deblur_nl", FINAL["ctnl30"][1], "CTNL_N=10", bed, 58, "24.10/0.380 (1 pass)"), ("tpbn6", "ctnl60", "deblur_nl", FINAL["ctnl60"][1], "CTNL_N=10", bed, 58, "25.46/0.319 (1 pass)"),
     ("tpbm", "prmask", "phase_retrieval", pm_b, "PR2_N=10", bed, 58, "25.37/0.346 (1 pass, signs fixed by the truth)"), ("tpbd", "deblur_nl", "deblur_nl", dn_b, "MEC_N=10", bed, 58, "24.00/0.400 (1 pass)")]
ten = lambda ex, add: " ".join(t for t in ex.split() if t.split("=")[0] not in ("SPLIT_N", "SPLIT_MU", "CTNL_N")) + " " + add
if "run" in sys.argv[1:] or not sys.argv[1:]:
    jobs = [(lambda i=i, j=j: [subprocess.Popen(["bash", f"{L}/launch_llewd.sh"], env=dict(os.environ, TAG=j[0], KEY=j[1], CFGSTR=f"{j[2]} {ten(j[3], j[4])}", NSTEP="4", MODES="zband8", CALSH="0:64 64:128", NGPU="8", PAR="2", GOFF=str(i), **j[5]), stdout=open(f"{L}/logs_x/launch_{j[0]}.log", "w"), stderr=subprocess.STDOUT, cwd=L)]) for i, j in enumerate(J) if score(f"{j[0]}test_zband8_{j[1]}_{j[2]}", j[6])[2] < j[6]]
    pool(jobs, 6)
print("| Dataset | Task | 10 passes of the two pieces | Table row |\n|---|---|---|---|", flush=True)
for j in J: print(f"| {'bedroom' if j[5] else 'CelebA-HQ'} | {j[1]} | {score(f'{j[0]}test_zband8_{j[1]}_{j[2]}', j[6])[3]} | {j[7]} |", flush=True)
# ---- wall clock, CelebA-HQ configurations, one image at a time on the least-used GPU: 1 pass against 10 passes (no band combination file -> same cost, it is a few FFTs)
G = os.environ.get("TGPU") or subprocess.run("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n -k3 -n | head -1 | cut -d, -f1", shell=True, capture_output=True, text=True).stdout.strip()
util = lambda: subprocess.run(f"nvidia-smi -i {G} --query-gpu=utilization.gpu --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.strip()
def tm(tag, deg, ex):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=G, DATA=os.path.realpath(TEST), SHARD="0:12", SAMPLE_SEED="1", RESTART="never", NOISE="white", NOLOG="1", MODE="unified", TILT="0.5", OMP_NUM_THREADS="4"); env.update(dict(kv.split("=", 1) for kv in ex.split()))
    subprocess.run([P, f"{L}/unified.py", f"fin_{tag}", f"--deg={deg}"], env=env, stdout=open(f"{L}/logs_x/{tag}.out", "w"), stderr=subprocess.STDOUT); f = glob.glob(f"{L}/exp_fin_{tag}_s0/stats.json"); S = json.load(open(f[0]))[2:] if f else []
    subprocess.run(f"rm -rf {L}/exp_fin_{tag}_s0", shell=True); return (float(np.median([s["time_total"] for s in S])), float(np.median([s["time"] for s in S]))) if S else (float("nan"), float("nan"))
print(f"\n| Task (CelebA-HQ) | 1 pass: total s / image (loop only) | 10 passes: total s / image (loop only) | GPU {G}, other load before the run |\n|---|---|---|---|", flush=True)
d4 = FINAL["pr_unmasked_4"][1]; d8 = FINAL["pr_unmasked_8"][1]; nin = lambda ex: " ".join(t for t in ex.split() if not t.startswith("PRD_INNER="))
TT = [(j[1], j[2], j[3], ten(j[3], j[4])) for j in J if not j[5]] + [("unmasked PR, 4 calls", "deblur_nl", nin(d4), nin(d4) + " PRD_INNER=10"), ("unmasked PR, 8 calls", "deblur_nl", nin(d8), nin(d8) + " PRD_INNER=10")]
for k, (name, deg, e1, e10) in enumerate(TT):
    u = util(); a = tm(f"tt1_{k}", deg, e1); b = tm(f"tt10_{k}", deg, e10); print(f"| {name} | {a[0]:.2f} ({a[1]:.2f}) | {b[0]:.2f} ({b[1]:.2f}) | {u}% |", flush=True)
