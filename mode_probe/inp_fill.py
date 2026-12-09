"""Inpainting with the vectorised fill as the start (LINSTART=nblur) in place of the slow median fill: full protocol on both datasets, and the time of the start.  Run from PnP-CM/."""
import time
exec(open("../mode_probe/abl_common.py").read())
src = open(f"{L}/clean_protocol.py").read(); exec(src[src.index("LIN = ["):src.index("PREV = {")])
sgc = lambda c: f"SIGS={','.join(f'{v:.4f}' for v in c['sig'])} SIGPOS=0,1,2,3 SIGTOLD={c['told']}"
bex = [(d, e) for n, d, e, b in CAND["inpainting"] if n == "plain"][0][1] + " " + sgc(json.load(open(f"{L}/sched_cd2_bedinpainting__plain.json"))["4"])
bed = dict(DSET="bedroom", MEANFACE="mean_bed_gen.pt", CALDATA=f"{L}/data_bedgen", TESTDATA=f"{L}/data_bed", TESTSH="0:29 29:58")
ps = [subprocess.Popen(["bash", f"{L}/launch_llewd.sh"], env=dict(os.environ, TAG=tag, KEY="inpainting", CFGSTR=f"inpainting {ex} LINSTART=nblur", NSTEP="4", MODES="zband8", CALSH="0:64 64:128", NGPU="8", PAR="2", GOFF=str(g), **e), stdout=open(f"{L}/logs_x/launch_{tag}.log", "w"), stderr=subprocess.STDOUT, cwd=L)
      for tag, ex, e, g in (("ifF", FINAL["inpainting"][1], {}, 0), ("ifB", bex, bed, 4))]
[p.wait() for p in ps]
print("| Dataset | Median fill (table) | Vectorised fill |\n|---|---|---|", flush=True)
print(f"| CelebA-HQ | 29.98/0.205 | {score('ifFtest_zband8_inpainting_inpainting', 107)[3]} |"); print(f"| LSUN bedroom | 26.82/0.263 | {score('ifBtest_zband8_inpainting_inpainting', 58)[3]} |", flush=True)
