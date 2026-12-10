"""START-MEMORY PROBE for every task (run from PnP-CM/): measures, per octave band and step, the data-step gain a_b (no model call) and the model gain d_b on the real
system, with the final configuration (no band combination), 8 tuning faces.  From them:
  Gamma_b = prod_n a_b(n) d_b(n)                      predicted memory of the start in band b
  start share = sum_b Gamma_b^2 e0_b / sum_b e0_b     fraction of the first anchor's error energy that the loop cannot remove (e0 = error spectrum of the first anchor)
  floor       = 10 log10(4 / sum_b Gamma_b^2 e0_b)    PSNR ceiling implied by the start alone
Compared with what was measured: the gain from starting at the true image."""
exec(open("../mode_probe/abl_common.py").read()); RL = os.path.realpath(L)
T = "sr_bicubic deblur_gauss inpainting jpeg deblur_nl hdr quant onebit gamma blurq blurclip ct60 ct30 ctnl60 ctnl30 mri4 mri8 prmask cdp2 pr_unmasked_4".split()
TRUE = {"sr_bicubic": 0.01, "deblur_gauss": 0.47, "inpainting": 1.58, "jpeg": -0.40, "deblur_nl": 1.63, "hdr": -1.32, "quant": 0.39, "onebit": -1.94, "gamma": 0.17, "blurq": 0.90, "blurclip": -1.16, "ct60": -0.25, "ct30": -0.24, "ctnl60": -0.80, "ctnl30": -0.25, "mri4": -0.01, "mri8": 0.74, "prmask": 2.79, "cdp2": 0.31, "pr_unmasked_4": 3.6}
todo = [t for t in T if len(glob.glob(f"{RL}/probe_{t}/*.json")) < 8]
jobs = [(lambda t=t: direct(f"sp_{t}", FINAL[t][0], FINAL[t][1] + f" STARTPROBE=1 PROBEDIR={RL}/probe_{t}", GEN, ["128:136"])) for t in todo]; pool(jobs, 20); os.system(f"rm -rf {L}/exp_fin_sp_*")
print("| Task | data-step gain a, bands 0-7 (first step) | model gain d, bands 0-7 (first step) | start memory Gamma, bands 0-7 | start share | floor (dB) | final error held by the start | measured: true image as start |\n|---|---|---|---|---|---|---|---|", flush=True)
rows = []
for t in T:
    P_ = [json.load(open(f)) for f in glob.glob(f"{RL}/probe_{t}/*.json")]
    if not P_: print(f"| {t} | missing |", flush=True); continue
    a = np.mean([p["a"] for p in P_], 0); d = np.mean([p["d"] for p in P_], 0); e0 = np.mean([p["e_anchor0"] for p in P_], 0); ef = np.mean([p["e_x"][-1] for p in P_], 0)
    G = np.prod(a * d, 0); G = np.minimum(G, 1.0); held = float((G ** 2 * e0).sum()); share = held / max(float(e0.sum()), 1e-12); floor = 10 * np.log10(4 / max(held, 1e-12)); fs = held / max(float(ef.sum()), 1e-12)
    rows.append((t, share, floor, fs, TRUE[t])); f3 = lambda v: " ".join(f"{x:.2f}" for x in v)
    print(f"| {t} | {f3(a[0])} | {f3(d[0])} | {f3(G)} | {share:.3f} | {floor:.1f} | {min(fs, 9.99):.2f} | {TRUE[t]:+.2f} |", flush=True)
from scipy.stats import spearmanr
print("rank correlation of the measured gain from a true start with: start share %.2f | final error held by the start %.2f | floor %.2f (n=%d)" % (spearmanr([r[1] for r in rows], [r[4] for r in rows])[0], spearmanr([r[3] for r in rows], [r[4] for r in rows])[0], spearmanr([r[2] for r in rows], [r[4] for r in rows])[0], len(rows)), flush=True)
