"""Is the model call a contraction on the inputs the solver actually gives it?  (run from PnP-CM/)  For each task, at each of the 4 steps, the largest singular value of
the consistency model's Jacobian at its real input (power iteration, 12 rounds) and its gain on a random direction.  6 tuning faces per task, final configurations."""
exec(open("../mode_probe/abl_common.py").read()); RL = os.path.realpath(L)
T = os.environ.get("TASKS", "sr_bicubic deblur_gauss inpainting jpeg hdr quant onebit gamma ct30 mri8 ctnl30 blurclip prmask cdp2 pr_unmasked_4").split()
jobs = [(lambda t=t: direct(f"cj_{t}", FINAL[t][0], FINAL[t][1] + f" CMJAC=1 PROBEDIR={RL}/cmjac_{t}", GEN, ["128:134"])) for t in T if len(glob.glob(f"{RL}/cmjac_{t}/jac_*.json")) < 6]; pool(jobs, 16); os.system(f"rm -rf {L}/exp_fin_cj_*")
print("| Task | told noise level per step | largest singular value of the model Jacobian per step | gain on a random direction per step | product of the largest values |\n|---|---|---|---|---|", flush=True)
for t in T:
    P_ = [json.load(open(f)) for f in glob.glob(f"{RL}/cmjac_{t}/jac_*.json")]
    if not P_: print(f"| {t} | missing |", flush=True); continue
    A = np.array(P_); sv = A[:, :, 0].mean(0); av = A[:, :, 1].mean(0); lv = A[:, :, 2].mean(0)
    print(f"| {t} | " + " ".join(f"{v:.2f}" for v in lv) + " | " + " ".join(f"{v:.2f}" for v in sv) + " | " + " ".join(f"{v:.2f}" for v in av) + f" | {np.prod(sv):.3f} (max over images of any step: {A[:, :, 0].max():.2f}) |", flush=True)
