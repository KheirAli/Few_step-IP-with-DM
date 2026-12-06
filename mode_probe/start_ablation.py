"""ABLATION: a trained start model for every task (run from PnP-CM/).  Phases (each skipped if its output exists):
 1 dump   : image after the first data step + truth, for 8000 bank samples (training), the 107 test faces and tuning faces 128:176
 2 train  : one small U-Net per task (start_train.py); scores the network alone
 3 tune   : network as the start of our loop on tuning faces, with the task's schedule scaled by 1, 0.5, 0.25 (no combination) -> keep the best
 4 final  : full protocol (band-combination weights refitted on tuning faces 0:128, 107 test faces, one noise draw)"""
exec(open("../mode_probe/abl_common.py").read())
T = [t for t in os.environ.get("TASKS", "sr_bicubic deblur_gauss inpainting jpeg deblur_nl hdr quant onebit gamma blurq blurclip ct60 ct30 ctnl60 ctnl30 mri4 mri8 prmask cdp2").split()]
RL = os.path.realpath(L); BK = f"{L}/data_bank8k"; PH = os.environ.get("PHASES", "1234")
if not os.path.isdir(BK):
    X = torch.load(f"{L}/bank64k/part_0.pt"); d = f"{BK}/celeba_hq/celeba_hq"; os.makedirs(d)
    for i, x in enumerate(X): Image.fromarray(x.permute(1, 2, 0).numpy()).save(f"{d}/{i:05d}.png")
    del X
def scale(ex, f):
    return " ".join(("SIGS=" + ",".join(f"{float(v) * f:.4f}" for v in tk[5:].split(","))) if tk.startswith("SIGS=") else tk for tk in ex.split())
if "1" in PH:
    jobs = []
    for t in T:
        if os.path.exists(f"{L}/startnet_{t}.pt") or len(glob.glob(f"{L}/dump_tr_{t}/*.pt")) >= 8000: continue
        deg, ex = FINAL[t][0], FINAL[t][1]
        jobs.append(lambda t=t, deg=deg, ex=ex: direct(f"dmp_{t}", deg, ex + f" STARTX=dump DUMPDIR={RL}/dump_tr_{t}", BK, [f"{a}:{a + 1000}" for a in range(0, 8000, 1000)]))
    for t in T:
        if len(glob.glob(f"{L}/dump_te_{t}/*.pt")) >= 107 and len(glob.glob(f"{L}/dump_tu_{t}/*.pt")) >= 48: continue
        deg, ex = FINAL[t][0], FINAL[t][1]
        jobs.append(lambda t=t, deg=deg, ex=ex: direct(f"dmpe_{t}", deg, ex + f" STARTX=dump DUMPDIR={RL}/dump_te_{t}", TEST, ["0:107"]) + direct(f"dmpu_{t}", deg, ex + f" STARTX=dump DUMPDIR={RL}/dump_tu_{t}", GEN, ["128:176"]))
    pool(jobs, 24); os.system(f"rm -rf {L}/exp_fin_dmp_* {L}/exp_fin_dmpe_* {L}/exp_fin_dmpu_*")
    print("dumps:", {t: len(glob.glob(f"{L}/dump_tr_{t}/*.pt")) for t in T}, flush=True)
if "2" in PH:
    jobs = [(lambda t=t: [subprocess.Popen(["bash", f"{L}/gpurun.sh", f"{L}/logs_x/sttrain_{t}.out", P, f"{L}/start_train.py", t], env=dict(os.environ, MINFREE="16000"))]) for t in T if not os.path.exists(f"{L}/startnet_{t}.json")]
    pool(jobs, 7)
    for t in T:
        if os.path.exists(f"{L}/startnet_{t}.json"): os.system(f"rm -rf {L}/dump_tr_{t}")
if "3" in PH:
    jobs = []
    for t in T:
        deg, ex = FINAL[t][0], FINAL[t][1]
        for f in (1, 0.5, 0.25):
            if not glob.glob(f"{L}/logs_x/stu_{t}_{f}_128.out"): jobs.append(lambda t=t, deg=deg, ex=ex, f=f: direct(f"stu_{t}_{f}", deg, scale(ex, f) + f" STARTX=net NETFILE={RL}/startnet_{t}.pt", GEN, ["128:176"]))
    pool(jobs, 20); os.system(f"rm -rf {L}/exp_fin_stu_*")
def logps(tag):
    try: return float([l for l in open(f"{L}/logs_x/{tag}_128.out") if "Total Average PSNR" in l][-1].split()[-1])
    except Exception: return float("nan")
best = {t: max((1, 0.5, 0.25), key=lambda f: (lambda v: -1e9 if v != v else v)(logps(f"stu_{t}_{f}"))) for t in T}
if "4" in PH:
    jobs = []
    for i, t in enumerate(T):
        deg, ex = FINAL[t][0], FINAL[t][1]
        if score(f"sab{t}test_zband8_sab{t}_{deg}", 107)[2] < 107: jobs.append(lambda i=i, t=t, deg=deg, ex=ex: launch(f"sab{t}", f"sab{t}", f"{deg} {scale(ex, best[t])} STARTX=net NETFILE={RL}/startnet_{t}.pt", nstep=FINAL[t][3], g0=i))
    pool(jobs, 5)
print("| Task | Tuning faces, no combination: ours | + trained start (schedule x1 / x0.5 / x0.25) | TEST: network alone | TEST: trained start + ours (full protocol) | schedule used |\n|---|---|---|---|---|---|", flush=True)
for t in T:
    try: R = json.load(open(f"{L}/startnet_{t}.json")); alone = f"{R['test']['net_psnr']:.2f}/{R['test']['net_lpips']:.3f} (input {R['test']['in_psnr']:.2f})"
    except Exception: alone = "missing"
    print(f"| {t} | {logps(f'sc_{t}_n'):.2f} | {logps(f'stu_{t}_1'):.2f} / {logps(f'stu_{t}_0.5'):.2f} / {logps(f'stu_{t}_0.25'):.2f} | {alone} | {score(f'sab{t}test_zband8_sab{t}_{FINAL[t][0]}', 107)[3]} | x{best[t]} |", flush=True)
