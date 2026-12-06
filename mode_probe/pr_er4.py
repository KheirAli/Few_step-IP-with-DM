"""Unmasked phase retrieval with the new start: predictor, then 200 plain alternating passes (magnitude, then support and range), FFTs only.  Full protocol (run from PnP-CM/):
combination weights refitted on generated images; scored on generated images 128:176 and the 107 test images (one noise draw).  Also the predictor-in-the-fit start
with its total-variation loop replaced by the same 200 plain passes."""
exec(open("../mode_probe/abl_common.py").read())
tv0 = lambda ex, add="": " ".join(t for t in ex.split() if not t.startswith(("PRD_TV=", "PRD_NET="))) + " PRD_TV=0 PRD_CLASSIC=er PRD_CLN=200 PRD_NET=v4k8" + add
d4 = FINAL["pr_unmasked_noniter_4"][1]; n4 = FINAL["pr_unmasked_4"][1]; n8 = FINAL["pr_unmasked_8"][1]; d8 = " ".join(t for t in d4.split() if not t.startswith(("SIGS=", "SIGPOS=", "SIGTOLD="))) + " SIGS=" + ",".join(f"{v:.4f}" for v in gs(1.0, 8))
V = {"retrained predictor (tuning faces excluded) + 200 plain passes, 4 calls": (4, tv0(d4), "25.54/0.335"), "the same, 8 calls": (8, tv0(d8), "26.63/0.299"),
     "+ phase search in the data step (10 passes), 4 calls": (4, tv0(d4, " PRD_INNER=10"), "25.54/0.335"), "+ phase search in the data step, 8 calls": (8, tv0(d8, " PRD_INNER=10"), "26.63/0.299")}
jobs = []
for i, (name, (N, ex, _)) in enumerate(V.items()):
    jobs.append(lambda i=i, N=N, ex=ex: launch(f"p4G{i}", f"pr4{i}", f"deblur_nl {ex}", nstep=N, test=GEN, sh="128:152 152:176", g0=4 * i))
    jobs.append(lambda i=i, N=N, ex=ex: launch(f"p4T{i}", f"pr4{i}", f"deblur_nl {ex}", nstep=N, g0=4 * i + 2))
pool(jobs, 8)
print("| Version | Generated images (48) | Test (107, one noise draw) | Previous test result (one draw) | Test time per image |\n|---|---|---|---|---|", flush=True)
for i, (name, (N, ex, prev)) in enumerate(V.items()):
    T = []
    for f in glob.glob(f"{L}/exp_fin_p4T{i}test_zband8_pr4{i}_deblur_nl_s*/stats.json"): T += [s_["time_total"] for s_ in json.load(open(f))[2:]]
    print(f"| {name} | {score(f'p4G{i}test_zband8_pr4{i}_deblur_nl', 48)[3]} | {score(f'p4T{i}test_zband8_pr4{i}_deblur_nl', 107)[3]} | {prev} | {np.median(T):.2f} s (shared GPU) |" if T else f"| {name} | missing |", flush=True)
