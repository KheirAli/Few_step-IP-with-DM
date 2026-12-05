"""Unmasked phase retrieval (CelebA-HQ, predictor-in-the-fit start): feeding the 4-call output back into the sampler, as longer schedules whose combination weights
are fitted for every step on generated images.  Run from PnP-CM/.  Scored on generated images 128:176 and on the 107 test images (one noise draw)."""
exec(open("../mode_probe/abl_common.py").read())
deg, ex, w, n, key = FINAL["pr_unmasked_4"]; base = " ".join(t for t in ex.split() if not t.startswith(("SIGS=", "SIGPOS=", "SIGTOLD="))); s4 = [1.8, 0.3107, 0.1738, 0.09]; f = lambda v: ",".join(f"{x:.4f}" for x in v)
V = {"4 calls (table row)": (4, f"SIGS={f(s4)} SIGPOS=0,1,2,3 SIGTOLD=1.0"), "8 calls: the 4-call schedule twice": (8, f"SIGS={f(s4 + s4)} SIGTOLD=1.0"),
     "8 calls: 4-call schedule, then 4 low-noise refinements": (8, f"SIGS={f(s4 + [0.3107, 0.1738, 0.09, 0.09])} SIGTOLD=1.0"), "8 calls: geometric 1.5 -> 0.03 (table row)": (8, f"SIGS={f(gs(1.5, 8))}"),
     "12 calls: the 4-call schedule three times": (12, f"SIGS={f(s4 * 3)} SIGTOLD=1.0"), "16 calls: geometric 1.5 -> 0.03": (16, f"SIGS={f(gs(1.5, 16))}")}
jobs = []
for i, (name, (N, sch)) in enumerate(V.items()):
    jobs.append(lambda i=i, N=N, sch=sch: launch(f"rfG{i}", f"pru{i}", f"{deg} {base} {sch}", nstep=N, test=GEN, sh="128:152 152:176", g0=4 * i))
    jobs.append(lambda i=i, N=N, sch=sch: launch(f"rfT{i}", f"pru{i}", f"{deg} {base} {sch}", nstep=N, g0=4 * i + 2))
pool(jobs, 12)
print("| Schedule | Generated images (48) | Test images (107, one noise draw) |\n|---|---|---|", flush=True)
for i, name in enumerate(V): print(f"| {name} | {score(f'rfG{i}test_zband8_pru{i}_{deg}', 48)[3]} | {score(f'rfT{i}test_zband8_pru{i}_{deg}', 107)[3]} |", flush=True)
