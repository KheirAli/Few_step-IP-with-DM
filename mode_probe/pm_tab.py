"""EMPIRICAL posterior mean, no Gaussian assumption (run from PnP-CM/): E[x | anchor value, measured value] tabulated per step on generated images, for the pointwise
tasks HDR, quantisation, tone curve and one-bit.  Tables are built step by step on generated images 0:96 (each step with the earlier tables in place and the final
combination weights), then the combination is refitted, the result is scored on generated images 128:176 next to the final method, and the 107 test images are run once."""
exec(open("../mode_probe/abl_common.py").read())
T = ["hdr", "quant", "gamma", "onebit"]; rm = lambda ex, toks: " ".join(t for t in ex.split() if not any(t.startswith(k + "=") for k in toks))
def build(t):
    deg, ex, w, n, key = FINAL[t]; f = os.path.realpath(f"{L}/cal/pmtab_{t}.pt")
    if os.path.exists(f): os.remove(f)
    for k in range(4):
        [p.wait() for p in direct(f"ptC{t}{k}", deg, f"{ex} PMTAB={f} PMTABCAL={k} LLE={os.path.realpath(L + '/lle/' + w)}", GEN, ["0:96"])]; subprocess.run(f"rm -rf {L}/exp_fin_ptC{t}{k}_s0", shell=True)
import threading
th = [threading.Thread(target=build, args=(t,)) for t in T]; [x.start() for x in th]; [x.join() for x in th]
for t in T:
    d = torch.load(f"{L}/cal/pmtab_{t}.pt"); print(f"PTAB {t}: steps tabulated {sorted(d)}; samples per step {int(d['0'][1].sum())}; bins with at least 30 samples {int((d['0'][1] >= 30).sum())} of {d['0'].shape[1]}", flush=True)
jobs = []
for i, t in enumerate(T):
    deg, ex, w, n, key = FINAL[t]; f = os.path.realpath(f"{L}/cal/pmtab_{t}.pt")
    jobs.append(lambda t=t, deg=deg, ex=ex, key=key, f=f, i=i: launch(f"ptG{t}", key, f"{deg} {ex} PMTAB={f}", test=GEN, sh="128:152 152:176", g0=4 * i))
    jobs.append(lambda t=t, deg=deg, ex=ex, key=key, i=i: launch(f"ptM{t}", key, f"{deg} {ex}", test=GEN, sh="128:152 152:176", g0=4 * i + 2))
pool(jobs, 8)
for t in T: deg, ex, w, n, key = FINAL[t]; print(f"PTSEL {t} on generated images: final method {score(f'ptM{t}test_zband8_{key}_{deg}')[3]} | empirical posterior mean {score(f'ptG{t}test_zband8_{key}_{deg}')[3]}", flush=True)
subprocess.run(f"rm -rf {L}/exp_fin_ptG* {L}/exp_fin_ptM*", shell=True)
pool([lambda t=t, i=i: launch(f"ptT{t}", FINAL[t][4], f"{FINAL[t][0]} {FINAL[t][1]} PMTAB={os.path.realpath(L + '/cal/pmtab_' + t + '.pt')}", g0=2 * i) for i, t in enumerate(T)], 8)
FULL = {"hdr": "26.42/0.268 (minimiser)", "quant": "31.33/0.177 (minimiser)", "gamma": "33.22/0.147 (minimiser)", "onebit": "29.56/0.227 (Gaussian posterior mean)"}
print("| Task | Final method | Empirical posterior mean (table from generated images) |\n|---|---|---|", flush=True)
for t in T: deg, ex, w, n, key = FINAL[t]; print(f"| {t} | {FULL[t]} | {score(f'ptT{t}test_zband8_{key}_{deg}', 107)[3]} |", flush=True)
