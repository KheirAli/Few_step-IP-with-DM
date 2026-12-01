"""Component ablation on the FINAL one-solve configurations (CelebA-HQ, 107 test images; run from PnP-CM/). Each arm changes ONE component; schedule kept;
combination weights refitted on 128 generated images for the arm.
  full: ours | white: white noise instead of the tilt | none: no combination | scalar: scalar weights over model outputs (LLE) | bands: 8 bands without the data-fit term"""
exec(open("../mode_probe/abl_common.py").read())
jobs = []; g = 0
for name in TASKS:
    deg, ex, w, n, key = FINAL[name]
    jobs.append(lambda name=name, deg=deg, ex=ex, n=n, key=key, g=g: launch(f"abW{name}", key, f"{deg} {ex} TILT=0", nstep=n, g0=g)); g += 2
    jobs.append(lambda name=name, deg=deg, ex=ex, n=n, key=key, g=g: launch(f"abS{name}", key, f"{deg} {ex}", modes="scalar band8", nstep=n, g0=g)); g += 2
    jobs.append(lambda name=name, deg=deg, ex=ex: direct(f"abN{name}test_none_x_{deg}", deg, ex, TEST, ["0:54", "54:107"]))
pool(jobs, int(os.environ.get("MAXP", "12")))
FULL = {"sr_bicubic": "28.28/0.297", "deblur_gauss": "29.69/0.273", "inpainting": "29.98/0.205", "deblur_nl": "26.25/0.337", "hdr": "26.42/0.268", "quant": "31.33/0.177", "onebit": "29.56/0.227", "gamma": "33.22/0.147", "blurclip": "24.67/0.387",
        "ct30": "30.03/0.223", "ct60": "32.25/0.171", "jpeg": "27.38/0.324", "blurq": "26.90/0.349", "mri4": "31.42/0.189", "mri8": "27.89/0.293", "ctnl30": "27.47/0.292", "ctnl60": "28.73/0.254", "prmask": "28.19/0.276", "cdp2": "34.45/0.126", "pr_unmasked_noniter_4": "23.63/0.377"}
print("| Task | Full (ours) | White noise (no tilt) | No combination | Scalar weights (LLE) | 8 bands, no data-fit term |\n|---|---|---|---|---|---|", flush=True)
for name in TASKS:
    deg, ex, w, n, key = FINAL[name]
    print(f"| {name} | {FULL.get(name, '?')} | {score(f'abW{name}test_zband8_{key}_{deg}', 107)[3]} | {score(f'abN{name}test_none_x_{deg}', 107)[3]} | {score(f'abS{name}test_scalar_{key}_{deg}', 107)[3]} | {score(f'abS{name}test_band8_{key}_{deg}', 107)[3]} |", flush=True)
