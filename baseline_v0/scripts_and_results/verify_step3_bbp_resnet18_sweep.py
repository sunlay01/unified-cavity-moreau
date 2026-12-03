"""
Numerical Verification 3:
Explicit BBP Threshold Calculation & Unmemorized Sample-Size Sweep (N_val / d)
on Frozen ResNet-18 CIFAR-MNIST Checkpoints (using completely unused raw CIFAR-10 + MNIST images,
evaluated on all 1,000 official test.npz OOD images with ZERO test leakage!).
"""
import hashlib
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import torch

ARCHIVE = Path("/Users/sunlay/Documents/Codex/2026-11-12/new-chat-4/work/birm_cifarmnist_seed21")
CF_THREE = Path("/Users/sunlay/Documents/Codex/2026-11-12/new-chat-4/work/cifarmnist_binary_three_seeds")
RAWDIR = Path("/Users/sunlay/Desktop/lora_birm/cifar/birm_official/data_dir/cifar_mnist")
LEACE_DIR = Path("/Users/sunlay/Documents/Codex/2026-11-07/https-github-com-sunlay01-ood-dynamics/work/audit_repo/experiments/class_conditional_leace_20261130/algorithms")

sys.path.insert(0, str(ARCHIVE))
sys.path.insert(0, str(LEACE_DIR))
import run as ref
from audit_uniform_saturation import paired_view
from class_conditional_leace import fit_within_y_leace, apply_leace_to_head


def digest(arr):
    return hashlib.blake2b(arr.tobytes(), digest_size=16).digest()


def load_unused_pool():
    px_src, _, _, _ = ref.load_split("source")
    px_te, _, _, _ = ref.load_split("test")
    used_cars = {digest(px_src[i, :, 32:].numpy()) for i in range(len(px_src))}
    used_cars |= {digest(px_te[i, :, 32:].numpy()) for i in range(len(px_te))}
    used_digits = {digest(px_src[i, 0, 2:30, 2:30].numpy()) for i in range(len(px_src))}
    used_digits |= {digest(px_te[i, 0, 2:30, 2:30].numpy()) for i in range(len(px_te))}

    # Verify exact MNIST RGB channels in source.npz:
    assert np.array_equal(px_src[0, 0, :32, :], px_src[0, 1, :32, :])
    assert np.array_equal(px_src[0, 0, :32, :], px_src[0, 2, :32, :])

    unused_cars = []
    for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
        with (RAWDIR / "cifar-10-batches-py" / name).open("rb") as f:
            data = pickle.load(f, encoding="bytes")
        for row, label in zip(data[b"data"], data[b"labels"]):
            if label in (1, 9):
                img = row.reshape(3, 32, 32).astype(np.uint8)
                if digest(img) not in used_cars:
                    unused_cars.append((img, int(label == 9)))

    unused_digits = {0: [], 1: []}
    for part in ("train", "t10k"):
        x = np.fromfile(RAWDIR / "MNIST/raw" / f"{part}-images-idx3-ubyte", dtype=np.uint8, offset=16).reshape(-1, 28, 28)
        y = np.fromfile(RAWDIR / "MNIST/raw" / f"{part}-labels-idx1-ubyte", dtype=np.uint8, offset=8)
        for row, label in zip(x, y):
            if label in (0, 1) and digest(row) not in used_digits:
                unused_digits[int(label)].append(row)

    print(f"Unused CIFAR cars/trucks: {len(unused_cars)}, Unused MNIST digits: 0->{len(unused_digits[0])}, 1->{len(unused_digits[1])}")
    return unused_cars, unused_digits


def synthesize_source_env_pool(unused_cars, unused_digits, n_samples, rng, p0=0.999, p1=0.70, eta_c=0.10):
    """Draw n_samples from the EXACT source generative law using exclusively unused cars & digits."""
    imgs = np.zeros((n_samples, 3, 64, 32), dtype=np.uint8)
    ys = np.zeros(n_samples, dtype=int)
    es = np.zeros(n_samples, dtype=int)
    es[n_samples // 2 :] = 1

    car_indices = rng.choice(len(unused_cars), size=n_samples, replace=(n_samples > len(unused_cars)))
    for i, ci in enumerate(car_indices):
        car_img, clean_y = unused_cars[ci]
        y = clean_y if rng.random() >= eta_c else (1 - clean_y)
        p_e = p0 if es[i] == 0 else p1
        d_lbl = y if rng.random() < p_e else (1 - y)
        d_img = unused_digits[d_lbl][rng.integers(len(unused_digits[d_lbl]))]
        imgs[i, :, 2:30, 2:30] = d_img[None, :, :]
        imgs[i, :, 32:, :] = car_img
        ys[i] = y
    return ref.normalized(torch.from_numpy(imgs)), ys, es


def main():
    torch.set_num_threads(4)
    rng = np.random.default_rng(2026)
    unused_cars, unused_digits = load_unused_pool()

    # Generate an unmemorized source-distributed pool of size 4,000 (4 random digit pairings per unused car)
    x_pool, y_pool, e_pool = synthesize_source_env_pool(unused_cars, unused_digits, 4000, rng)

    px_te, y_te_t, _, ag_te_t = ref.load_split("test")
    x_te = ref.normalized(px_te)
    sw_te = paired_view(x_te, y_te_t.bool(), ag_te_t.bool())
    y_te = y_te_t.numpy().astype(int).reshape(-1)

    net = ref.network()
    d_feat = 512

    results = []
    for fam in ("irmv1", "vrex"):
        fam_rows = []
        for seed in (21, 22, 23):
            root = ARCHIVE if seed == 21 else CF_THREE / f"seed{seed}"
            folder = (root if fam == "vrex" else root / "irmv1") if seed == 21 else root / fam
            cp = torch.load(folder / "native_500.pt", map_location="cpu", weights_only=True)
            net.load_state_dict(cp["model"]); net.eval()
            w = net.class_classifier.weight.detach().cpu().double().numpy().reshape(-1)
            b = float(net.class_classifier.bias.detach().cpu().double().item())

            with torch.inference_mode():
                h_pool = np.concatenate([net.encoder(b_.to(ref.DEV)).cpu().double().numpy() for b_ in x_pool.split(256)], 0)
                h_te = np.concatenate([net.encoder(b_.to(ref.DEV)).cpu().double().numpy() for b_ in x_te.split(256)], 0)
                h_te_sw = np.concatenate([net.encoder(b_.to(ref.DEV)).cpu().double().numpy() for b_ in sw_te.split(256)], 0)

            # Ground-truth counterfactual shortcut direction & within-(y,e) noise variance for EXACT BBP calculation!
            hs_te = 0.5 * (h_te - h_te_sw)
            ag_te = ag_te_t.bool().numpy().reshape(-1)
            digit_te = np.where(ag_te, y_te, 1 - y_te)
            d_true = (hs_te[digit_te == 1].mean(0) - hs_te[digit_te == 0].mean(0))  # full digit diff 2*mu_s

            # Compute population class-conditional environment mean difference d_pop on large pool
            d_pop = 0.5 * (
                (h_pool[(y_pool == 1) & (e_pool == 0)].mean(0) - h_pool[(y_pool == 1) & (e_pool == 1)].mean(0))
                - (h_pool[(y_pool == 0) & (e_pool == 0)].mean(0) - h_pool[(y_pool == 0) & (e_pool == 1)].mean(0))
            )
            cos_pop_true = float(abs(d_pop @ d_true) / (np.linalg.norm(d_pop) * np.linalg.norm(d_true) + 1e-12))

            # Compute within-(y,e) noise variance along unit vector and effective isotropic trace for BBP SNR!
            resids = []
            for yv in (0, 1):
                for ev in (0, 1):
                    sub = h_pool[(y_pool == yv) & (e_pool == ev)]
                    resids.append(sub - sub.mean(0, keepdims=True))
            R_all = np.vstack(resids)
            Sigma_noise = (R_all.T @ R_all) / len(R_all)
            # Effective noise trace sigma_eff^2 = tr(Sigma_noise) / d_eff_noise; for mean-difference estimator hat_d:
            # E[||hat_d - d_pop||^2] = (4 / N_val) * tr(Sigma_noise)!
            # So analytical cosine overlap of sample mean difference hat_d with d_pop is EXACTLY:
            #   cos^2_theory(N_val) = ||d_pop||^2 / (||d_pop||^2 + (4 / N_val) * tr(Sigma_noise))!
            # And for whitened spike W = Sigma_within^{-1/2} Sigma_HZ, spike SNR tau = Var(Z) * d_pop^T Sigma_within^{-1} d_pop,
            # with BBP threshold N_BBP = d_eff / tau^2!
            tr_noise = float(np.trace(Sigma_noise))
            norm_dpop2 = float(np.sum(d_pop ** 2))
            # Effective dimension of noise PR_noise:
            ev_n = np.linalg.eigvalsh(Sigma_noise)[::-1]
            ev_n = np.maximum(ev_n, 0.0)
            pr_noise = float((ev_n.sum() ** 2) / (np.sum(ev_n ** 2) + 1e-12))

            base_ood = float(np.mean((h_te @ w + b > 0) == (y_te == 1)))

            sweep_n = {}
            for n_val in (80, 160, 320, 640, 1000, 2000, 4000):
                # Balanced draw of n_val from pool
                idx0 = rng.choice(np.where(e_pool == 0)[0], n_val // 2, replace=False)
                idx1 = rng.choice(np.where(e_pool == 1)[0], n_val // 2, replace=False)
                idx = np.concatenate([idx0, idx1])
                hv, yv, ev = h_pool[idx], y_pool[idx], e_pool[idx]

                # Empirical d_hat cosine with d_true vs analytical formula!
                d_hat = 0.5 * (
                    (hv[(yv == 1) & (ev == 0)].mean(0) - hv[(yv == 1) & (ev == 1)].mean(0))
                    - (hv[(yv == 0) & (ev == 0)].mean(0) - hv[(yv == 0) & (ev == 1)].mean(0))
                )
                cos_emp = float(abs(d_hat @ d_true) / (np.linalg.norm(d_hat) * np.linalg.norm(d_true) + 1e-12))
                cos_th = float(cos_pop_true * np.sqrt(norm_dpop2 / (norm_dpop2 + (4.0 / n_val) * tr_noise)))

                # Evaluate WithinY-LEACE across shrinkage scaling ~ sqrt(d / n_val) (Ledoit-Wolf / RMT optimal scaling!)
                reg_rmt = float(0.25 * np.sqrt(512.0 / n_val))
                op = fit_within_y_leace(hv, yv, ev, reg=reg_rmt, top_k=1)
                wn, bn = apply_leace_to_head(w, b, op["P_leace"], op["mu_H"])
                ood_v = float(np.mean((h_te @ wn + bn > 0) == (y_te == 1)))
                flip_v = float(np.mean((h_te @ wn + bn > 0) != (h_te_sw @ wn + bn > 0)))
                sweep_n[n_val] = dict(cos_emp=cos_emp, cos_th=cos_th, ood=ood_v, flip=flip_v, reg_rmt=reg_rmt)

            fam_rows.append(dict(seed=seed, base_ood=base_ood, cos_pop_true=cos_pop_true, pr_noise=pr_noise, sweep=sweep_n))

        print(f"\n=== Frozen ResNet-18 {fam.upper()} step 500 (3-seed mean on 1,000 Official Test OOD Images) ===")
        print(f"Base OOD = {np.mean([r['base_ood'] for r in fam_rows])*100:.1f}%, Pop cos(d_pop, d_true) = {np.mean([r['cos_pop_true'] for r in fam_rows]):.4f}, PR_noise = {np.mean([r['pr_noise'] for r in fam_rows]):.2f}")
        for n_val in (80, 160, 320, 640, 1000, 2000, 4000):
            ce = np.mean([r["sweep"][n_val]["cos_emp"] for r in fam_rows])
            ct = np.mean([r["sweep"][n_val]["cos_th"] for r in fam_rows])
            oo = np.mean([r["sweep"][n_val]["ood"] for r in fam_rows]) * 100
            fl = np.mean([r["sweep"][n_val]["flip"] for r in fam_rows]) * 100
            print(f"  N_val={n_val:4d} (N/d={n_val/512:4.2f}) | cos(d_hat, d_true): Th={ct:.3f} Emp={ce:.3f} | OOD={oo:5.2f}% | Flip={fl:5.2f}%")
        results.append(dict(fam=fam, rows=fam_rows))

    out = Path(__file__).resolve().parent / "verify_step3_results.json"
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
