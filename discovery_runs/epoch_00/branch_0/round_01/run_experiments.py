"""Blind Short-Experiment & Confound Suite for 2D Moreau, Gate-RF, and Cavity-BBP."""
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROUND_DIR = Path(__file__).resolve().parent
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
BLIND_SEED = 1


def _sample_2d_data(cfg, seed):
    rng = np.random.default_rng(seed)
    n, d_xi = int(cfg["n"]), int(cfg["d_xi"])
    gc, gs = float(cfg["gamma_c"]), float(cfg["gamma_s"])
    p0, p1, eta_c, p_ood = float(cfg["p0"]), float(cfg["p1"]), float(cfg["eta_c"]), float(cfg["p_ood"])
    kappa = float(cfg["kappa_xi"])
    sig = math.sqrt(kappa * n)
    n0 = n // 2
    e = np.array([0] * n0 + [1] * (n - n0))
    y = rng.choice([-1.0, 1.0], size=n)
    s = np.where(rng.random(n) < np.where(e == 0, p0, p1), y, -y)
    yc = np.where(rng.random(n) < eta_c, -y, y)
    xi = rng.normal(0.0, sig / math.sqrt(d_xi), size=(n, d_xi)) if kappa > 0 else np.zeros((n, d_xi))
    X = np.column_stack([gc * yc, gs * s, xi]).astype(np.float32)
    X_sw = np.column_stack([gc * yc, -gs * s, xi]).astype(np.float32)

    n_te = 3000
    y_te = rng.choice([-1.0, 1.0], size=n_te)
    s_te = np.where(rng.random(n_te) < p_ood, y_te, -y_te)
    yc_te = np.where(rng.random(n_te) < eta_c, -y_te, y_te)
    xi_te = rng.normal(0.0, sig / math.sqrt(d_xi), size=(n_te, d_xi)) if kappa > 0 else np.zeros((n_te, d_xi))
    X_te = np.column_stack([gc * yc_te, gs * s_te, xi_te]).astype(np.float32)
    X_te_sw = np.column_stack([gc * yc_te, -gs * s_te, xi_te]).astype(np.float32)
    return dict(X=X, X_sw=X_sw, y=y, yc=yc, s=s, e=e, xi=xi,
                X_te=X_te, X_te_sw=X_te_sw, y_te=y_te, s_te=s_te, xi_te=xi_te, sig=sig)


def run_2d_moreau_batch(configs, seeds=(BLIND_SEED,), width=192, steps=800):
    """Run batched 2-layer fixed-readout ReLU networks sharing (n, d_xi) on MPS/CPU."""
    if not configs:
        return []
    n = int(configs[0]["n"])
    d_xi = int(configs[0]["d_xi"])
    d_in = 2 + d_xi
    B = len(configs) * len(seeds)
    data_list = [_sample_2d_data(cfg, s) for cfg in configs for s in seeds]
    mu_vec = torch.tensor([float(cfg["mu_l2"]) for cfg in configs for _ in seeds], device=DEV, dtype=torch.float32)
    lam_vec = torch.tensor([float(cfg["lam"]) for cfg in configs for _ in seeds], device=DEV, dtype=torch.float32)

    X_b = torch.from_numpy(np.stack([d["X"] for d in data_list])).to(DEV)
    y_b = torch.from_numpy(np.stack([(d["y"] > 0).astype(np.float32) for d in data_list])).to(DEV)
    e0_b = torch.from_numpy(np.stack([(d["e"] == 0).astype(np.float32) for d in data_list])).to(DEV)
    e1_b = 1.0 - e0_b
    n0_b = e0_b.sum(dim=1).clamp_min(1.0)
    n1_b = e1_b.sum(dim=1).clamp_min(1.0)

    torch.manual_seed(BLIND_SEED)
    W = nn.Parameter(torch.randn(B, d_in, width, device=DEV) * (0.1 / math.sqrt(d_in)))
    v = torch.ones(width, device=DEV) / math.sqrt(width)
    v[width // 2 :] = -1.0 / math.sqrt(width)
    opt = torch.optim.Adam([W], lr=5e-3)

    for step in range(steps):
        opt.zero_grad()
        logits = torch.bmm(X_b, W).relu() @ v
        losses = F.binary_cross_entropy_with_logits(logits, y_b, reduction="none")
        r0 = (losses * e0_b).sum(dim=1) / n0_b
        r1 = (losses * e1_b).sum(dim=1) / n1_b
        w_pen = 0.0 if step < 100 else 1.0
        l2_pen = 0.5 * mu_vec * W.square().sum(dim=(1, 2))
        loss = (0.5 * (r0 + r1) + w_pen * lam_vec * (r0 - r1).square() + l2_pen).sum()
        loss.backward()
        opt.step()

    out_per_cfg = []
    with torch.no_grad():
        W_np = W.detach().transpose(1, 2).cpu().double().numpy()
        v_np = v.cpu().double().numpy()
        for ci in range(len(configs)):
            seed_metrics = []
            for si in range(len(seeds)):
                bi = ci * len(seeds) + si
                d = data_list[bi]
                W1 = W_np[bi]
                Xt = torch.from_numpy(d["X"]).to(DEV)
                Xsw = torch.from_numpy(d["X_sw"]).to(DEV)
                Xte = torch.from_numpy(d["X_te"]).to(DEV)
                Xtesw = torch.from_numpy(d["X_te_sw"]).to(DEV)
                Wt = W[bi]
                z_tr = (F.relu(Xt @ Wt) @ v).cpu().double().numpy()
                z_tr_sw = (F.relu(Xsw @ Wt) @ v).cpu().double().numpy()
                z_te = (F.relu(Xte @ Wt) @ v).cpu().double().numpy()
                z_te_sw = (F.relu(Xtesw @ Wt) @ v).cpu().double().numpy()

                y, yc, s, e, xi = d["y"], d["yc"], d["s"], d["e"], d["xi"]
                y_te, s_te = d["y_te"], d["s_te"]
                u_te = 0.5 * (z_te + z_te_sw) * y_te
                s_te_eff = 0.5 * (z_te - z_te_sw) * s_te
                ratio = abs(float(s_te_eff.mean())) / (abs(float(u_te.mean())) + 1e-12)

                u_tr = 0.5 * (z_tr + z_tr_sw)
                s_tr = 0.5 * (z_tr - z_tr_sw)
                m0, m1 = (y == 1) & (e == 0), (y == 1) & (e == 1)
                du_tr = float(u_tr[m0].mean() - u_tr[m1].mean())
                ds_tr = float(s_tr[m0].mean() - s_tr[m1].mean())
                cancel = float(-du_tr / (ds_tr + 1e-12)) if abs(ds_tr) > 1e-4 else 0.0

                conf_m = s != y
                gates_tr = (W1 @ d["X"].T > 0).astype(float)
                nu_logit = (v_np[:, None] * gates_tr * (W1[:, 2:] @ xi.T)).sum(axis=0) * y
                nu_conf = float(nu_logit[(yc == y) & conf_m].mean())
                src_conf_acc = float(np.mean((z_tr[conf_m] > 0) == (y[conf_m] > 0)))
                ood_acc = float(np.mean((z_te > 0) == (y_te > 0)))

                Wp_half, Wm_half = W1[: width // 2], W1[width // 2 :]
                pr_p = float(np.sum(Wp_half ** 2) ** 2 / (np.sum((Wp_half @ Wp_half.T) ** 2) + 1e-12))
                pr_m = float(np.sum(Wm_half ** 2) ** 2 / (np.sum((Wm_half @ Wm_half.T) ** 2) + 1e-12))
                Wp_perp = Wp_half[:, 2:].sum(axis=0) / math.sqrt(width)
                Wm_perp = Wm_half[:, 2:].sum(axis=0) / math.sqrt(width)
                tr_q_proto = float((d["sig"] ** 2 / d_xi) * (np.sum(Wp_perp ** 2) + np.sum(Wm_perp ** 2)))
                tr_q_full = float((d["sig"] ** 2 / d_xi) * 0.5 * np.sum(W1[:, 2:] ** 2))
                l_tr = np.logaddexp(0.0, -y * z_tr)
                r0_emp, r1_emp = float(l_tr[e == 0].mean()), float(l_tr[e == 1].mean())

                seed_metrics.append(dict(
                    ood_acc=ood_acc, ratio_us_uc=ratio, nu_conf=nu_conf,
                    cancel_ratio=cancel, src_conf_acc=src_conf_acc,
                    pr_pos=pr_p, pr_neg=pr_m, tr_q_proto=tr_q_proto,
                    tr_q_full=tr_q_full, r0_minus_r1=r0_emp - r1_emp,
                ))
            avg = {k: float(np.mean([m[k] for m in seed_metrics])) for k in seed_metrics[0]}
            out_per_cfg.append(avg)
    return out_per_cfg


def measure_gate_rf(case):
    obs = case["observable"]
    if case.get("rf_type", "merged") == "disjoint":
        rng = np.random.default_rng(BLIND_SEED)
        torch.manual_seed(BLIND_SEED)
        d_p, width = 64, 256
        mu_s, mu_c = np.zeros(d_p), np.zeros(d_p)
        mu_s[0], mu_c[0] = 1.5, 1.2
        def draw(n, p_al):
            y = rng.choice([-1.0, 1.0], size=n)
            s = np.where(rng.random(n) < p_al, y, -y)
            yc = np.where(rng.random(n) < 0.15, -y, y)
            xi_t = rng.normal(0.0, 1.0 / math.sqrt(d_p), size=(n, d_p))
            xi_b = rng.normal(0.0, 1.0 / math.sqrt(d_p), size=(n, d_p))
            return y, yc, s[:, None] * mu_s + xi_t, mu_s + xi_t, -mu_s + xi_t, yc[:, None] * mu_c + xi_b
        y_tr, _, xt_tr, _, _, xb_tr = draw(3000, 0.85)
        _, yc_te, _, xt_p, xt_m, xb_te = draw(8000, 0.10)
        conv, head = nn.Linear(d_p, width).to(DEV), nn.Linear(width, 1).to(DEV)
        opt = torch.optim.Adam(list(conv.parameters()) + list(head.parameters()), lr=3e-3, weight_decay=1e-4)
        xt_t = torch.from_numpy(xt_tr.astype(np.float32)).to(DEV)
        xb_t = torch.from_numpy(xb_tr.astype(np.float32)).to(DEV)
        yt_t = torch.from_numpy((y_tr > 0).astype(np.float32)).to(DEV)
        for _ in range(300):
            opt.zero_grad()
            h = 0.5 * (F.relu(conv(xt_t)) + F.relu(conv(xb_t)))
            F.binary_cross_entropy_with_logits(head(h).squeeze(-1), yt_t).backward()
            opt.step()
        with torch.no_grad():
            xp = torch.from_numpy(xt_p.astype(np.float32)).to(DEV)
            xm = torch.from_numpy(xt_m.astype(np.float32)).to(DEV)
            xbe = torch.from_numpy(xb_te.astype(np.float32)).to(DEV)
            zp = head(0.5 * (F.relu(conv(xp)) + F.relu(conv(xbe)))).squeeze(-1).cpu().numpy()
            zm = head(0.5 * (F.relu(conv(xm)) + F.relu(conv(xbe)))).squeeze(-1).cpu().numpy()
            dz = 0.5 * (zp - zm)
            return float(0.5 * (dz[yc_te == 1].mean() - dz[yc_te == -1].mean()))

    rng = np.random.default_rng(BLIND_SEED + 7)
    d_p, n_mc = 64, 100000
    ms, mc, b = float(case["ms"]), float(case["mc"]), float(case.get("b", 0.0))
    std_tot, v_scale = float(case["std_tot"]), float(case.get("v_scale", 1.0))
    sig_p = std_tot / math.sqrt(2.0)
    w_top = np.zeros(d_p); w_top[0] = ms; w_top[1] = sig_p
    w_bot = np.zeros(d_p); w_bot[0] = mc; w_bot[1] = sig_p
    x_top_noise = rng.normal(0.0, 1.0, size=(n_mc, d_p))
    x_bot_noise = rng.normal(0.0, 1.0, size=(n_mc, d_p))
    yc = rng.choice([-1.0, 1.0], size=n_mc)
    x_top_p = x_top_noise.copy(); x_top_p[:, 0] = +1.0
    x_top_m = x_top_noise.copy(); x_top_m[:, 0] = -1.0
    x_bot = x_bot_noise.copy(); x_bot[:, 0] = yc
    fp = v_scale * np.maximum(0.0, x_top_p @ w_top + x_bot @ w_bot + b)
    fm = v_scale * np.maximum(0.0, x_top_m @ w_top + x_bot @ w_bot + b)
    dz = 0.5 * (fp - fm)
    if obs == "mean_gain":
        return float(dz.mean())
    if obs == "yc_interaction":
        return float(0.5 * (dz[yc == 1].mean() - dz[yc == -1].mean()))
    raise ValueError(obs)


def measure_cavity_bbp(case):
    obs = case["observable"]
    norm_dpop2 = float(case["norm_dpop2"])
    tr_perp = float(case["tr_noise_perp"])
    n_val = int(case["N_val"])
    cos_pop = float(case.get("cos_pop_true", 1.0))
    d_feat = 512
    rng = np.random.default_rng(BLIND_SEED + 13)
    u0 = np.zeros(d_feat); u0[0] = 1.0
    u1 = np.zeros(d_feat); u1[1] = 1.0
    d_true = u0.copy()
    d_pop = math.sqrt(norm_dpop2) * (cos_pop * u0 + math.sqrt(max(0.0, 1.0 - cos_pop ** 2)) * u1)
    # Orthogonal noise covariance in d-1 directions
    std_perp = math.sqrt(tr_perp / (d_feat - 1))
    cos_list = []
    n_trials = 60
    for _ in range(n_trials):
        # 4 balanced (y, e) cells of size n_val // 4
        n_cell = max(2, n_val // 4)
        noise = rng.normal(0.0, std_perp, size=(4, n_cell, d_feat))
        noise[:, :, 0] = 0.0
        # Mean difference estimator d_hat = d_pop + 0.5*(m10 - m11 - m00 + m01)
        d_hat = d_pop + 0.5 * (noise[0].mean(0) - noise[1].mean(0) - noise[2].mean(0) + noise[3].mean(0))
        cos_val = abs(float(d_hat @ d_true)) / (np.linalg.norm(d_hat) * np.linalg.norm(d_true) + 1e-12)
        cos_list.append(cos_val)
    cos_mean = float(np.mean(cos_list))
    if obs == "cos_dhat_dtrue":
        return cos_mean
    if obs == "anisotropy_amplified_error":
        kappa_spec = float(case.get("lambda_1_over_perp", 100.0))
        # Empirical oblique tilt factor (lambda_1/lambda_perp) * sin(angle(d_hat, d_true))
        sin_vals = [math.sqrt(max(0.0, 1.0 - c * c)) for c in cos_list]
        return float(kappa_spec * np.mean(sin_vals))
    raise ValueError(obs)


def main():
    t0 = time.time()
    locked = json.loads((ROUND_DIR / "predictions_locked.json").read_text())
    preds = locked["predictions"]

    # Group 2d_moreau locked cases by training config
    def train_key(c):
        return (
            float(c["gamma_c"]), float(c["gamma_s"]), float(c["p0"]), float(c["p1"]),
            float(c["eta_c"]), float(c["p_ood"]), int(c["n"]), int(c["d_xi"]),
            float(c["mu_l2"]), float(c["lam"]), float(c["kappa_xi"]),
        )

    fresh_items = [
        {"id": "fresh_lam15_k0.03_ood", "split": "holdout", "tolerance": 0.06,
         "case": {"model": "2d_moreau", "gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75,
                  "eta_c": 0.15, "p_ood": 0.1, "n": 1000, "d_xi": 3000, "mu_l2": 0.02,
                  "lam": 15.0, "kappa_xi": 0.03, "observable": "ood_acc"}},
        {"id": "fresh_lam15_k0.03_ratio", "split": "holdout", "tolerance": 0.25,
         "case": {"model": "2d_moreau", "gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75,
                  "eta_c": 0.15, "p_ood": 0.1, "n": 1000, "d_xi": 3000, "mu_l2": 0.02,
                  "lam": 15.0, "kappa_xi": 0.03, "observable": "ratio_us_uc"}},
        {"id": "fresh_p0_0.9_p1_0.6_k0.06_ood", "split": "holdout", "tolerance": 0.08,
         "case": {"model": "2d_moreau", "gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.90, "p1": 0.60,
                  "eta_c": 0.15, "p_ood": 0.1, "n": 1000, "d_xi": 3000, "mu_l2": 0.02,
                  "lam": 50.0, "kappa_xi": 0.06, "observable": "ood_acc"}},
        {"id": "fresh_gammac1.4_k0.06_ood", "split": "holdout", "tolerance": 0.08,
         "case": {"model": "2d_moreau", "gamma_c": 1.4, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75,
                  "eta_c": 0.15, "p_ood": 0.1, "n": 1000, "d_xi": 3000, "mu_l2": 0.02,
                  "lam": 50.0, "kappa_xi": 0.06, "observable": "ood_acc"}},
        {"id": "fresh_beta0.25_k0.15_nu_conf", "split": "holdout", "tolerance": 0.15,
         "case": {"model": "2d_moreau", "gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75,
                  "eta_c": 0.15, "p_ood": 0.1, "n": 1000, "d_xi": 4000, "mu_l2": 0.02,
                  "lam": 50.0, "kappa_xi": 0.15, "observable": "nu_conf"}},
        {"id": "fresh_gate_merged_inter", "split": "holdout", "tolerance": 0.02,
         "case": {"model": "gate_rf", "rf_type": "merged", "ms": 1.1, "mc": 0.9, "b": -0.5,
                  "std_tot": 0.7, "v_scale": 1.5, "observable": "yc_interaction"}},
        {"id": "fresh_cavity_bbp_cos_n80", "split": "holdout", "tolerance": 0.02,
         "case": {"model": "cavity_bbp", "norm_dpop2": 10.0, "tr_noise_perp": 20.0, "N_val": 80,
                  "cos_pop_true": 0.9997, "observable": "cos_dhat_dtrue"}},
        {"id": "fresh_cavity_bbp_amp_err", "split": "holdout", "tolerance": 0.8,
         "case": {"model": "cavity_bbp", "norm_dpop2": 10.0, "tr_noise_perp": 20.0, "N_val": 160,
                  "cos_pop_true": 0.9997, "lambda_1_over_perp": 50.0,
                  "observable": "anisotropy_amplified_error"}},
    ]

    all_items = preds + fresh_items
    moreau_cfgs = {}
    for it in all_items:
        c = it["case"]
        if c.get("model", "2d_moreau") == "2d_moreau":
            moreau_cfgs[train_key(c)] = c

    # Group configs by (n, d_xi) for batched execution
    by_shape = {}
    for k, c in moreau_cfgs.items():
        by_shape.setdefault((int(c["n"]), int(c["d_xi"])), []).append((k, c))

    moreau_results = {}
    for shape, pairs in by_shape.items():
        res_list = run_2d_moreau_batch([c for _, c in pairs], seeds=(BLIND_SEED,))
        for (k, _), r in zip(pairs, res_list):
            moreau_results[k] = r

    # Root assumption micro-probes:
    # A1 probe across kappa_xi + A4 boundary check (d_xi=50, n=1000)
    k01_key = next(k for k, c in moreau_cfgs.items() if abs(c["kappa_xi"] - 0.01) < 1e-9 and c["lam"] == 50.0)
    k08_key = next(k for k, c in moreau_cfgs.items() if abs(c["kappa_xi"] - 0.08) < 1e-9 and c["lam"] == 50.0 and c["d_xi"] == 3000 and c["mu_l2"] == 0.02 and c["p_ood"] == 0.1)
    k80_key = next(k for k, c in moreau_cfgs.items() if abs(c["kappa_xi"] - 0.80) < 1e-9 and c["lam"] == 50.0)
    r_k01, r_k08, r_k80 = moreau_results[k01_key], moreau_results[k08_key], moreau_results[k80_key]

    # A3 proportional-limit n-scaling probe at fixed beta_xi=1/3, kappa_xi=0.08
    n500_cfg = dict(moreau_cfgs[k08_key], n=500, d_xi=1500)
    r_n500 = run_2d_moreau_batch([n500_cfg], seeds=(BLIND_SEED,))[0]

    # A4 small d_xi=50, n=1000 probe
    small_d_cfg = dict(moreau_cfgs[k08_key], n=1000, d_xi=50, kappa_xi=0.5, mu_l2=1e-4)
    r_small_d = run_2d_moreau_batch([small_d_cfg], seeds=(BLIND_SEED,))[0]

    measurements = []
    for it in all_items:
        c = it["case"]
        m = c.get("model", "2d_moreau")
        if m == "2d_moreau":
            val = moreau_results[train_key(c)][c["observable"]]
        elif m == "gate_rf":
            val = measure_gate_rf(c)
        elif m == "cavity_bbp":
            val = measure_cavity_bbp(c)
        else:
            raise ValueError(m)
        rec = {
            "id": it["id"],
            "split": it["split"],
            "value": float(val),
            "tolerance": float(it["tolerance"]),
        }
        if it["split"] == "holdout":
            rec["case"] = c
        measurements.append(rec)

    a1_condenses = (r_k01["pr_pos"] < 1.35 and r_k01["pr_neg"] < 1.35 and r_k08["pr_pos"] < 1.35 and r_k08["pr_neg"] < 1.35)
    a3_scales = abs(r_n500["nu_conf"] - r_k08["nu_conf"]) < 0.15 and abs(r_n500["tr_q_proto"] - r_k08["tr_q_proto"]) < 0.15

    assumption_probes = [
        {
            "assumption_id": "A1",
            "is_root": True,
            "falsified": not a1_condenses,
            "evidence": (
                f"k=0.01 PR(+/-)=({r_k01['pr_pos']:.3f},{r_k01['pr_neg']:.3f}); "
                f"k=0.08 PR(+/-)=({r_k08['pr_pos']:.3f},{r_k08['pr_neg']:.3f}); "
                f"high-mem k=0.80 splitting PR(+/-)=({r_k80['pr_pos']:.3f},{r_k80['pr_neg']:.3f}); "
                f"d_xi=50,n=1000 PR(+/-)=({r_small_d['pr_pos']:.3f},{r_small_d['pr_neg']:.3f})."
            ),
        },
        {
            "assumption_id": "A3",
            "is_root": True,
            "falsified": not a3_scales,
            "evidence": (
                f"beta=1/3,k=0.08 scaling n=500->1000: nu_conf {r_n500['nu_conf']:.3f}->{r_k08['nu_conf']:.3f}, "
                f"Tr(Q_proto) {r_n500['tr_q_proto']:.3f}->{r_k08['tr_q_proto']:.3f}, "
                f"Tr(Q_full) {r_n500['tr_q_full']:.3f}->{r_k08['tr_q_full']:.3f}."
            ),
        },
    ]

    # Trivial baselines
    cal_by_obs = {}
    for it, m_rec in zip(all_items, measurements):
        if it["split"] == "calibration":
            cal_by_obs.setdefault(it["case"]["observable"], []).append(m_rec["value"])
    obs_mean_map = {
        it["id"]: float(np.mean(cal_by_obs.get(it["case"]["observable"], [0.5])))
        for it in all_items
    }
    trivial_baselines = [
        {"name": "constant_half", "value": 0.5},
        {"name": "constant_zero", "value": 0.0},
        {"name": "calibration_observable_mean", "values": obs_mean_map},
    ]

    out = {
        "seed": BLIND_SEED,
        "elapsed_sec": round(time.time() - t0, 2),
        "measurements": measurements,
        "assumption_probes": assumption_probes,
        "trivial_baselines": trivial_baselines,
    }
    (ROUND_DIR / "empirical_raw.json").write_text(json.dumps(out, indent=2))
    print(f"Done in {out['elapsed_sec']}s: {len(measurements)} measurements, {len(assumption_probes)} probes.")


if __name__ == "__main__":
    main()
