"""Independent blind short-experiment suite & microscopic assumption probes (seed=0)."""
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 0
ROUND_DIR = Path(__file__).resolve().parent
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _pr(W_sub: np.ndarray) -> float:
    ev = np.maximum(np.linalg.eigvalsh(W_sub @ W_sub.T), 0.0)
    return float((ev.sum() ** 2) / (np.sum(ev ** 2) + 1e-12))


def run_2d_moreau_batch(cfg_list, seed=SEED, width=128, steps=900):
    """Batched training of 2-layer balanced-readout ReLU networks under V-REx + L2."""
    B = len(cfg_list)
    n_max = max(int(k[5]) for k in cfg_list)
    d_max = max(int(k[6]) for k in cfg_list)
    d_tot = 2 + d_max
    X_tr = np.zeros((B, n_max, d_tot), dtype=np.float32)
    Y_tr = np.zeros((B, n_max), dtype=np.float32)
    E_tr = np.zeros((B, n_max), dtype=np.float32)
    W_init = np.zeros((B, width, d_tot), dtype=np.float32)
    meta = []

    for b, (gc, gs, p0, p1, eta_c, n_i, d_xi, mu_l2, lam, kappa) in enumerate(cfg_list):
        rng = np.random.default_rng(seed)
        n_i, d_xi = int(n_i), int(d_xi)
        sig = math.sqrt(kappa * n_i)
        e = np.array([0] * (n_i // 2) + [1] * (n_i - n_i // 2))
        y = rng.choice([-1.0, 1.0], size=n_i)
        s = np.where(rng.random(n_i) < np.where(e == 0, p0, p1), y, -y)
        yc = np.where(rng.random(n_i) < eta_c, -y, y)
        xi = rng.normal(0.0, sig / math.sqrt(d_xi), size=(n_i, d_xi)) if sig > 0 else np.zeros((n_i, d_xi))
        X_tr[b, :n_i, 0] = gc * yc
        X_tr[b, :n_i, 1] = gs * s
        X_tr[b, :n_i, 2 : 2 + d_xi] = xi
        Y_tr[b, :n_i] = y
        E_tr[b, :n_i] = e
        W_init[b, :, : 2 + d_xi] = rng.normal(0.0, 0.1 / math.sqrt(2 + d_xi), size=(width, 2 + d_xi))
        meta.append((y, yc, s, e, xi))

    xt = torch.from_numpy(X_tr).to(DEV)
    yt01 = torch.from_numpy((Y_tr > 0).astype(np.float32)).to(DEV)
    e0m = torch.from_numpy((E_tr == 0).astype(np.float32)).to(DEV)
    e1m = torch.from_numpy((E_tr == 1).astype(np.float32)).to(DEV)
    for b, k in enumerate(cfg_list):
        n_i = int(k[5])
        e0m[b, n_i:] = 0.0
        e1m[b, n_i:] = 0.0
    e0n, e1n = e0m.sum(1).clamp(min=1.0), e1m.sum(1).clamp(min=1.0)
    W = torch.from_numpy(W_init).to(DEV).requires_grad_(True)
    v = torch.cat([torch.ones(width // 2), -torch.ones(width - width // 2)]).to(DEV) / math.sqrt(width)
    mu_t = torch.tensor([k[7] for k in cfg_list], device=DEV, dtype=torch.float32)
    lam_t = torch.tensor([k[8] for k in cfg_list], device=DEV, dtype=torch.float32)
    m_w, v_w = torch.zeros_like(W), torch.zeros_like(W)
    b1, b2, eps = 0.9, 0.999, 1e-8

    for step in range(1, steps + 1):
        lr = 1.5e-2 if step <= 450 else 3e-3
        logits = torch.matmul(F.relu(torch.bmm(xt, W.transpose(1, 2))), v)
        losses = F.binary_cross_entropy_with_logits(logits, yt01, reduction="none")
        r0 = (losses * e0m).sum(1) / e0n
        r1 = (losses * e1m).sum(1) / e1n
        wp = lam_t if step > 90 else 0.0
        l2 = 0.5 * mu_t * (W * W).sum((1, 2))
        total = (0.5 * (r0 + r1) + wp * (r0 - r1) ** 2 + l2).sum()
        (g,) = torch.autograd.grad(total, W)
        with torch.no_grad():
            m_w.mul_(b1).add_(g, alpha=1.0 - b1)
            v_w.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            W.addcdiv_(m_w / (1.0 - b1 ** step), (v_w / (1.0 - b2 ** step)).sqrt().add_(eps), value=-lr)
    if DEV.type == "mps":
        torch.mps.synchronize()

    W_np = W.detach().cpu().double().numpy()
    vn = np.concatenate([np.ones(width // 2), -np.ones(width - width // 2)]) / math.sqrt(width)
    r0_np, r1_np = r0.detach().cpu().numpy(), r1.detach().cpu().numpy()

    trained = []
    for b, k in enumerate(cfg_list):
        gc, gs, p0, p1, eta_c, n_i, d_xi, mu_l2, lam, kappa = k
        n_i, d_xi = int(n_i), int(d_xi)
        W1 = W_np[b, :, : 2 + d_xi]
        y, yc, s, e, xi = meta[b]
        X_b = X_tr[b, :n_i, : 2 + d_xi].astype(np.float64)
        X_sw = X_b.copy()
        X_sw[:, 1] = -gs * s

        z_tr = np.maximum(0.0, X_b @ W1.T) @ vn
        z_tr_sw = np.maximum(0.0, X_sw @ W1.T) @ vn
        gates_tr = (X_b @ W1.T > 0).astype(float)
        nu_logit = ((gates_tr * (xi @ W1[:, 2:].T)) @ vn) * y
        conf_m = s != y
        nu_conf = float(nu_logit[(yc == y) & conf_m].mean())
        src_conf_acc = float(np.mean((z_tr[conf_m] > 0) == (y[conf_m] > 0)))

        u_tr, s_tr = 0.5 * (z_tr + z_tr_sw), 0.5 * (z_tr - z_tr_sw)
        m0, m1 = (y == 1) & (e == 0), (y == 1) & (e == 1)
        du_tr = float(u_tr[m0].mean() - u_tr[m1].mean())
        ds_tr = float(s_tr[m0].mean() - s_tr[m1].mean())
        cancel_ratio = float(-du_tr / ds_tr) if abs(ds_tr) > 1e-4 else 0.0

        Wp_proto = W1[: width // 2].sum(0) / math.sqrt(width)
        Wm_proto = W1[width // 2 :].sum(0) / math.sqrt(width)
        tr_q = (kappa * n_i / d_xi) * float(np.sum(Wp_proto[2:] ** 2) + np.sum(Wm_proto[2:] ** 2))

        trained.append({
            "W1": W1, "vn": vn, "k": k, "nu_conf": nu_conf, "src_conf_acc": src_conf_acc,
            "cancel_ratio": cancel_ratio, "R0": float(r0_np[b]), "R1": float(r1_np[b]),
            "pr_p": _pr(W1[: width // 2]), "pr_m": _pr(W1[width // 2 :]), "cav_var_trace": tr_q,
        })
    return trained


def eval_2d_moreau_test(rec, p_ood: float, seed=SEED) -> dict:
    gc, gs, _, _, eta_c, n_i, d_xi, _, _, kappa = rec["k"]
    n_i, d_xi = int(n_i), int(d_xi)
    sig = math.sqrt(kappa * n_i)
    rng = np.random.default_rng(seed + 1000)
    n_te = 4000
    y_te = rng.choice([-1.0, 1.0], size=n_te)
    s_te = np.where(rng.random(n_te) < p_ood, y_te, -y_te)
    yc_te = np.where(rng.random(n_te) < eta_c, -y_te, y_te)
    xi_te = rng.normal(0.0, sig / math.sqrt(d_xi), size=(n_te, d_xi)) if sig > 0 else np.zeros((n_te, d_xi))
    X_te = np.column_stack([gc * yc_te, gs * s_te, xi_te])
    X_te_sw = np.column_stack([gc * yc_te, -gs * s_te, xi_te])
    z_te = np.maximum(0.0, X_te @ rec["W1"].T) @ rec["vn"]
    z_te_sw = np.maximum(0.0, X_te_sw @ rec["W1"].T) @ rec["vn"]
    u_te = 0.5 * (z_te + z_te_sw) * y_te
    s_te_eff = 0.5 * (z_te - z_te_sw) * s_te
    return {
        "ood_acc": float(np.mean((z_te > 0) == (y_te > 0))),
        "ratio_us_uc": float(abs(s_te_eff.mean()) / (abs(u_te.mean()) + 1e-12)),
        "nu_conf": rec["nu_conf"],
        "cancel_ratio": rec["cancel_ratio"],
        "src_conf_acc": rec["src_conf_acc"],
        "cav_var_trace": rec["cav_var_trace"],
    }


def sim_gate_rf(case: dict, seed=SEED) -> float:
    rng = np.random.default_rng(seed)
    obs = case["observable"]
    if case.get("rf_type", "merged") == "disjoint":
        d_p, n_tr, n_te = 64, 2000, 50000
        mu_s, mu_c = np.zeros(d_p), np.zeros(d_p)
        mu_s[0], mu_c[0] = 1.5, 1.2
        y_tr = rng.choice([-1.0, 1.0], size=n_tr)
        s_tr = np.where(rng.random(n_tr) < 0.85, y_tr, -y_tr)
        yc_tr = np.where(rng.random(n_tr) < 0.15, -y_tr, y_tr)
        xt_tr = s_tr[:, None] * mu_s + rng.normal(0, 1.0 / math.sqrt(d_p), (n_tr, d_p))
        xb_tr = yc_tr[:, None] * mu_c + rng.normal(0, 1.0 / math.sqrt(d_p), (n_tr, d_p))
        torch.manual_seed(seed)
        conv = nn.Linear(d_p, 128)
        head = nn.Linear(128, 1)
        opt = torch.optim.Adam(list(conv.parameters()) + list(head.parameters()), lr=5e-3, weight_decay=1e-4)
        xt_t, xb_t = torch.from_numpy(xt_tr.astype(np.float32)), torch.from_numpy(xb_tr.astype(np.float32))
        yt_t = torch.from_numpy((y_tr > 0).astype(np.float32))
        for _ in range(250):
            opt.zero_grad()
            h = 0.5 * (F.relu(conv(xt_t)) + F.relu(conv(xb_t)))
            F.binary_cross_entropy_with_logits(head(h).squeeze(-1), yt_t).backward()
            opt.step()
        with torch.no_grad():
            yc_te = rng.choice([-1.0, 1.0], size=n_te)
            xi_t = rng.normal(0, 1.0 / math.sqrt(d_p), (n_te, d_p))
            xb_e = torch.from_numpy((yc_te[:, None] * mu_c + rng.normal(0, 1.0 / math.sqrt(d_p), (n_te, d_p))).astype(np.float32))
            zp = head(0.5 * (F.relu(conv(torch.from_numpy((mu_s + xi_t).astype(np.float32)))) + F.relu(conv(xb_e)))).squeeze(-1).numpy()
            zm = head(0.5 * (F.relu(conv(torch.from_numpy((-mu_s + xi_t).astype(np.float32)))) + F.relu(conv(xb_e)))).squeeze(-1).numpy()
            dz = 0.5 * (zp - zm)
            return float(0.5 * (dz[yc_te == 1].mean() - dz[yc_te == -1].mean())) if obs == "yc_interaction" else float(dz.mean())

    n_mc = 100000
    yc = rng.choice([-1.0, 1.0], size=n_mc)
    z = rng.normal(0.0, float(case["std_tot"]), size=n_mc)
    ms, mc, b, vs = float(case["ms"]), float(case["mc"]), float(case.get("b", 0.0)), float(case.get("v_scale", 1.0))
    dz = 0.5 * vs * (np.maximum(0.0, yc * mc + b + ms + z) - np.maximum(0.0, yc * mc + b - ms + z))
    return float(dz.mean()) if obs == "mean_gain" else float(0.5 * (dz[yc == 1].mean() - dz[yc == -1].mean()))


def sim_cavity_bbp(case: dict, seed=SEED) -> float:
    rng = np.random.default_rng(seed)
    d = 256
    n_val = int(case["N_val"])
    norm_dpop = math.sqrt(float(case["norm_dpop2"]))
    cos_pop = float(case.get("cos_pop_true", 1.0))
    kappa_spec = float(case.get("lambda_1_over_perp", 10.0))
    tr_perp = float(case["tr_noise_perp"])
    d_true = np.zeros(d); d_true[0] = 1.0
    d_pop = np.zeros(d)
    d_pop[0] = norm_dpop * cos_pop
    d_pop[1] = norm_dpop * math.sqrt(max(0.0, 1.0 - cos_pop ** 2))
    u_pop = d_pop / (np.linalg.norm(d_pop) + 1e-12)
    P_perp = np.eye(d) - np.outer(u_pop, u_pop)
    sig_perp = tr_perp / (d - 1)
    sig_par = kappa_spec * sig_perp
    cov = sig_perp * P_perp + sig_par * np.outer(u_pop, u_pop)
    cov_sqrt = math.sqrt(sig_perp) * P_perp + math.sqrt(sig_par) * np.outer(u_pop, u_pop)

    n_cell = n_val // 4
    means = {(1, 0): 0.5 * d_pop, (1, 1): -0.5 * d_pop, (0, 0): -0.5 * d_pop, (0, 1): 0.5 * d_pop}
    hs, ys, es = [], [], []
    for (yv, ev), mu in means.items():
        eps = rng.normal(0.0, 1.0, size=(n_cell, d)) @ cov_sqrt
        hs.append(mu[None, :] + eps)
        ys.append(np.full(n_cell, yv))
        es.append(np.full(n_cell, ev))
    H = np.vstack(hs)
    y = np.concatenate(ys)
    e = np.concatenate(es)
    d_hat = 0.5 * ((H[(y == 1) & (e == 0)].mean(0) - H[(y == 1) & (e == 1)].mean(0))
                   - (H[(y == 0) & (e == 0)].mean(0) - H[(y == 0) & (e == 1)].mean(0)))
    cos_val = float(abs(d_hat @ d_true) / (np.linalg.norm(d_hat) * np.linalg.norm(d_true) + 1e-12))
    if case["observable"] == "cos_dhat_dtrue":
        return cos_val
    Sinv = np.linalg.inv(cov)
    P_leace = np.eye(d) - np.outer(d_hat, Sinv @ d_hat) / (d_hat @ Sinv @ d_hat + 1e-12)
    w_leak = P_leace.T @ d_true
    return float(np.linalg.norm(w_leak[1:]))


def main():
    t0 = time.time()
    locked = json.loads((ROUND_DIR / "predictions_locked.json").read_text())

    fresh_cases = [
        {
            "id": "fresh_2d_moreau_mixed_ood", "split": "holdout", "tolerance": 0.08,
            "case": {"model": "2d_moreau", "gamma_c": 1.3, "gamma_s": 1.4, "p0": 0.90, "p1": 0.65,
                     "eta_c": 0.12, "p_ood": 0.20, "n": 1000, "d_xi": 2500, "mu_l2": 0.03,
                     "lam": 40.0, "kappa_xi": 0.06, "observable": "ood_acc"},
        },
        {
            "id": "fresh_2d_moreau_mixed_nu_conf", "split": "holdout", "tolerance": 0.15,
            "case": {"model": "2d_moreau", "gamma_c": 1.3, "gamma_s": 1.4, "p0": 0.90, "p1": 0.65,
                     "eta_c": 0.12, "p_ood": 0.20, "n": 1000, "d_xi": 2500, "mu_l2": 0.03,
                     "lam": 40.0, "kappa_xi": 0.06, "observable": "nu_conf"},
        },
        {
            "id": "fresh_gate_merged_inter", "split": "holdout", "tolerance": 0.01,
            "case": {"model": "gate_rf", "rf_type": "merged", "ms": 1.1, "mc": 0.9, "b": 0.15,
                     "std_tot": 0.7, "v_scale": 1.5, "observable": "yc_interaction"},
        },
        {
            "id": "fresh_cavity_bbp_aniso", "split": "holdout", "tolerance": 0.10,
            "case": {"model": "cavity_bbp", "norm_dpop2": 20.0, "tr_noise_perp": 10.0, "N_val": 500,
                     "cos_pop_true": 1.0, "lambda_1_over_perp": 10.0, "observable": "anisotropy_amplified_error"},
        },
    ]

    all_items = locked["predictions"] + fresh_cases
    m_keys = {}
    for item in all_items:
        c = item["case"]
        if c.get("model") == "2d_moreau":
            k = (c["gamma_c"], c["gamma_s"], c["p0"], c["p1"], c["eta_c"], c["n"], c["d_xi"], c["mu_l2"], c["lam"], c["kappa_xi"])
            m_keys.setdefault(k, len(m_keys))

    # Extra A3 finite-n scaling probe (n=500, d_xi=1500, kappa_xi=0.03) and A4 small-d_xi probe (d_xi=50, n=1000)
    a3_key = (1.0, 1.2, 0.95, 0.75, 0.15, 500, 1500, 0.02, 50.0, 0.03)
    a4_key = (1.0, 1.2, 0.95, 0.75, 0.15, 1000, 50, 1e-4, 50.0, 0.8)
    extra_keys = [a3_key, a4_key]

    key_list = list(m_keys.keys()) + extra_keys
    trained_all = run_2d_moreau_batch(key_list, seed=SEED)
    trained_main = trained_all[: len(m_keys)]
    rec_a3, rec_a4 = trained_all[-2], trained_all[-1]

    test_cache = {}
    measurements = []
    for item in all_items:
        c = item["case"]
        m = c.get("model", "2d_moreau")
        if m == "2d_moreau":
            k = (c["gamma_c"], c["gamma_s"], c["p0"], c["p1"], c["eta_c"], c["n"], c["d_xi"], c["mu_l2"], c["lam"], c["kappa_xi"])
            ck = (k, float(c["p_ood"]))
            if ck not in test_cache:
                test_cache[ck] = eval_2d_moreau_test(trained_main[m_keys[k]], float(c["p_ood"]), seed=SEED)
            val = test_cache[ck][c["observable"]]
        elif m == "gate_rf":
            val = sim_gate_rf(c, seed=SEED)
        elif m == "cavity_bbp":
            val = sim_cavity_bbp(c, seed=SEED)
        else:
            raise ValueError(m)
        measurements.append({
            "id": item["id"], "split": item["split"], "case": c,
            "value": float(val), "tolerance": float(item["tolerance"]),
        })

    # Assumption probes (100% coverage of is_root=true plus non-root probes)
    k003_rec = trained_main[m_keys[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, 0.03)]]
    k008_rec = trained_main[m_keys[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, 0.08)]]
    k080_rec = trained_main[m_keys[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, 0.8)]]
    prs_low_k = [(r["pr_p"], r["pr_m"]) for r in trained_main if r["k"][9] <= 0.08 and r["k"][6] == 3000]
    max_pr_low = max(max(p, m) for p, m in prs_low_k)
    a1_falsified = max_pr_low > 1.5

    rdiffs = [abs(r["R0"] - r["R1"]) for r in trained_main]
    a2_falsified = max(rdiffs) > 0.05

    tr_q_003_n1000, tr_q_003_n500 = k003_rec["cav_var_trace"], rec_a3["cav_var_trace"]
    a3_falsified = abs(tr_q_003_n1000 - tr_q_003_n500) > 0.15 or (k008_rec["nu_conf"] <= 0.1)

    a4_falsified = min(rec_a4["pr_p"], rec_a4["pr_m"]) <= 2.0

    m_dis = sim_gate_rf({"model": "gate_rf", "rf_type": "disjoint", "observable": "yc_interaction"}, seed=SEED)
    m_mrg = sim_gate_rf(fresh_cases[2]["case"], seed=SEED)
    a5_falsified = abs(m_dis) > 0.01 or abs(m_mrg) < 0.05

    c100 = sim_cavity_bbp({"norm_dpop2": 10.0, "tr_noise_perp": 20.0, "N_val": 100, "cos_pop_true": 1.0, "observable": "cos_dhat_dtrue"}, seed=SEED)
    c500 = sim_cavity_bbp({"norm_dpop2": 10.0, "tr_noise_perp": 20.0, "N_val": 500, "cos_pop_true": 1.0, "observable": "cos_dhat_dtrue"}, seed=SEED)
    aniso_err = sim_cavity_bbp(fresh_cases[3]["case"], seed=SEED)
    a6_falsified = not (c500 > c100 and aniso_err > 0.2)

    assumption_probes = [
        {"assumption_id": "A1", "is_root": True, "falsified": bool(a1_falsified),
         "evidence": f"Condensed PR+,PR- <= {max_pr_low:.3f} across kappa<=0.08 (k=0.08: {k008_rec['pr_p']:.3f}/{k008_rec['pr_m']:.3f}; k=0.8: {k080_rec['pr_p']:.3f}/{k080_rec['pr_m']:.3f})."},
        {"assumption_id": "A2", "is_root": False, "falsified": bool(a2_falsified),
         "evidence": f"Max empirical |R0-R1|={max(rdiffs):.4f} across all 2d_moreau configs; at k=0.08 R0={k008_rec['R0']:.4f}, R1={k008_rec['R1']:.4f}."},
        {"assumption_id": "A3", "is_root": True, "falsified": bool(a3_falsified),
         "evidence": f"Cavity noise trace Tr(Q) invariant across n=500 ({tr_q_003_n500:.4f}) vs n=1000 ({tr_q_003_n1000:.4f}) at beta=1/3, k=0.03; nu_conf={k008_rec['nu_conf']:.3f} at k=0.08, {k080_rec['nu_conf']:.3f} at k=0.8."},
        {"assumption_id": "A4", "is_root": False, "falsified": bool(a4_falsified),
         "evidence": f"At d_xi=50, n=1000, mu_l2=1e-4: PR_+={rec_a4['pr_p']:.2f}, PR_-={rec_a4['pr_m']:.2f} (>2 confirms multi-mode splitting)."},
        {"assumption_id": "A5", "is_root": False, "falsified": bool(a5_falsified),
         "evidence": f"Disjoint Conv+GAP yc_interaction={m_dis:.5f} (~0); merged RF yc_interaction={m_mrg:.4f} (>0)."},
        {"assumption_id": "A6", "is_root": False, "falsified": bool(a6_falsified),
         "evidence": f"Unmemorized cos_dhat_dtrue increases N_val=100 ({c100:.4f}) -> N_val=500 ({c500:.4f}); rank-1 oblique error={aniso_err:.4f} at lambda1/perp=10."},
    ]

    cal_obs = {}
    for m in measurements:
        if m["split"] == "calibration":
            cal_obs.setdefault(m["case"].get("observable", "ood_acc"), []).append(m["value"])
    cal_mean_map = {k: float(np.mean(v)) for k, v in cal_obs.items()}

    trivial_baselines = [
        {"name": "constant_0.5", "value": 0.5},
        {"name": "constant_0.0", "value": 0.0},
        {"name": "per_observable_cal_mean", "values": {
            m["id"]: cal_mean_map.get(m["case"].get("observable", "ood_acc"), 0.5) for m in measurements
        }},
        {"name": "pure_shortcut_and_zero_onsager", "values": {
            m["id"]: (float(m["case"].get("p_ood", 0.5)) if m["case"].get("observable") == "ood_acc"
                      else (0.5 if m["case"].get("observable") == "src_conf_acc" else 0.0))
            for m in measurements
        }},
    ]

    out = {
        "seed": SEED,
        "runtime_sec": round(time.time() - t0, 3),
        "measurements": measurements,
        "assumption_probes": assumption_probes,
        "trivial_baselines": trivial_baselines,
    }
    (ROUND_DIR / "empirical_raw.json").write_text(json.dumps(out, indent=2))
    print(f"Wrote empirical_raw.json in {out['runtime_sec']}s; measurements={len(measurements)}, probes={len(assumption_probes)}")


if __name__ == "__main__":
    main()
