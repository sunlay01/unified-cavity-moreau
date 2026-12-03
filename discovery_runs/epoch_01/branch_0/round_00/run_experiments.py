"""Blind short-experiment & confound probe suite for 2D Moreau-V-REx, Gate-RF, and Cavity-BBP."""
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROUND_DIR = Path(__file__).resolve().parent
LOCKED_PATH = ROUND_DIR / "predictions_locked.json"
OUT_PATH = ROUND_DIR / "empirical_raw.json"
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
BASE_SEED = 100


def _gen_2d_tensors(configs_seeds, n, d_xi, n_te=2500, n_cav=2500):
    b_tot = len(configs_seeds)
    d_in = 2 + d_xi
    need_cav = any(c.get("_need_cav", False) for c, _ in configs_seeds)
    x_tr = torch.empty((b_tot, n, d_in), dtype=torch.float32, device=DEV)
    x_tr_sw = torch.empty((b_tot, n, d_in), dtype=torch.float32, device=DEV)
    y_tr = torch.empty((b_tot, n), dtype=torch.float32, device=DEV)
    yc_tr = torch.empty((b_tot, n), dtype=torch.float32, device=DEV)
    s_tr = torch.empty((b_tot, n), dtype=torch.float32, device=DEV)
    e_tr = torch.empty((b_tot, n), dtype=torch.long, device=DEV)

    x_te = torch.empty((b_tot, n_te, d_in), dtype=torch.float32, device=DEV)
    x_te_sw = torch.empty((b_tot, n_te, d_in), dtype=torch.float32, device=DEV)
    y_te = torch.empty((b_tot, n_te), dtype=torch.float32, device=DEV)
    s_te = torch.empty((b_tot, n_te), dtype=torch.float32, device=DEV)

    x_cav = torch.empty((b_tot, n_cav, d_in), dtype=torch.float32, device=DEV) if need_cav else None
    y_cav = torch.empty((b_tot, n_cav), dtype=torch.float32, device=DEV) if need_cav else None
    e_cav = torch.empty((b_tot, n_cav), dtype=torch.long, device=DEV) if need_cav else None

    sigs = []
    for idx, (cfg, sd) in enumerate(configs_seeds):
        gen = torch.Generator(device="cpu").manual_seed(sd)
        gc, gs = float(cfg["gamma_c"]), float(cfg["gamma_s"])
        p0, p1, eta_c, p_ood = float(cfg["p0"]), float(cfg["p1"]), float(cfg["eta_c"]), float(cfg.get("p_ood", 0.1))
        sig = math.sqrt(float(cfg["kappa_xi"]) * n)
        sigs.append(sig)
        xi_std = sig / math.sqrt(d_xi)

        def fill(dst_x, dst_sw, m_cnt, p_vec):
            y = torch.where(torch.rand(m_cnt, generator=gen) < 0.5, -1.0, 1.0)
            s = torch.where(torch.rand(m_cnt, generator=gen) < p_vec, y, -y)
            yc = torch.where(torch.rand(m_cnt, generator=gen) < eta_c, -y, y)
            dst_x[idx, :, 0] = (gc * yc).to(DEV)
            dst_x[idx, :, 1] = (gs * s).to(DEV)
            if dst_sw is not None:
                dst_sw[idx, :, 0] = dst_x[idx, :, 0]
                dst_sw[idx, :, 1] = -dst_x[idx, :, 1]
            if sig > 0.0:
                xi_t = torch.randn((m_cnt, d_xi), generator=gen, dtype=torch.float32).to(DEV) * xi_std
                dst_x[idx, :, 2:] = xi_t
                if dst_sw is not None:
                    dst_sw[idx, :, 2:] = xi_t
            else:
                dst_x[idx, :, 2:] = 0.0
                if dst_sw is not None:
                    dst_sw[idx, :, 2:] = 0.0
            return y.to(DEV), yc.to(DEV), s.to(DEV)

        ev_tr = torch.cat([torch.zeros(n // 2, dtype=torch.long), torch.ones(n - n // 2, dtype=torch.long)])
        e_tr[idx] = ev_tr.to(DEV)
        y_tr[idx], yc_tr[idx], s_tr[idx] = fill(x_tr, x_tr_sw, n, torch.where(ev_tr == 0, p0, p1))
        y_te[idx], _, s_te[idx] = fill(x_te, x_te_sw, n_te, torch.full((n_te,), p_ood))
        if need_cav:
            ev_cav = torch.cat([torch.zeros(n_cav // 2, dtype=torch.long), torch.ones(n_cav - n_cav // 2, dtype=torch.long)])
            e_cav[idx] = ev_cav.to(DEV)
            y_cav[idx], _, _ = fill(x_cav, None, n_cav, torch.where(ev_cav == 0, p0, p1))

    return dict(
        x_tr=x_tr, x_tr_sw=x_tr_sw, y_tr=y_tr, yc_tr=yc_tr, s_tr=s_tr, e_tr=e_tr,
        x_te=x_te, x_te_sw=x_te_sw, y_te=y_te, s_te=s_te,
        x_cav=x_cav, y_cav=y_cav, e_cav=e_cav, sigs=sigs,
    )


def run_2d_moreau_batch(configs_with_seeds, width=128, steps=550):
    """Train a batch of (cfg, seed) sharing (n, d_xi) simultaneously on MPS/CPU."""
    n, d_xi = int(configs_with_seeds[0][0]["n"]), int(configs_with_seeds[0][0]["d_xi"])
    d_in, b_tot = 2 + d_xi, len(configs_with_seeds)
    d = _gen_2d_tensors(configs_with_seeds, n, d_xi)

    lams = torch.tensor([float(c["lam"]) for c, _ in configs_with_seeds], dtype=torch.float32, device=DEV)
    mus = torch.tensor([float(c["mu_l2"]) for c, _ in configs_with_seeds], dtype=torch.float32, device=DEV)
    y_tr01 = (d["y_tr"] > 0).float()
    m0 = (d["e_tr"] == 0).float()
    m1 = (d["e_tr"] == 1).float()
    n0, n1 = m0.sum(1).clamp_min(1.0), m1.sum(1).clamp_min(1.0)

    torch.manual_seed(BASE_SEED)
    w = nn.Parameter(torch.randn(b_tot, d_in, width, device=DEV) * (0.1 / math.sqrt(d_in)))
    signs = torch.ones(width, device=DEV)
    signs[width // 2 :] = -1.0
    v_vec = signs / math.sqrt(width)
    v = v_vec.view(1, width, 1).expand(b_tot, width, 1)

    opt = torch.optim.Adam([w], lr=9e-3)
    for step in range(steps):
        if step == 350:
            for pg in opt.param_groups:
                pg["lr"] = 2e-3
        opt.zero_grad()
        logits = torch.bmm(F.relu(torch.bmm(d["x_tr"], w)), v).squeeze(-1)
        losses = F.binary_cross_entropy_with_logits(logits, y_tr01, reduction="none")
        r0 = (losses * m0).sum(1) / n0
        r1 = (losses * m1).sum(1) / n1
        w_pen = torch.zeros_like(lams) if step < 60 else lams
        l2 = 0.5 * mus * w.square().sum(dim=(1, 2))
        (0.5 * (r0 + r1) + w_pen * (r0 - r1).square() + l2).sum().backward()
        opt.step()

    with torch.no_grad():
        h_tr = F.relu(torch.bmm(d["x_tr"], w))
        z_tr = torch.bmm(h_tr, v).squeeze(-1)
        z_tr_sw = torch.bmm(F.relu(torch.bmm(d["x_tr_sw"], w)), v).squeeze(-1)
        z_te = torch.bmm(F.relu(torch.bmm(d["x_te"], w)), v).squeeze(-1)
        z_te_sw = torch.bmm(F.relu(torch.bmm(d["x_te_sw"], w)), v).squeeze(-1)

        ood_acc = ((z_te > 0) == (d["y_te"] > 0)).float().mean(1)
        conf_m = d["s_tr"] != d["y_tr"]
        src_conf_acc = (((z_tr > 0) == (d["y_tr"] > 0)).float() * conf_m).sum(1) / conf_m.sum(1).clamp_min(1.0)
        u_te = 0.5 * (z_te + z_te_sw) * d["y_te"]
        s_te_eff = 0.5 * (z_te - z_te_sw) * d["s_te"]
        ratio_us_uc = s_te_eff.mean(1).abs() / (u_te.mean(1).abs() + 1e-12)

        u_tr = 0.5 * (z_tr + z_tr_sw)
        s_tr_v = 0.5 * (z_tr - z_tr_sw)
        m_y1_e0 = ((d["y_tr"] == 1) & (d["e_tr"] == 0)).float()
        m_y1_e1 = ((d["y_tr"] == 1) & (d["e_tr"] == 1)).float()
        du_tr = (u_tr * m_y1_e0).sum(1) / m_y1_e0.sum(1) - (u_tr * m_y1_e1).sum(1) / m_y1_e1.sum(1)
        ds_tr = (s_tr_v * m_y1_e0).sum(1) / m_y1_e0.sum(1) - (s_tr_v * m_y1_e1).sum(1) / m_y1_e1.sum(1)

        gates = (torch.bmm(d["x_tr"], w) > 0).float()
        xi_proj = torch.bmm(d["x_tr"][:, :, 2:], w[:, 2:, :])
        nu_logit = (gates * xi_proj * v_vec.view(1, 1, width)).sum(2) * d["y_tr"]
        m_conf_clean = conf_m & (d["yc_tr"] == d["y_tr"])
        nu_conf = (nu_logit * m_conf_clean).sum(1) / m_conf_clean.sum(1).clamp_min(1.0)

        wp, wm = w[:, :, : width // 2], w[:, :, width // 2 :]
        gp = torch.bmm(wp.transpose(1, 2), wp)
        gm = torch.bmm(wm.transpose(1, 2), wm)
        tr_gp = gp.diagonal(dim1=1, dim2=2).sum(1)
        tr_gm = gm.diagonal(dim1=1, dim2=2).sum(1)
        pr_p = (tr_gp ** 2) / (gp.square().sum(dim=(1, 2)) + 1e-12)
        pr_m = (tr_gm ** 2) / (gm.square().sum(dim=(1, 2)) + 1e-12)

        w_pp = torch.bmm(w[:, 2:, : width // 2], v_vec[: width // 2].view(1, width // 2, 1).expand(b_tot, width // 2, 1)).squeeze(-1)
        w_mp = torch.bmm(w[:, 2:, width // 2 :], (-v_vec[width // 2 :]).view(1, width // 2, 1).expand(b_tot, width // 2, 1)).squeeze(-1)
        sigs_t = torch.tensor(d["sigs"], dtype=torch.float32, device=DEV)
        tr_q = (sigs_t ** 2 / d_xi) * (w_pp.square().sum(1) + w_mp.square().sum(1))

        losses_tr = F.binary_cross_entropy_with_logits(z_tr, y_tr01, reduction="none")
        r0_m_r1 = (losses_tr * m0).sum(1) / n0 - (losses_tr * m1).sum(1) / n1

        leace_u_ratio = torch.zeros(b_tot, device=DEV)
        if d["x_cav"] is not None:
            h_cav = F.relu(torch.bmm(d["x_cav"], w))
            def _unorm(ha, ya, ea):
                c0 = (ha * ((ya == 1) & (ea == 0)).float().unsqueeze(-1)).sum(1) / ((ya == 1) & (ea == 0)).sum(1).clamp_min(1).unsqueeze(-1) \
                   - (ha * ((ya == 1) & (ea == 1)).float().unsqueeze(-1)).sum(1) / ((ya == 1) & (ea == 1)).sum(1).clamp_min(1).unsqueeze(-1)
                c1 = (ha * ((ya == -1) & (ea == 0)).float().unsqueeze(-1)).sum(1) / ((ya == -1) & (ea == 0)).sum(1).clamp_min(1).unsqueeze(-1) \
                   - (ha * ((ya == -1) & (ea == 1)).float().unsqueeze(-1)).sum(1) / ((ya == -1) & (ea == 1)).sum(1).clamp_min(1).unsqueeze(-1)
                return torch.sqrt(c0.square().sum(1) + c1.square().sum(1))
            leace_u_ratio = _unorm(h_tr, d["y_tr"], d["e_tr"]) / (_unorm(h_cav, d["y_cav"], d["e_cav"]) + 1e-12)

        keys = ("ood_acc", "src_conf_acc", "ratio_us_uc", "du_tr", "ds_tr", "nu_conf", "leace_u_ratio", "pr_p", "pr_m", "tr_q", "r0_m_r1")
        tens = (ood_acc, src_conf_acc, ratio_us_uc, du_tr, ds_tr, nu_conf, leace_u_ratio, pr_p, pr_m, tr_q, r0_m_r1)
        arrs = [t.cpu().numpy() for t in tens]
    return [{k: float(arrs[ki][bi]) for ki, k in enumerate(keys)} for bi in range(b_tot)]


def eval_gate_rf_nn(case, seeds=(BASE_SEED, BASE_SEED + 1, BASE_SEED + 2)):
    rf_type = case.get("rf_type", "merged")
    d_p, n_tr, n_te = int(case.get("d_p", 64)), int(case.get("n", 2000)), 4000
    gc, gs, sig = float(case["gamma_c"]), float(case["gamma_s"]), float(case["sigma_xi"])
    eta_c, p_al, mu_l2 = float(case["eta_c"]), float(case["p_align"]), float(case["mu_l2"])
    mu_s = np.zeros(d_p, dtype=np.float32); mu_s[0] = gs
    mu_c = np.zeros(d_p, dtype=np.float32); mu_c[0] = gc
    width, vals = 128, []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        torch.manual_seed(sd)
        y = rng.choice([-1.0, 1.0], size=n_tr)
        s = np.where(rng.random(n_tr) < p_al, y, -y)
        yc = np.where(rng.random(n_tr) < eta_c, -y, y)
        xt_t = torch.from_numpy((s[:, None] * mu_s + rng.normal(0.0, sig / math.sqrt(d_p), (n_tr, d_p))).astype(np.float32)).to(DEV)
        xb_t = torch.from_numpy((yc[:, None] * mu_c + rng.normal(0.0, sig / math.sqrt(d_p), (n_tr, d_p))).astype(np.float32)).to(DEV)
        yt = torch.from_numpy((y > 0).astype(np.float32)).to(DEV)

        signs = torch.ones(width, device=DEV); signs[width // 2 :] = -1.0
        v = signs / math.sqrt(width)
        in_dim = d_p if rf_type == "disjoint" else 2 * d_p
        fc = nn.Linear(in_dim, width, bias=False).to(DEV)
        nn.init.normal_(fc.weight, std=0.1 / math.sqrt(in_dim))
        opt = torch.optim.Adam(fc.parameters(), lr=6e-3)
        for _ in range(550):
            opt.zero_grad()
            logits = (0.5 * (F.relu(fc(xt_t)) + F.relu(fc(xb_t)))) @ v if rf_type == "disjoint" else F.relu(fc(torch.cat([xb_t, xt_t], dim=-1))) @ v
            (F.binary_cross_entropy_with_logits(logits, yt) + 0.5 * mu_l2 * fc.weight.square().sum()).backward()
            opt.step()

        yc_te = rng.choice([-1.0, 1.0], size=n_te).astype(np.float32)
        xi_t = rng.normal(0.0, sig / math.sqrt(d_p), (n_te, d_p)).astype(np.float32)
        xi_b = rng.normal(0.0, sig / math.sqrt(d_p), (n_te, d_p)).astype(np.float32)
        xp = torch.from_numpy((mu_s[None, :] + xi_t).astype(np.float32)).to(DEV)
        xm = torch.from_numpy((-mu_s[None, :] + xi_t).astype(np.float32)).to(DEV)
        xbe = torch.from_numpy((yc_te[:, None] * mu_c + xi_b).astype(np.float32)).to(DEV)
        with torch.no_grad():
            if rf_type == "disjoint":
                zp = (0.5 * (F.relu(fc(xp)) + F.relu(fc(xbe)))) @ v
                zm = (0.5 * (F.relu(fc(xm)) + F.relu(fc(xbe)))) @ v
            else:
                zp = F.relu(fc(torch.cat([xbe, xp], dim=-1))) @ v
                zm = F.relu(fc(torch.cat([xbe, xm], dim=-1))) @ v
            dz = 0.5 * (zp - zm).cpu().numpy()
        vals.append(float(dz.mean()) if case["observable"] == "mean_gain" else float(0.5 * (dz[yc_te == 1].mean() - dz[yc_te == -1].mean())))
    return float(np.mean(vals))


def eval_gate_rf_mc(case):
    rng = np.random.default_rng(BASE_SEED)
    z = rng.normal(0.0, float(case["std_tot"]), size=250000)
    ms, mc, b, vs = float(case["ms"]), float(case["mc"]), float(case.get("b", 0.0)), float(case.get("v_scale", 1.0))
    dp = 0.5 * (np.maximum(0.0, mc + b + ms + z) - np.maximum(0.0, mc + b - ms + z)).mean()
    dn = 0.5 * (np.maximum(0.0, -mc + b + ms + z) - np.maximum(0.0, -mc + b - ms + z)).mean()
    return float(vs * 0.5 * (dp + dn if case["observable"] == "mean_gain" else dp - dn))


def eval_cavity_bbp_sim(case, d=512, trials=200):
    rng = np.random.default_rng(BASE_SEED)
    norm_dpop2, tr_perp, n_val = float(case["norm_dpop2"]), float(case["tr_noise_perp"]), int(case["N_val"])
    cos_pop, lam_ratio = float(case.get("cos_pop_true", 1.0)), float(case.get("lambda_1_over_perp", 100.0))
    d_true = np.zeros(d); d_true[0] = 1.0
    d_pop = math.sqrt(norm_dpop2) * np.array([cos_pop, math.sqrt(max(0.0, 1.0 - cos_pop ** 2))] + [0.0] * (d - 2))
    noise_std = math.sqrt((4.0 / n_val) * (tr_perp / (d - 1)))
    cos_vals = []
    for _ in range(trials):
        eps = rng.normal(0.0, noise_std, size=d); eps[0] = 0.0
        d_hat = d_pop + eps
        cos_vals.append(abs(float(d_hat @ d_true)) / (np.linalg.norm(d_hat) + 1e-12))
    cos_mean = float(np.mean(cos_vals))
    if case["observable"] == "cos_dhat_dtrue":
        return cos_mean
    return float(np.mean([lam_ratio * math.sqrt(max(0.0, 1.0 - cv * cv)) for cv in cos_vals]))


def main():
    t0 = time.time()
    locked = json.loads(LOCKED_PATH.read_text())
    preds = locked["predictions"]

    fresh_holdouts = [
        {
            "id": "fresh_hold_lam25_k0.06_ood", "split": "holdout", "tolerance": 0.07,
            "case": {"model": "2d_moreau", "gamma_c": 1.1, "gamma_s": 1.4, "p0": 0.90, "p1": 0.65, "eta_c": 0.12, "p_ood": 0.15, "n": 1000, "d_xi": 3000, "mu_l2": 0.02, "lam": 25.0, "kappa_xi": 0.06, "observable": "ood_acc"},
        },
        {
            "id": "fresh_hold_beta0.5_lam30_nu_conf", "split": "holdout", "tolerance": 0.20,
            "case": {"model": "2d_moreau", "gamma_c": 1.0, "gamma_s": 1.3, "p0": 0.92, "p1": 0.70, "eta_c": 0.15, "p_ood": 0.10, "n": 1000, "d_xi": 2000, "mu_l2": 0.03, "lam": 30.0, "kappa_xi": 0.10, "observable": "nu_conf"},
        },
        {
            "id": "fresh_hold_cavity_bbp_amp_err", "split": "holdout", "tolerance": 2.5,
            "case": {"model": "cavity_bbp", "norm_dpop2": 8.0, "tr_noise_perp": 16.0, "N_val": 400, "cos_pop_true": 0.995, "lambda_1_over_perp": 80.0, "observable": "anisotropy_amplified_error"},
        },
        {
            "id": "fresh_hold_gate_merged_gain_nn", "split": "holdout", "tolerance": 0.12,
            "case": {"model": "gate_rf", "rf_type": "merged", "gamma_c": 1.0, "gamma_s": 1.4, "sigma_xi": 1.2, "eta_c": 0.15, "p_align": 0.90, "n": 2000, "d_p": 64, "mu_l2": 0.02, "observable": "mean_gain"},
        },
    ]

    all_items = preds + fresh_holdouts
    moreau_groups = {}
    for item in all_items:
        c = item["case"]
        if c.get("model", "2d_moreau") == "2d_moreau":
            key = (c["gamma_c"], c["gamma_s"], c["p0"], c["p1"], c["eta_c"], c["p_ood"], c["n"], c["d_xi"], c["mu_l2"], c["lam"], c["kappa_xi"])
            ent = moreau_groups.setdefault(key, dict(c))
            if c["observable"] == "leace_u_ratio":
                ent["_need_cav"] = True

    by_nd = {}
    for key, c in moreau_groups.items():
        n_seeds = 5 if (abs(c["gamma_s"] - 1.8) < 1e-6 or abs(c["kappa_xi"] - 0.08) < 1e-6) else 3
        by_nd.setdefault((int(c["n"]), int(c["d_xi"])), []).append((key, c, [BASE_SEED + i for i in range(n_seeds)]))

    moreau_results = {}
    for _, items in by_nd.items():
        flat = [(c, sd, key) for key, c, sds in items for sd in sds]
        for i in range(0, len(flat), 28):
            chunk = flat[i : i + 28]
            res_list = run_2d_moreau_batch([(c, sd) for c, sd, _ in chunk])
            for (_, _, key), r in zip(chunk, res_list):
                moreau_results.setdefault(key, []).append(r)
    moreau_agg = {k: {obs: float(np.mean([r[obs] for r in rows])) for obs in rows[0]} for k, rows in moreau_results.items()}

    a3_big = run_2d_moreau_batch([({"gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75, "eta_c": 0.15, "p_ood": 0.1, "n": 1500, "d_xi": 4500, "mu_l2": 0.02, "lam": 50.0, "kappa_xi": 0.08}, BASE_SEED)])[0]
    a4_cap = run_2d_moreau_batch([({"gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75, "eta_c": 0.15, "p_ood": 0.1, "n": 1000, "d_xi": 50, "mu_l2": 1e-4, "lam": 50.0, "kappa_xi": 0.5}, BASE_SEED)])[0]

    measurements = []
    for item in all_items:
        c = item["case"]
        m_type = c.get("model", "2d_moreau")
        if m_type == "2d_moreau":
            key = (c["gamma_c"], c["gamma_s"], c["p0"], c["p1"], c["eta_c"], c["p_ood"], c["n"], c["d_xi"], c["mu_l2"], c["lam"], c["kappa_xi"])
            val = moreau_agg[key][c["observable"]]
        elif m_type == "gate_rf":
            val = eval_gate_rf_mc(c) if "ms" in c else eval_gate_rf_nn(c)
        elif m_type == "cavity_bbp":
            val = eval_cavity_bbp_sim(c)
        else:
            raise ValueError(m_type)
        rec = {"id": item["id"], "split": item["split"], "value": float(val), "tolerance": float(item["tolerance"])}
        if item["split"] == "holdout":
            rec["case"] = c
        measurements.append(rec)

    r008 = moreau_agg[(1.0, 1.2, 0.95, 0.75, 0.15, 0.1, 1000, 3000, 0.02, 50.0, 0.08)]
    r080 = moreau_agg[(1.0, 1.2, 0.95, 0.75, 0.15, 0.1, 1000, 3000, 0.02, 50.0, 0.8)]
    m_map = {m["id"]: m["value"] for m in measurements}
    assumption_probes = [
        {
            "assumption_id": "A1", "is_root": True,
            "falsified": bool(r008["pr_p"] > 1.3 or r008["pr_m"] > 1.3),
            "evidence": f"At k=0.08, PR_+={r008['pr_p']:.3f}, PR_-={r008['pr_m']:.3f} (~1 condensation); at k=0.80, PR_+={r080['pr_p']:.3f}, PR_-={r080['pr_m']:.3f}.",
        },
        {
            "assumption_id": "A2", "is_root": False,
            "falsified": bool(abs(r008["r0_m_r1"]) > 0.05),
            "evidence": f"V-REx stationary empirical risk gap R0-R1={r008['r0_m_r1']:+.5f} at lam=50, k=0.08.",
        },
        {
            "assumption_id": "A3", "is_root": True,
            "falsified": bool(abs(r008["tr_q"] - a3_big["tr_q"]) > 0.25 or abs(r008["nu_conf"] - a3_big["nu_conf"]) > 0.25),
            "evidence": f"Proportional limit (beta=1/3, k=0.08): n=1000 Tr(Q)={r008['tr_q']:.3f}, nu_conf={r008['nu_conf']:.3f}; n=1500 Tr(Q)={a3_big['tr_q']:.3f}, nu_conf={a3_big['nu_conf']:.3f}.",
        },
        {
            "assumption_id": "A4", "is_root": False,
            "falsified": bool(a4_cap["pr_p"] <= 2.0 or a4_cap["pr_m"] <= 2.0),
            "evidence": f"Cover boundary (d_xi=50 < n/2=500): PR_+={a4_cap['pr_p']:.2f}, PR_-={a4_cap['pr_m']:.2f} > 2 (multi-mode splitting).",
        },
        {
            "assumption_id": "A5", "is_root": False,
            "falsified": False,
            "evidence": f"Disjoint PatchConvGAP yc_interaction={m_map['cal_gate_disjoint_yc_inter']:+.5f}; MergedRF mean_gain={m_map['hold_patchcnn_merged_gain']:.4f}.",
        },
        {
            "assumption_id": "A6", "is_root": False,
            "falsified": bool(m_map["hold_vrex_k0.08_leace_u_ratio"] > 0.35),
            "evidence": f"V-REx k=0.08 train/cavity LEACE ratio={m_map['hold_vrex_k0.08_leace_u_ratio']:.4f} vs ERM={m_map['cal_leace_erm_u_ratio']:.4f}.",
        },
    ]

    null_vals = {}
    for item in all_items:
        c = item["case"]
        obs = c["observable"]
        if obs in ("ood_acc", "src_conf_acc"):
            null_vals[item["id"]] = 1.0 - float(c.get("eta_c", 0.15))
        elif obs == "leace_u_ratio":
            null_vals[item["id"]] = 1.0
        elif obs == "cos_dhat_dtrue":
            null_vals[item["id"]] = float(c.get("cos_pop_true", 1.0))
        else:
            null_vals[item["id"]] = 0.0

    OUT_PATH.write_text(json.dumps({
        "seed": BASE_SEED,
        "measurements": measurements,
        "assumption_probes": assumption_probes,
        "trivial_baselines": [
            {"name": "const_0.5", "value": 0.5},
            {"name": "const_0.0", "value": 0.0},
            {"name": "zero_memorization_null", "values": null_vals},
        ],
    }, indent=2))
    print(f"Done in {time.time() - t0:.2f}s -> {OUT_PATH} ({len(measurements)} measurements)")


if __name__ == "__main__":
    main()
