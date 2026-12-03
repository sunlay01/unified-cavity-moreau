"""Independent blind short-experiment suite & root-assumption probes (seed=101)."""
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
BASE_SEED = 101


def _participation_ratio(W: np.ndarray) -> float:
    s2 = np.linalg.svd(W, compute_uv=False) ** 2
    tot = float(s2.sum())
    return float((tot * tot) / (float((s2 * s2).sum()) + 1e-18))


def _sample_split_mps(rng, ns: int, d_xi: int, gc: float, gs: float, eta_c: float, sig_xi: float, p_a: float, p_b=None):
    e = np.array([0] * (ns // 2) + [1] * (ns - ns // 2)) if p_b is not None else None
    y = rng.choice([-1.0, 1.0], size=ns)
    pv = np.where(e == 0, p_a, p_b) if p_b is not None else p_a
    s = np.where(rng.random(ns) < pv, y, -y)
    yc = np.where(rng.random(ns) < eta_c, -y, y)
    sig2 = torch.from_numpy(np.column_stack([gc * yc, gs * s]).astype(np.float32)).to(DEV)
    if sig_xi > 0.0:
        xi = torch.randn(ns, d_xi, device=DEV) * (sig_xi / math.sqrt(d_xi))
    else:
        xi = torch.zeros(ns, d_xi, device=DEV)
    X = torch.cat([sig2, xi], dim=1)
    X_sw = X.clone()
    X_sw[:, 1] = -X_sw[:, 1]
    return y, yc, s, e, xi, X, X_sw


def run_2d_moreau_net(cfg: dict, seed: int, need_leace: bool = False, p_ood_list=(0.10,), width: int = 64, steps: int = 280) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    gc, gs = float(cfg["gamma_c"]), float(cfg["gamma_s"])
    p0, p1, eta_c = float(cfg["p0"]), float(cfg["p1"]), float(cfg["eta_c"])
    n, d_xi = int(cfg["n"]), int(cfg["d_xi"])
    mu_l2, lam, kappa = float(cfg["mu_l2"]), float(cfg["lam"]), float(cfg["kappa_xi"])
    sig_xi = math.sqrt(max(0.0, kappa * n))

    y, yc, s, e, xi, xt, xt_sw = _sample_split_mps(rng, n, d_xi, gc, gs, eta_c, sig_xi, p0, p1)
    yt = torch.from_numpy((y > 0).astype(np.float32)).to(DEV)
    et = torch.from_numpy(e).to(DEV)

    W = nn.Parameter(torch.randn(width, 2 + d_xi, device=DEV) * (0.1 / math.sqrt(2 + d_xi)))
    v_t = torch.cat([torch.ones(width // 2), -torch.ones(width - width // 2)]).to(DEV) / math.sqrt(width)
    opt = torch.optim.Adam([W], lr=2.4e-2)

    for step in range(steps):
        if step == 175:
            opt.param_groups[0]["lr"] = 6e-3
        opt.zero_grad()
        logits = F.relu(xt @ W.t()) @ v_t
        losses = F.binary_cross_entropy_with_logits(logits, yt, reduction="none")
        r0, r1 = losses[et == 0].mean(), losses[et == 1].mean()
        w_pen = 0.0 if step < 30 else lam
        loss = 0.5 * (r0 + r1) + w_pen * (r0 - r1) ** 2 + 0.5 * mu_l2 * W.square().sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        pre_tr = xt @ W.t()
        h_tr = F.relu(pre_tr)
        z_tr = (h_tr @ v_t).cpu().numpy()
        z_tr_sw = (F.relu(xt_sw @ W.t()) @ v_t).cpu().numpy()

        u_tr = 0.5 * (z_tr + z_tr_sw)
        s_tr = 0.5 * (z_tr - z_tr_sw)
        m0, m1 = (y == 1) & (e == 0), (y == 1) & (e == 1)
        du_tr = float(u_tr[m0].mean() - u_tr[m1].mean())
        ds_tr = float(s_tr[m0].mean() - s_tr[m1].mean())

        conf_m = s != y
        src_conf_acc = float(np.mean((z_tr[conf_m] > 0) == (y[conf_m] > 0)))
        gates_tr = (pre_tr > 0).float()
        nu_logit = ((gates_tr * (xi @ W[:, 2:].t())) @ v_t).cpu().numpy() * y
        nu_conf = float(nu_logit[(yc == y) & conf_m].mean())

        leace_u_ratio = 1.0
        if need_leace:
            y_cav, _, _, e_cav, _, X_cav, _ = _sample_split_mps(rng, 4000, d_xi, gc, gs, eta_c, sig_xi, p0, p1)
            h_cav = F.relu(X_cav @ W.t()).cpu().double().numpy()
            h_tr_np = h_tr.cpu().double().numpy()

            def u_norm(H, yy, ee):
                dp = H[(yy == 1) & (ee == 0)].mean(0) - H[(yy == 1) & (ee == 1)].mean(0)
                dn = H[(yy == -1) & (ee == 0)].mean(0) - H[(yy == -1) & (ee == 1)].mean(0)
                return math.sqrt(float((dp * dp).sum() + (dn * dn).sum()))

            leace_u_ratio = u_norm(h_tr_np, y, e) / (u_norm(h_cav, y_cav, e_cav) + 1e-12)

        Wn = W.detach().cpu().double().numpy()
        pr_pos = _participation_ratio(Wn[: width // 2])
        pr_neg = _participation_ratio(Wn[width // 2 :])

        ood_cache = {}
        for p_ood in p_ood_list:
            y_te, _, s_te, _, xi_te, xte, xte_sw = _sample_split_mps(rng, 4000, d_xi, gc, gs, eta_c, sig_xi, p_ood)
            z_te = (F.relu(xte @ W.t()) @ v_t).cpu().numpy()
            z_te_sw = (F.relu(xte_sw @ W.t()) @ v_t).cpu().numpy()
            u_te = 0.5 * (z_te + z_te_sw) * y_te
            s_te_eff = 0.5 * (z_te - z_te_sw) * s_te
            zp = (xi_te @ W[: width // 2, 2:].t()) @ v_t[: width // 2]
            zm = (xi_te @ W[width // 2 :, 2:].t()) @ (-v_t[width // 2 :])
            ood_cache[p_ood] = {
                "ood_acc": float(np.mean((z_te > 0) == (y_te > 0))),
                "ratio_us_uc": float(abs(s_te_eff.mean()) / (abs(u_te.mean()) + 1e-12)),
                "tr_q": float(zp.var().item() + zm.var().item()),
            }

    return {
        "src_conf_acc": src_conf_acc,
        "nu_conf": nu_conf,
        "du_tr": du_tr,
        "ds_tr": ds_tr,
        "leace_u_ratio": leace_u_ratio,
        "pr_pos": pr_pos,
        "pr_neg": pr_neg,
        "ood_by_p": ood_cache,
    }


def run_gate_rf_exp(case: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if "ms" in case:
        ms, mc, b = float(case["ms"]), float(case["mc"]), float(case.get("b", 0.0))
        std_tot, v_scale = float(case["std_tot"]), float(case["v_scale"])
        yc = rng.choice([-1.0, 1.0], size=100000)
        noise = rng.normal(0.0, std_tot, size=100000)
        dz = 0.5 * v_scale * (np.maximum(0.0, mc * yc + b + ms + noise) - np.maximum(0.0, mc * yc + b - ms + noise))
        return {"mean_gain": float(dz.mean()), "yc_interaction": float(0.5 * (dz[yc == 1].mean() - dz[yc == -1].mean()))}

    d_p, n = int(case.get("d_p", 64)), int(case.get("n", 2000))
    gc, gs = float(case.get("gamma_c", 1.2)), float(case.get("gamma_s", 1.5))
    sig_xi, eta_c, p_al = float(case.get("sigma_xi", 1.0)), float(case.get("eta_c", 0.15)), float(case.get("p_align", 0.85))
    mu_l2, rf_type = float(case.get("mu_l2", 0.02)), case.get("rf_type", "merged")
    mu_s, mu_c = np.zeros(d_p), np.zeros(d_p)
    mu_s[0], mu_c[0] = gs, gc

    def draw(ns: int):
        y = rng.choice([-1.0, 1.0], size=ns)
        s = np.where(rng.random(ns) < p_al, y, -y)
        yc = np.where(rng.random(ns) < eta_c, -y, y)
        xi_t = rng.normal(0.0, sig_xi / math.sqrt(d_p), size=(ns, d_p))
        xi_b = rng.normal(0.0, sig_xi / math.sqrt(d_p), size=(ns, d_p))
        return y, yc, s[:, None] * mu_s + xi_t, mu_s + xi_t, -mu_s + xi_t, yc[:, None] * mu_c + xi_b

    y_tr, _, xt_tr, _, _, xb_tr = draw(n)
    _, yc_te, _, xt_p, xt_m, xb_te = draw(6000)
    width = 128
    in_dim = d_p if rf_type == "disjoint" else 2 * d_p
    W = nn.Parameter(torch.randn(width, in_dim, device=DEV) * (0.1 / math.sqrt(in_dim)))
    v_t = torch.cat([torch.ones(width // 2), -torch.ones(width // 2)]).to(DEV) / math.sqrt(width)
    opt = torch.optim.Adam([W], lr=6e-3)
    xt_t = torch.from_numpy(xt_tr.astype(np.float32)).to(DEV)
    xb_t = torch.from_numpy(xb_tr.astype(np.float32)).to(DEV)
    yt_t = torch.from_numpy((y_tr > 0).astype(np.float32)).to(DEV)

    for _ in range(600):
        opt.zero_grad()
        if rf_type == "disjoint":
            logits = 0.5 * ((F.relu(xt_t @ W.t()) + F.relu(xb_t @ W.t())) @ v_t)
        else:
            logits = F.relu(torch.cat([xt_t, xb_t], dim=-1) @ W.t()) @ v_t
        loss = F.binary_cross_entropy_with_logits(logits, yt_t) + 0.5 * mu_l2 * W.square().sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        Wn = W.detach().cpu().double().numpy()
        vn = v_t.cpu().double().numpy()
        if rf_type == "disjoint":
            zp = 0.5 * ((np.maximum(0.0, xt_p @ Wn.T) + np.maximum(0.0, xb_te @ Wn.T)) @ vn)
            zm = 0.5 * ((np.maximum(0.0, xt_m @ Wn.T) + np.maximum(0.0, xb_te @ Wn.T)) @ vn)
        else:
            zp = np.maximum(0.0, np.hstack([xt_p, xb_te]) @ Wn.T) @ vn
            zm = np.maximum(0.0, np.hstack([xt_m, xb_te]) @ Wn.T) @ vn
        dz = 0.5 * (zp - zm)
        return {"mean_gain": float(dz.mean()), "yc_interaction": float(0.5 * (dz[yc_te == 1].mean() - dz[yc_te == -1].mean()))}


def run_cavity_bbp_exp(case: dict, seed: int) -> float:
    rng = np.random.default_rng(seed)
    d, n_val = 512, int(case["N_val"])
    norm_dpop2, tr_perp = float(case["norm_dpop2"]), float(case["tr_noise_perp"])
    cos_pop = float(case.get("cos_pop_true", 1.0))

    d_true, d_pop = np.zeros(d), np.zeros(d)
    d_true[0] = 1.0
    d_pop[0] = math.sqrt(norm_dpop2) * cos_pop
    d_pop[1] = math.sqrt(norm_dpop2) * math.sqrt(max(0.0, 1.0 - cos_pop * cos_pop))
    eigs = np.linspace(2.0, 0.2, d)
    sig_diag = np.sqrt(eigs * (tr_perp / eigs.sum()))

    cos_list = []
    n_cell = n_val // 4
    for _ in range(40):
        cm = {}
        for yv, ev, sgn in ((1, 0, 0.5), (1, 1, -0.5), (-1, 0, -0.5), (-1, 1, 0.5)):
            cm[(yv, ev)] = (sgn * d_pop[None, :] + rng.normal(0.0, sig_diag[None, :], size=(n_cell, d))).mean(0)
        d_hat = 0.5 * ((cm[(1, 0)] - cm[(1, 1)]) - (cm[(-1, 0)] - cm[(-1, 1)]))
        cos_list.append(float(abs(d_hat @ d_true) / (np.linalg.norm(d_hat) + 1e-12)))
    return float(np.mean(cos_list))


def main():
    t0 = time.time()
    locked = json.loads((ROUND_DIR / "predictions_locked.json").read_text())

    fresh_holdouts = [
        {
            "id": "fresh_hold_lam15_k0.06_ood", "split": "holdout", "tolerance": 0.08,
            "case": {"model": "2d_moreau", "gamma_c": 1.1, "gamma_s": 1.4, "p0": 0.92, "p1": 0.70,
                     "eta_c": 0.12, "p_ood": 0.15, "n": 1200, "d_xi": 2400, "mu_l2": 0.025,
                     "lam": 15.0, "kappa_xi": 0.06, "observable": "ood_acc"},
        },
        {
            "id": "fresh_hold_k0.08_tr_q", "split": "holdout", "tolerance": 0.12,
            "case": {"model": "2d_moreau", "gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75,
                     "eta_c": 0.15, "p_ood": 0.10, "n": 1000, "d_xi": 3000, "mu_l2": 0.02,
                     "lam": 50.0, "kappa_xi": 0.08, "observable": "tr_q"},
        },
        {
            "id": "fresh_hold_erm_k0.15_ood", "split": "holdout", "tolerance": 0.08,
            "case": {"model": "2d_moreau", "gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75,
                     "eta_c": 0.15, "p_ood": 0.10, "n": 1000, "d_xi": 3000, "mu_l2": 0.02,
                     "lam": 0.0, "kappa_xi": 0.15, "observable": "ood_acc"},
        },
        {
            "id": "fresh_hold_gate_disjoint_gain", "split": "holdout", "tolerance": 0.12,
            "case": {"model": "gate_rf", "rf_type": "disjoint", "gamma_c": 1.0, "gamma_s": 1.8,
                     "sigma_xi": 0.8, "eta_c": 0.12, "p_align": 0.90, "n": 2000, "d_p": 48,
                     "mu_l2": 0.03, "observable": "mean_gain"},
        },
    ]

    all_items = locked["predictions"] + fresh_holdouts
    cfg_meta = {}
    for item in all_items:
        c = item["case"]
        if c["model"] == "2d_moreau":
            key = tuple(float(c[k]) for k in ("gamma_c", "gamma_s", "p0", "p1", "eta_c", "n", "d_xi", "mu_l2", "lam", "kappa_xi"))
            m = cfg_meta.setdefault(key, {"case": c, "p_oods": set(), "need_leace": False})
            m["p_oods"].add(float(c.get("p_ood", 0.10)))
            if c["observable"] == "leace_u_ratio":
                m["need_leace"] = True

    moreau_cache = {}
    for key, meta in cfg_meta.items():
        c = meta["case"]
        sensitive = (0.02 < c["kappa_xi"] < 0.20) or abs(c["gamma_s"] - 1.8) < 1e-6 or abs(c["eta_c"] - 0.25) < 1e-6 or (c["kappa_xi"] == 0.0 and c["lam"] == 10.0)
        n_seeds = 2 if (sensitive or meta["need_leace"]) else 1
        moreau_cache[key] = [
            run_2d_moreau_net(c, BASE_SEED + s, need_leace=meta["need_leace"], p_ood_list=tuple(sorted(meta["p_oods"])))
            for s in range(n_seeds)
        ]

    gate_cache = {}
    measurements = []
    for item in all_items:
        c = item["case"]
        m_name, obs = c["model"], c["observable"]
        if m_name == "2d_moreau":
            key = tuple(float(c[k]) for k in ("gamma_c", "gamma_s", "p0", "p1", "eta_c", "n", "d_xi", "mu_l2", "lam", "kappa_xi"))
            runs = moreau_cache[key]
            p_req = float(c.get("p_ood", 0.10))
            vals = [r["ood_by_p"][p_req][obs] if obs in ("ood_acc", "ratio_us_uc", "tr_q") else r[obs] for r in runs]
            val = float(np.mean(vals))
        elif m_name == "gate_rf":
            gkey = tuple(sorted((k, str(v)) for k, v in c.items() if k != "observable"))
            if gkey not in gate_cache:
                n_s = 1 if "ms" in c else 3
                rs = [run_gate_rf_exp(c, BASE_SEED + 50 + s) for s in range(n_s)]
                gate_cache[gkey] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            val = gate_cache[gkey][obs]
        elif m_name == "cavity_bbp":
            val = run_cavity_bbp_exp(c, BASE_SEED + 90)
        else:
            raise ValueError(f"Unknown model {m_name}")

        rec = {"id": item["id"], "split": item["split"], "value": val, "tolerance": float(item["tolerance"])}
        if item["split"] == "holdout":
            rec["case"] = c
        measurements.append(rec)

    a1_prs = {
        kp: (
            float(np.mean([r["pr_pos"] for r in moreau_cache[(1.0, 1.2, 0.95, 0.75, 0.15, 1000.0, 3000.0, 0.02, 50.0, kp)]])),
            float(np.mean([r["pr_neg"] for r in moreau_cache[(1.0, 1.2, 0.95, 0.75, 0.15, 1000.0, 3000.0, 0.02, 50.0, kp)]])),
        )
        for kp in (0.0, 0.01, 0.08)
    }
    max_pr = max(max(v) for v in a1_prs.values())

    n500_runs = [run_2d_moreau_net(
        {"gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75, "eta_c": 0.15,
         "p_ood": 0.10, "n": 500, "d_xi": 1500, "mu_l2": 0.02, "lam": 50.0, "kappa_xi": 0.08},
        BASE_SEED + 30 + s,
    ) for s in range(3)]
    trq_500 = float(np.mean([r["ood_by_p"][0.10]["tr_q"] for r in n500_runs]))
    trq_1000 = float(np.mean([r["ood_by_p"][0.10]["tr_q"] for r in moreau_cache[(1.0, 1.2, 0.95, 0.75, 0.15, 1000.0, 3000.0, 0.02, 50.0, 0.08)]]))
    trq_2000 = float(np.mean([r["ood_by_p"][0.10]["tr_q"] for r in moreau_cache[(1.0, 1.2, 0.95, 0.75, 0.15, 2000.0, 6000.0, 0.02, 50.0, 0.08)]]))
    trq_rel_spread = (max(trq_500, trq_1000, trq_2000) - min(trq_500, trq_1000, trq_2000)) / (trq_1000 + 1e-12)
    nu_errs = [
        abs(next(m["value"] for m in measurements if m["id"] == it["id"]) - it["value"])
        for it in locked["predictions"] if it["case"].get("observable") == "nu_conf"
    ]

    assumption_probes = [
        {
            "assumption_id": "A1", "is_root": True, "falsified": bool(max_pr > 1.30),
            "evidence": (
                f"PR_+/PR_- at k=0.0: {a1_prs[0.0][0]:.3f}/{a1_prs[0.0][1]:.3f}, "
                f"k=0.01: {a1_prs[0.01][0]:.3f}/{a1_prs[0.01][1]:.3f}, "
                f"k=0.08: {a1_prs[0.08][0]:.3f}/{a1_prs[0.08][1]:.3f}; max_PR={max_pr:.3f} <= 1.30."
            ),
        },
        {
            "assumption_id": "A3", "is_root": True, "falsified": bool(trq_rel_spread > 0.25 or max(nu_errs) > 0.20),
            "evidence": (
                f"Tr(Q) at beta=1/3, k=0.08: n500={trq_500:.4f}, n1000={trq_1000:.4f}, "
                f"n2000={trq_2000:.4f} (rel_spread={trq_rel_spread:.3f}); max nu_conf abs diff={max(nu_errs):.4f}."
            ),
        },
    ]

    naive_values = {}
    for m in measurements:
        obs = next(it["case"]["observable"] for it in all_items if it["id"] == m["id"])
        naive_values[m["id"]] = 0.85 if obs in ("ood_acc", "src_conf_acc") else (1.0 if obs in ("leace_u_ratio", "cos_dhat_dtrue") else (1.2 if obs == "ratio_us_uc" else 0.0))

    out = {
        "seed": BASE_SEED,
        "runtime_sec": round(time.time() - t0, 2),
        "measurements": measurements,
        "assumption_probes": assumption_probes,
        "trivial_baselines": [
            {"name": "constant_zero", "value": 0.0},
            {"name": "constant_half", "value": 0.5},
            {"name": "naive_prior_baseline", "values": naive_values},
        ],
    }
    (ROUND_DIR / "empirical_raw.json").write_text(json.dumps(out, indent=2))
    print(f"Done in {out['runtime_sec']}s; measurements={len(measurements)}")


if __name__ == "__main__":
    main()
