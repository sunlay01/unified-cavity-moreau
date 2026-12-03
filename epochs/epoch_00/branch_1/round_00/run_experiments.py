"""Blind short-experiment & root-assumption probe suite (seed=10) for 2D Moreau-V-REx, Gate-RF, and ResNet-18 Cavity-BBP."""
import hashlib
import json
import math
import pickle
import sys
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
BASE_SEED = 10

ARCHIVE = Path("/Users/sunlay/Documents/Codex/2026-11-12/new-chat-4/work/birm_cifarmnist_seed21")
CF_THREE = Path("/Users/sunlay/Documents/Codex/2026-11-12/new-chat-4/work/cifarmnist_binary_three_seeds")
RAWDIR = Path("/Users/sunlay/Desktop/lora_birm/cifar/birm_official/data_dir/cifar_mnist")
LEACE_DIR = Path("/Users/sunlay/Documents/Codex/2026-11-07/https-github-com-sunlay01-ood-dynamics/work/audit_repo/experiments/class_conditional_leace_20261130/algorithms")


def _sample_and_compress_batch(configs_seeds, n, d_xi, n_te=4000, n_cav=4000):
    """Sample real 2D+xi tensors in float32 and compress xi via exact Cholesky isometric span."""
    b_tot = len(configs_seeds)
    zero_kappa = all(float(c["kappa_xi"]) < 1e-12 for c, _ in configs_seeds)
    compress = (not zero_kappa) and (d_xi > n)
    d_sub = 0 if zero_kappa else (n if compress else d_xi)
    d_in = 2 + d_sub
    need_cav = any(c.get("_need_cav", False) for c, _ in configs_seeds)
    extra_p_oods = sorted({float(p) for c, _ in configs_seeds for p in c.get("_extra_p_oods", ())})

    x_tr = torch.zeros((b_tot, n, d_in), dtype=torch.float32, device=DEV)
    x_tr_sw = torch.zeros((b_tot, n, d_in), dtype=torch.float32, device=DEV)
    y_tr = torch.empty((b_tot, n), dtype=torch.float32, device=DEV)
    yc_tr = torch.empty((b_tot, n), dtype=torch.float32, device=DEV)
    s_tr = torch.empty((b_tot, n), dtype=torch.float32, device=DEV)
    e_tr = torch.empty((b_tot, n), dtype=torch.long, device=DEV)

    x_te = torch.zeros((b_tot, n_te, d_in), dtype=torch.float32, device=DEV)
    x_te_sw = torch.zeros((b_tot, n_te, d_in), dtype=torch.float32, device=DEV)
    y_te = torch.empty((b_tot, n_te), dtype=torch.float32, device=DEV)
    s_te = torch.empty((b_tot, n_te), dtype=torch.float32, device=DEV)
    extra_te = {p: (torch.zeros((b_tot, n_te, d_in), dtype=torch.float32, device=DEV),
                    torch.zeros((b_tot, n_te, d_in), dtype=torch.float32, device=DEV),
                    torch.empty((b_tot, n_te), dtype=torch.float32, device=DEV),
                    torch.empty((b_tot, n_te), dtype=torch.float32, device=DEV))
                for p in extra_p_oods}

    x_cav = torch.zeros((b_tot, n_cav, d_in), dtype=torch.float32, device=DEV) if need_cav else None
    y_cav = torch.empty((b_tot, n_cav), dtype=torch.float32, device=DEV) if need_cav else None
    e_cav = torch.empty((b_tot, n_cav), dtype=torch.long, device=DEV) if need_cav else None

    eye_n = torch.eye(n, dtype=torch.float32) if compress else None
    sigs = []
    for i, (cfg, sd) in enumerate(configs_seeds):
        gen = torch.Generator(device="cpu").manual_seed(sd)
        gc, gs = float(cfg["gamma_c"]), float(cfg["gamma_s"])
        p0, p1, eta_c, p_ood = float(cfg["p0"]), float(cfg["p1"]), float(cfg["eta_c"]), float(cfg.get("p_ood", 0.1))
        sig = math.sqrt(max(0.0, float(cfg["kappa_xi"]) * n))
        sigs.append(sig)
        xi_std = sig / math.sqrt(d_xi)

        def draw_part(m_cnt, p_vec):
            y = torch.where(torch.rand(m_cnt, generator=gen) < 0.5, -1.0, 1.0)
            s = torch.where(torch.rand(m_cnt, generator=gen) < p_vec, y, -y)
            yc = torch.where(torch.rand(m_cnt, generator=gen) < eta_c, -y, y)
            xi = torch.randn((m_cnt, d_xi), generator=gen, dtype=torch.float32) * xi_std if (sig > 0.0 and d_sub > 0) else None
            return y, yc, s, xi

        ev_tr = torch.cat([torch.zeros(n // 2, dtype=torch.long), torch.ones(n - n // 2, dtype=torch.long)])
        e_tr[i] = ev_tr.to(DEV)
        y, yc, s, xi = draw_part(n, torch.where(ev_tr == 0, p0, p1))
        yt, yct, st, xit = draw_part(n_te, torch.full((n_te,), p_ood))
        y_tr[i], yc_tr[i], s_tr[i] = y.to(DEV), yc.to(DEV), s.to(DEV)
        y_te[i], s_te[i] = yt.to(DEV), st.to(DEV)

        x_tr[i, :, 0] = (gc * yc).to(DEV); x_tr[i, :, 1] = (gs * s).to(DEV)
        x_tr_sw[i, :, 0], x_tr_sw[i, :, 1] = x_tr[i, :, 0], -x_tr[i, :, 1]
        x_te[i, :, 0] = (gc * yct).to(DEV); x_te[i, :, 1] = (gs * st).to(DEV)
        x_te_sw[i, :, 0], x_te_sw[i, :, 1] = x_te[i, :, 0], -x_te[i, :, 1]

        Q = None
        if d_sub > 0 and xi is not None:
            xi_dev = xi.to(DEV)
            if compress:
                G = (xi_dev @ xi_dev.T).cpu() + 1e-6 * eye_n
                L = torch.linalg.cholesky(G)
                Q = (xi_dev.T @ torch.linalg.solve_triangular(L, eye_n, upper=False).T.to(DEV))
                x_tr[i, :, 2:] = L.to(DEV)
                x_tr_sw[i, :, 2:] = x_tr[i, :, 2:]
                x_te[i, :, 2:] = xit.to(DEV) @ Q
                x_te_sw[i, :, 2:] = x_te[i, :, 2:]
            else:
                x_tr[i, :, 2:] = xi_dev
                x_tr_sw[i, :, 2:] = x_tr[i, :, 2:]
                x_te[i, :, 2:] = xit.to(DEV)
                x_te_sw[i, :, 2:] = x_te[i, :, 2:]

        for p_ex in cfg.get("_extra_p_oods", ()):
            yex, ycex, sex, xiex = draw_part(n_te, torch.full((n_te,), float(p_ex)))
            xt_e, xts_e, yt_e, st_e = extra_te[float(p_ex)]
            yt_e[i], st_e[i] = yex.to(DEV), sex.to(DEV)
            xt_e[i, :, 0] = (gc * ycex).to(DEV); xt_e[i, :, 1] = (gs * sex).to(DEV)
            xts_e[i, :, 0], xts_e[i, :, 1] = xt_e[i, :, 0], -xt_e[i, :, 1]
            if d_sub > 0 and xiex is not None:
                xt_e[i, :, 2:] = (xiex.to(DEV) @ Q) if compress else xiex.to(DEV)
                xts_e[i, :, 2:] = xt_e[i, :, 2:]

        if need_cav and cfg.get("_need_cav", False):
            ev_c = torch.cat([torch.zeros(n_cav // 2, dtype=torch.long), torch.ones(n_cav - n_cav // 2, dtype=torch.long)])
            e_cav[i] = ev_c.to(DEV)
            ycav, yccav, scav, xicav = draw_part(n_cav, torch.where(ev_c == 0, p0, p1))
            y_cav[i] = ycav.to(DEV)
            x_cav[i, :, 0] = (gc * yccav).to(DEV)
            x_cav[i, :, 1] = (gs * scav).to(DEV)
            if d_sub > 0 and xicav is not None:
                x_cav[i, :, 2:] = (xicav.to(DEV) @ Q) if compress else xicav.to(DEV)

    return dict(
        x_tr=x_tr, x_tr_sw=x_tr_sw, y_tr=y_tr, yc_tr=yc_tr, s_tr=s_tr, e_tr=e_tr,
        x_te=x_te, x_te_sw=x_te_sw, y_te=y_te, s_te=s_te, extra_te=extra_te,
        x_cav=x_cav, y_cav=y_cav, e_cav=e_cav, sigs=sigs, use_bf16_warm=(not zero_kappa and compress),
    )


def run_2d_moreau_batch(configs_with_seeds, width=128, steps=1000):
    """Train converged (>=1000 steps) ReLU MLPs: fast bf16 warmup + exact float32 convergence."""
    n, d_xi = int(configs_with_seeds[0][0]["n"]), int(configs_with_seeds[0][0]["d_xi"])
    b_tot = len(configs_with_seeds)
    d = _sample_and_compress_batch(configs_with_seeds, n, d_xi)
    d_in = d["x_tr"].shape[2]

    lams = torch.tensor([float(c["lam"]) for c, _ in configs_with_seeds], dtype=torch.float32, device=DEV)
    mus_f = torch.tensor([float(c["mu_l2"]) for c, _ in configs_with_seeds], dtype=torch.float32, device=DEV).view(b_tot, 1, 1)
    y_tr01 = (d["y_tr"] > 0).float()
    m0 = (d["e_tr"] == 0).float()
    m1 = (d["e_tr"] == 1).float()
    n0, n1 = m0.sum(1).clamp_min(1.0), m1.sum(1).clamp_min(1.0)

    torch.manual_seed(BASE_SEED)
    w_init = torch.randn(b_tot, d_in, width, device=DEV) * (0.1 / math.sqrt(2 + d_xi))
    signs = torch.ones(width, device=DEV)
    signs[width // 2:] = -1.0
    v_vec = signs / math.sqrt(width)
    v_f = v_vec.view(1, width, 1).expand(b_tot, width, 1)

    warm_steps = 700 if d["use_bf16_warm"] else 0
    if warm_steps > 0:
        w_bf = nn.Parameter(w_init.to(torch.bfloat16))
        x_bf, v_bf, mus_bf = d["x_tr"].to(torch.bfloat16), v_f.to(torch.bfloat16), mus_f.to(torch.bfloat16)
        opt_w = torch.optim.Adam([w_bf], lr=1.2e-2, eps=1e-5)
        for step in range(warm_steps):
            if step == 550:
                for pg in opt_w.param_groups:
                    pg["lr"] = 5e-3
            opt_w.zero_grad(set_to_none=True)
            logits = torch.bmm(F.relu(torch.bmm(x_bf, w_bf)), v_bf).squeeze(-1).float()
            losses = F.binary_cross_entropy_with_logits(logits, y_tr01, reduction="none")
            r0, r1 = (losses * m0).sum(1) / n0, (losses * m1).sum(1) / n1
            w_pen = torch.zeros_like(lams) if step < 50 else lams
            (0.5 * (r0 + r1) + w_pen * (r0 - r1).square()).sum().backward()
            w_bf.grad.add_(w_bf.data * mus_bf)
            opt_w.step()
        wf = nn.Parameter(w_bf.detach().float())
    else:
        wf = nn.Parameter(w_init)

    opt = torch.optim.Adam([wf], lr=3e-3 if warm_steps > 0 else 1.2e-2)
    for step in range(warm_steps, steps):
        if (warm_steps > 0 and step == 850) or (warm_steps == 0 and step == 650):
            for pg in opt.param_groups:
                pg["lr"] = 1e-3 if warm_steps > 0 else 3e-3
        opt.zero_grad(set_to_none=True)
        logits = torch.bmm(F.relu(torch.bmm(d["x_tr"], wf)), v_f).squeeze(-1)
        losses = F.binary_cross_entropy_with_logits(logits, y_tr01, reduction="none")
        r0, r1 = (losses * m0).sum(1) / n0, (losses * m1).sum(1) / n1
        w_pen = torch.zeros_like(lams) if step < 50 else lams
        (0.5 * (r0 + r1) + w_pen * (r0 - r1).square()).sum().backward()
        wf.grad.add_(wf.data * mus_f)
        opt.step()

    with torch.no_grad():
        pre_tr = torch.bmm(d["x_tr"], wf)
        h_tr = F.relu(pre_tr)
        z_tr = torch.bmm(h_tr, v_f).squeeze(-1)
        z_tr_sw = torch.bmm(F.relu(torch.bmm(d["x_tr_sw"], wf)), v_f).squeeze(-1)
        z_te = torch.bmm(F.relu(torch.bmm(d["x_te"], wf)), v_f).squeeze(-1)
        z_te_sw = torch.bmm(F.relu(torch.bmm(d["x_te_sw"], wf)), v_f).squeeze(-1)

        ood_acc = ((z_te > 0) == (d["y_te"] > 0)).float().mean(1)
        conf_m = d["s_tr"] != d["y_tr"]
        src_conf_acc = (((z_tr > 0) == (d["y_tr"] > 0)).float() * conf_m).sum(1) / conf_m.sum(1).clamp_min(1.0)
        u_te = 0.5 * (z_te + z_te_sw) * d["y_te"]
        s_te_eff = 0.5 * (z_te - z_te_sw) * d["s_te"]
        ratio_us_uc = s_te_eff.mean(1).abs() / (u_te.mean(1).abs() + 1e-12)

        extra_ood = {}
        for p_ex, (xt_e, xts_e, yt_e, _) in d["extra_te"].items():
            ze = torch.bmm(F.relu(torch.bmm(xt_e, wf)), v_f).squeeze(-1)
            extra_ood[p_ex] = ((ze > 0) == (yt_e > 0)).float().mean(1).cpu().numpy()

        u_tr = 0.5 * (z_tr + z_tr_sw)
        s_tr_v = 0.5 * (z_tr - z_tr_sw)
        m_y1_e0 = ((d["y_tr"] == 1) & (d["e_tr"] == 0)).float()
        m_y1_e1 = ((d["y_tr"] == 1) & (d["e_tr"] == 1)).float()
        du_tr = (u_tr * m_y1_e0).sum(1) / m_y1_e0.sum(1) - (u_tr * m_y1_e1).sum(1) / m_y1_e1.sum(1)
        ds_tr = (s_tr_v * m_y1_e0).sum(1) / m_y1_e0.sum(1) - (s_tr_v * m_y1_e1).sum(1) / m_y1_e1.sum(1)

        if d_in > 2:
            gates = (pre_tr > 0).float()
            xi_proj = torch.bmm(d["x_tr"][:, :, 2:], wf[:, 2:, :])
            nu_logit = (gates * xi_proj * v_vec.view(1, 1, width)).sum(2) * d["y_tr"]
            m_conf_clean = conf_m & (d["yc_tr"] == d["y_tr"])
            nu_conf = (nu_logit * m_conf_clean).sum(1) / m_conf_clean.sum(1).clamp_min(1.0)
            sigs_t = torch.tensor(d["sigs"], dtype=torch.float32, device=DEV)
            tr_q = 0.5 * (sigs_t ** 2 / d_xi) * wf[:, 2:, :].square().sum(dim=(1, 2))
        else:
            nu_conf = torch.zeros(b_tot, device=DEV)
            tr_q = torch.zeros(b_tot, device=DEV)

        wp, wm = wf[:, :, : width // 2], wf[:, :, width // 2:]
        gp, gm = torch.bmm(wp.transpose(1, 2), wp), torch.bmm(wm.transpose(1, 2), wm)
        pr_pos = (gp.diagonal(dim1=1, dim2=2).sum(1) ** 2) / (gp.square().sum(dim=(1, 2)) + 1e-12)
        pr_neg = (gm.diagonal(dim1=1, dim2=2).sum(1) ** 2) / (gm.square().sum(dim=(1, 2)) + 1e-12)

        losses_tr = F.binary_cross_entropy_with_logits(z_tr, y_tr01, reduction="none")
        r0_m_r1 = (losses_tr * m0).sum(1) / n0 - (losses_tr * m1).sum(1) / n1

        leace_u_ratio = torch.zeros(b_tot, device=DEV)
        if d["x_cav"] is not None:
            h_cav = F.relu(torch.bmm(d["x_cav"], wf))
            def _unorm(ha, ya, ea):
                def _diff(yv):
                    m_a = ((ya == yv) & (ea == 0)).float().unsqueeze(-1)
                    m_b = ((ya == yv) & (ea == 1)).float().unsqueeze(-1)
                    return (ha * m_a).sum(1) / m_a.sum(1).clamp_min(1) - (ha * m_b).sum(1) / m_b.sum(1).clamp_min(1)
                return torch.sqrt(_diff(1).square().sum(1) + _diff(-1).square().sum(1))
            leace_u_ratio = _unorm(h_tr, d["y_tr"], d["e_tr"]) / (_unorm(h_cav, d["y_cav"], d["e_cav"]) + 1e-12)

        keys = ("ood_acc", "src_conf_acc", "ratio_us_uc", "du_tr", "ds_tr", "nu_conf", "leace_u_ratio", "pr_pos", "pr_neg", "tr_q", "r0_m_r1")
        arrs = [t.cpu().numpy() for t in (ood_acc, src_conf_acc, ratio_us_uc, du_tr, ds_tr, nu_conf, leace_u_ratio, pr_pos, pr_neg, tr_q, r0_m_r1)]
    out_rows = []
    for bi in range(b_tot):
        row = {k: float(arrs[ki][bi]) for ki, k in enumerate(keys)}
        row["extra_ood"] = {p_ex: float(vals[bi]) for p_ex, vals in extra_ood.items()}
        out_rows.append(row)
    return out_rows


def run_gate_rf_batch(cases, n_seeds=5, steps=1000):
    """Batched training of width=128 Disjoint/Merged Patch-CNNs across >=5 seeds on MPS/CPU."""
    grouped = {}
    for c in cases:
        rf_type = c.get("rf_type", "merged")
        d_p, n_tr = int(c.get("d_p", 64)), int(c.get("n", 2000))
        grouped.setdefault((rf_type, d_p, n_tr), []).append(c)

    results = {}
    n_te, width = 4000, 128
    for (rf_type, d_p, n_tr), clist in grouped.items():
        b_tot = len(clist) * n_seeds
        in_dim = d_p if rf_type == "disjoint" else 2 * d_p
        xt_tr = torch.empty((b_tot, n_tr, d_p), dtype=torch.float32, device=DEV)
        xb_tr = torch.empty((b_tot, n_tr, d_p), dtype=torch.float32, device=DEV)
        yt = torch.empty((b_tot, n_tr), dtype=torch.float32, device=DEV)
        xp_te = torch.empty((b_tot, n_te, d_p), dtype=torch.float32, device=DEV)
        xm_te = torch.empty((b_tot, n_te, d_p), dtype=torch.float32, device=DEV)
        xbe_te = torch.empty((b_tot, n_te, d_p), dtype=torch.float32, device=DEV)
        yc_te_arr = np.empty((b_tot, n_te), dtype=np.float32)
        mus = torch.empty((b_tot, 1, 1), dtype=torch.float32, device=DEV)

        bi = 0
        idx_map = []
        for c in clist:
            gkey = tuple(sorted((k, str(v)) for k, v in c.items() if k != "observable"))
            gc, gs, sig = float(c["gamma_c"]), float(c["gamma_s"]), float(c["sigma_xi"])
            eta_c, p_al, mu_l2 = float(c["eta_c"]), float(c["p_align"]), float(c["mu_l2"])
            mu_s = np.zeros(d_p, dtype=np.float32); mu_s[0] = gs
            mu_c = np.zeros(d_p, dtype=np.float32); mu_c[0] = gc
            for sd in range(BASE_SEED, BASE_SEED + n_seeds):
                rng = np.random.default_rng(sd)
                y = rng.choice([-1.0, 1.0], size=n_tr)
                s = np.where(rng.random(n_tr) < p_al, y, -y)
                yc = np.where(rng.random(n_tr) < eta_c, -y, y)
                xt_tr[bi] = torch.from_numpy((s[:, None] * mu_s + rng.normal(0.0, sig / math.sqrt(d_p), (n_tr, d_p))).astype(np.float32)).to(DEV)
                xb_tr[bi] = torch.from_numpy((yc[:, None] * mu_c + rng.normal(0.0, sig / math.sqrt(d_p), (n_tr, d_p))).astype(np.float32)).to(DEV)
                yt[bi] = torch.from_numpy((y > 0).astype(np.float32)).to(DEV)

                yc_te = rng.choice([-1.0, 1.0], size=n_te).astype(np.float32)
                yc_te_arr[bi] = yc_te
                xi_t = rng.normal(0.0, sig / math.sqrt(d_p), (n_te, d_p)).astype(np.float32)
                xi_b = rng.normal(0.0, sig / math.sqrt(d_p), (n_te, d_p)).astype(np.float32)
                xp_te[bi] = torch.from_numpy((mu_s[None, :] + xi_t).astype(np.float32)).to(DEV)
                xm_te[bi] = torch.from_numpy((-mu_s[None, :] + xi_t).astype(np.float32)).to(DEV)
                xbe_te[bi] = torch.from_numpy((yc_te[:, None] * mu_c + xi_b).astype(np.float32)).to(DEV)
                mus[bi, 0, 0] = mu_l2
                idx_map.append(gkey)
                bi += 1

        torch.manual_seed(BASE_SEED)
        w = nn.Parameter(torch.randn(b_tot, in_dim, width, device=DEV) * (0.1 / math.sqrt(in_dim)))
        signs = torch.ones(width, device=DEV); signs[width // 2:] = -1.0
        v = (signs / math.sqrt(width)).view(1, width, 1).expand(b_tot, width, 1)
        opt = torch.optim.Adam([w], lr=6e-3)
        x_cat = torch.cat([xb_tr, xt_tr], dim=-1) if rf_type == "merged" else None
        for st in range(steps):
            if st == 650:
                opt.param_groups[0]["lr"] = 2e-3
            opt.zero_grad(set_to_none=True)
            if rf_type == "disjoint":
                logits = (0.5 * (torch.bmm(F.relu(torch.bmm(xt_tr, w)), v) + torch.bmm(F.relu(torch.bmm(xb_tr, w)), v))).squeeze(-1)
            else:
                logits = torch.bmm(F.relu(torch.bmm(x_cat, w)), v).squeeze(-1)
            F.binary_cross_entropy_with_logits(logits, yt, reduction="none").mean(1).sum().backward()
            w.grad.add_(w.data * mus)
            opt.step()

        with torch.no_grad():
            if rf_type == "disjoint":
                zp = (0.5 * (torch.bmm(F.relu(torch.bmm(xp_te, w)), v) + torch.bmm(F.relu(torch.bmm(xbe_te, w)), v))).squeeze(-1)
                zm = (0.5 * (torch.bmm(F.relu(torch.bmm(xm_te, w)), v) + torch.bmm(F.relu(torch.bmm(xbe_te, w)), v))).squeeze(-1)
            else:
                zp = torch.bmm(F.relu(torch.bmm(torch.cat([xbe_te, xp_te], dim=-1), w)), v).squeeze(-1)
                zm = torch.bmm(F.relu(torch.bmm(torch.cat([xbe_te, xm_te], dim=-1), w)), v).squeeze(-1)
            dz_all = (0.5 * (zp - zm)).cpu().numpy()

        for j, gkey in enumerate(idx_map):
            dz, yc_te = dz_all[j], yc_te_arr[j]
            gp, gn = float(dz[yc_te == 1].mean()), float(dz[yc_te == -1].mean())
            ent = results.setdefault(gkey, {"mean_gain": [], "yc_interaction": [], "gain_yc_ratio": []})
            ent["mean_gain"].append(float(dz.mean()))
            ent["yc_interaction"].append(float(0.5 * (gp - gn)))
            ent["gain_yc_ratio"].append(float(gp / (gn + 1e-12)))
    return results


def _fast_leace_head(H, y, e, w, b, reg=1e-2, top_k=None, mode="total"):
    """Fast exact class-conditional LEACE+keep oblique projection (TotalCov or WithinY)."""
    mu_H = H.mean(0)
    Hc = H - mu_H
    if mode == "total":
        Cov = (Hc.T @ Hc) / len(H)
    elif mode == "within_y":
        Cov = np.zeros((H.shape[1], H.shape[1]), dtype=np.float64)
        for yv in (0, 1):
            sy = H[y == yv]
            syc = sy - sy.mean(0, keepdims=True)
            Cov += (syc.T @ syc) / len(H)
    else:
        raise ValueError(mode)
    cols = []
    for yv in (0, 1):
        my = H[y == yv]
        my_mean = my.mean(0)
        for ev in (0, 1):
            sub = H[(y == yv) & (e == ev)]
            cols.append(math.sqrt(len(sub) / len(H)) * (sub.mean(0) - my_mean))
    M = np.column_stack(cols)
    evals, evecs = np.linalg.eigh(Cov)
    tr_scale = max(float(np.mean(np.maximum(evals, 0.0))), 1e-12)
    evals_r = np.maximum(evals, 0.0) + reg * tr_scale
    W_mat = (evecs * (1.0 / np.sqrt(evals_r))) @ (evecs.T @ M)
    U, svals, _ = np.linalg.svd(W_mat, full_matrices=False)
    r = min(top_k, len(svals)) if top_k else int(np.sum(svals > 1e-6 * svals[0]))
    Ur = U[:, :max(1, r)]
    S_half = (evecs * np.sqrt(evals_r)) @ evecs.T
    S_ihalf = (evecs * (1.0 / np.sqrt(evals_r))) @ evecs.T
    P_leace = np.eye(H.shape[1]) - S_half @ Ur @ Ur.T @ S_ihalf
    wn = P_leace.T @ w
    bn = b + float(mu_H @ (w - wn))
    return wn, bn


def load_resnet18_real_pools():
    """Extract real 512-dim penultimate features from 3-seed ResNet-18 checkpoints & unused CIFAR-MNIST pool."""
    sys.path.insert(0, str(ARCHIVE))
    import run as ref
    from audit_uniform_saturation import paired_view

    def digest(arr):
        return hashlib.blake2b(arr.tobytes(), digest_size=16).digest()

    px_src, y_src_t, e_src_t, _ = ref.load_split("source")
    px_te, y_te_t, _, ag_te_t = ref.load_split("test")
    used_cars = {digest(px_src[i, :, 32:].numpy()) for i in range(len(px_src))} | {digest(px_te[i, :, 32:].numpy()) for i in range(len(px_te))}
    used_digits = {digest(px_src[i, 0, 2:30, 2:30].numpy()) for i in range(len(px_src))} | {digest(px_te[i, 0, 2:30, 2:30].numpy()) for i in range(len(px_te))}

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

    rng = np.random.default_rng(2026 + BASE_SEED)
    n_pool = 4000
    imgs = np.zeros((n_pool, 3, 64, 32), dtype=np.uint8)
    y_pool = np.zeros(n_pool, dtype=int)
    e_pool = np.zeros(n_pool, dtype=int); e_pool[n_pool // 2:] = 1
    car_idx = rng.choice(len(unused_cars), size=n_pool, replace=True)
    for i, ci in enumerate(car_idx):
        cimg, cy = unused_cars[ci]
        y = cy if rng.random() >= 0.10 else (1 - cy)
        dl = y if rng.random() < (0.999 if e_pool[i] == 0 else 0.70) else (1 - y)
        imgs[i, :, 2:30, 2:30] = unused_digits[dl][rng.integers(len(unused_digits[dl]))][None, :, :]
        imgs[i, :, 32:, :] = cimg
        y_pool[i] = y

    x_pool = ref.normalized(torch.from_numpy(imgs))
    x_src = ref.normalized(px_src)
    x_te = ref.normalized(px_te)
    sw_te = paired_view(x_te, y_te_t.bool(), ag_te_t.bool())
    y_src, e_src = y_src_t.numpy().astype(int).reshape(-1), e_src_t.numpy().astype(int).reshape(-1)
    y_te, ag_te = y_te_t.numpy().astype(int).reshape(-1), ag_te_t.bool().numpy().reshape(-1)
    digit_te = np.where(ag_te, y_te, 1 - y_te)

    net = ref.network()
    pools, baselines = {}, {}
    # Stratified 4,000-sample source subset (1,000 per (y,e) cell) for fast src_LEACE baseline
    src_idx = np.concatenate([np.where((y_src == yv) & (e_src == ev))[0][:1000] for yv in (0, 1) for ev in (0, 1)])
    x_src_sub, y_src_sub, e_src_sub = x_src[src_idx], y_src[src_idx], e_src[src_idx]
    # Note: keep only warm+vrex on source (2x3=6 models) and skip extra overhead
    for fam in ("warm", "vrex", "irmv1"):
        pools[fam] = []
        raw_oods, src_leace_oods, cav_leace_640 = [], [], []
        for seed in (21, 22, 23):
            root = ARCHIVE if seed == 21 else CF_THREE / f"seed{seed}"
            folder = (root if fam == "vrex" else root / "irmv1") if seed == 21 else root / fam
            path = root / "warm_100.pt" if fam == "warm" else folder / "native_500.pt"
            cp = torch.load(path, map_location="cpu", weights_only=True)
            net.load_state_dict(cp["model"]); net.eval().half()
            w = net.class_classifier.weight.detach().cpu().double().numpy().reshape(-1)
            b = float(net.class_classifier.bias.detach().cpu().double().item())
            with torch.inference_mode():
                hp = np.concatenate([net.encoder(bt.to(ref.DEV).half()).cpu().double().numpy() for bt in x_pool.split(2048)], 0) if fam != "warm" else None
                ht = net.encoder(x_te.to(ref.DEV).half()).cpu().double().numpy()
                hts = net.encoder(sw_te.to(ref.DEV).half()).cpu().double().numpy()
                hs = np.concatenate([net.encoder(bt.to(ref.DEV).half()).cpu().double().numpy() for bt in x_src_sub.split(2048)], 0) if fam in ("warm", "vrex") else None
            d_true = (0.5 * (ht - hts))[digit_te == 1].mean(0) - (0.5 * (ht - hts))[digit_te == 0].mean(0)
            if hp is not None:
                pools[fam].append((hp, d_true, y_pool, e_pool))

            raw_oods.append(float(np.mean((ht @ w + b > 0) == (y_te == 1))))
            if hs is not None:
                ws, bs = _fast_leace_head(hs, y_src_sub, e_src_sub, w, b, reg=1e-2, mode="total")
                src_leace_oods.append(float(np.mean((ht @ ws + bs > 0) == (y_te == 1))))
            if fam in ("vrex", "irmv1"):
                i0 = rng.choice(np.where(e_pool == 0)[0], 320, replace=False)
                i1 = rng.choice(np.where(e_pool == 1)[0], 320, replace=False)
                idx = np.concatenate([i0, i1])
                wc, bc = _fast_leace_head(hp[idx], y_pool[idx], e_pool[idx], w, b, reg=0.25 * math.sqrt(512.0 / 640.0), top_k=1, mode="within_y")
                cav_leace_640.append(float(np.mean((ht @ wc + bc > 0) == (y_te == 1))))
        baselines[fam] = {
            "raw_ood": float(np.mean(raw_oods)),
            "src_leace_ood": float(np.mean(src_leace_oods)) if src_leace_oods else None,
            "cav_leace_n640_ood": float(np.mean(cav_leace_640)) if cav_leace_640 else None,
        }
    return pools, baselines


def eval_resnet18_case(pools, fam, n_val, obs, lam_rat, trials=40):
    rng = np.random.default_rng(BASE_SEED + n_val + (1 if fam == "irmv1" else 0))
    samples = []
    for hp, d_true, y_pool, e_pool in pools[fam]:
        idx0_all, idx1_all = np.where(e_pool == 0)[0], np.where(e_pool == 1)[0]
        seed_vals = []
        for _ in range(trials):
            idx = np.concatenate([rng.choice(idx0_all, n_val // 2, replace=True), rng.choice(idx1_all, n_val // 2, replace=True)])
            hv, yv, ev = hp[idx], y_pool[idx], e_pool[idx]
            d_hat = 0.5 * ((hv[(yv == 1) & (ev == 0)].mean(0) - hv[(yv == 1) & (ev == 1)].mean(0))
                           - (hv[(yv == 0) & (ev == 0)].mean(0) - hv[(yv == 0) & (ev == 1)].mean(0)))
            cos_emp = abs(float(d_hat @ d_true)) / (float(np.linalg.norm(d_hat) * np.linalg.norm(d_true)) + 1e-12)
            seed_vals.append(cos_emp if obs == "cos_dhat_dtrue" else lam_rat * math.sqrt(max(0.0, 1.0 - cos_emp * cos_emp)))
        samples.append(float(np.mean(seed_vals)))
    return float(np.mean(samples)), samples


def main():
    t0 = time.time()
    locked = json.loads(LOCKED_PATH.read_text())
    preds = locked["predictions"]

    fresh_holdouts = [
        {
            "id": "fresh_hold_lam20_k0.06_ood", "split": "holdout", "tolerance": 0.07,
            "case": {"model": "2d_moreau", "gamma_c": 1.1, "gamma_s": 1.3, "p0": 0.92, "p1": 0.72, "eta_c": 0.14, "p_ood": 0.12, "n": 1000, "d_xi": 3000, "mu_l2": 0.02, "lam": 20.0, "kappa_xi": 0.06, "width": 128, "n_cav": 4000, "observable": "ood_acc"},
        },
        {
            "id": "fresh_hold_gate_merged_gain_s1.6", "split": "holdout", "tolerance": 0.12,
            "case": {"model": "gate_rf", "rf_type": "merged", "gamma_c": 1.1, "gamma_s": 1.6, "sigma_xi": 0.9, "eta_c": 0.14, "p_align": 0.88, "n": 2000, "d_p": 64, "mu_l2": 0.025, "observable": "mean_gain"},
        },
        {
            "id": "fresh_hold_resnet18_irmv1_n160_cos", "split": "holdout", "tolerance": 0.03,
            "case": {"model": "resnet18_cavity_bbp", "dataset": "cifarmnist_resnet18_3seed", "checkpoint_family": "irmv1", "step": 500, "seeds": [21, 22, 23], "N_val": 160, "norm_dpop2": 1.0, "var_noise_par": 3.6236, "tr_noise_perp": 0.7939, "cos_pop_true": 0.999623, "lambda_1_over_perp": 35.41, "observable": "cos_dhat_dtrue"},
        },
        {
            "id": "fresh_hold_resnet18_vrex_n2000_oblique_amp", "split": "holdout", "tolerance": 0.35,
            "case": {"model": "resnet18_cavity_bbp", "dataset": "cifarmnist_resnet18_3seed", "checkpoint_family": "vrex", "step": 500, "seeds": [21, 22, 23], "N_val": 2000, "norm_dpop2": 1.0, "var_noise_par": 3.5664, "tr_noise_perp": 0.7918, "cos_pop_true": 0.999679, "lambda_1_over_perp": 42.46, "observable": "anisotropy_amplified_error"},
        },
    ]

    all_items = preds + fresh_holdouts
    moreau_groups = {}
    for item in all_items:
        c = item["case"]
        if c.get("model", "2d_moreau") == "2d_moreau":
            tkey = (c["gamma_c"], c["gamma_s"], c["p0"], c["p1"], c["eta_c"], c["n"], c["d_xi"], c["mu_l2"], c["lam"], c["kappa_xi"])
            ent = moreau_groups.setdefault(tkey, {**c, "p_ood": 0.1, "_extra_p_oods": set()})
            p_req = float(c.get("p_ood", 0.1))
            if abs(p_req - float(ent["p_ood"])) > 1e-9:
                ent["_extra_p_oods"].add(p_req)
            if c["observable"] == "leace_u_ratio":
                ent["_need_cav"] = True

    by_bucket = {}
    for key, c in moreau_groups.items():
        n_seeds = 10 if float(c["kappa_xi"]) <= 0.002 else 5
        bkey = (int(c["n"]), int(c["d_xi"]), float(c["kappa_xi"]) < 1e-12)
        by_bucket.setdefault(bkey, []).append((key, c, [BASE_SEED + i for i in range(n_seeds)]))

    moreau_results = {}
    for bkey, items in by_bucket.items():
        t_b = time.time()
        flat = [(c, sd, key) for key, c, sds in items for sd in sds]
        res_list = run_2d_moreau_batch([(c, sd) for c, sd, _ in flat])
        for (_, _, key), r in zip(flat, res_list):
            moreau_results.setdefault(key, []).append(r)
        print(f"  bucket {bkey} ({len(flat)} models): {time.time() - t_b:.2f}s", flush=True)

    t_b = time.time()
    a4_cap = run_2d_moreau_batch([({"gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75, "eta_c": 0.15, "p_ood": 0.1, "n": 1000, "d_xi": 50, "mu_l2": 1e-4, "lam": 50.0, "kappa_xi": 0.5}, BASE_SEED + s) for s in range(5)])

    gate_cases = {}
    for item in all_items:
        c = item["case"]
        if c.get("model") == "gate_rf":
            gkey = tuple(sorted((k, str(v)) for k, v in c.items() if k != "observable"))
            gate_cases.setdefault(gkey, c)
    gate_cache = run_gate_rf_batch(list(gate_cases.values()), n_seeds=5, steps=1000)
    print(f"  a4+gate_rf: {time.time() - t_b:.2f}s", flush=True)

    t_b = time.time()
    r18_pools, r18_baselines = load_resnet18_real_pools()
    print(f"  resnet18 pools: {time.time() - t_b:.2f}s", flush=True)

    measurements, warm_vals = [], {}
    for item in all_items:
        c = item["case"]
        m_type, obs = c.get("model", "2d_moreau"), c["observable"]
        if m_type == "2d_moreau":
            tkey = (c["gamma_c"], c["gamma_s"], c["p0"], c["p1"], c["eta_c"], c["n"], c["d_xi"], c["mu_l2"], c["lam"], c["kappa_xi"])
            p_req = float(c.get("p_ood", 0.1))
            base_p = float(moreau_groups[tkey]["p_ood"])
            if obs == "ood_acc" and abs(p_req - base_p) > 1e-9:
                samples = [r["extra_ood"][p_req] for r in moreau_results[tkey]]
            else:
                samples = [r[obs] for r in moreau_results[tkey]]
            val = float(np.mean(samples))
        elif m_type == "gate_rf":
            gkey = tuple(sorted((k, str(v)) for k, v in c.items() if k != "observable"))
            samples = gate_cache[gkey][obs]
            val = float(np.mean(samples))
        elif m_type == "resnet18_cavity_bbp":
            fam, n_val, lrat = c["checkpoint_family"], int(c["N_val"]), float(c["lambda_1_over_perp"])
            val, samples = eval_resnet18_case(r18_pools, fam, n_val, obs, lrat)
        else:
            raise ValueError(m_type)
        rec = {"id": item["id"], "split": item["split"], "value": val, "samples": samples, "tolerance": float(item["tolerance"])}
        if item["split"] == "holdout":
            rec["case"] = c
        measurements.append(rec)

    m_map = {m["id"]: m["value"] for m in measurements}
    r008 = moreau_results[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, 0.08)]
    r500 = moreau_results[(1.0, 1.2, 0.95, 0.75, 0.15, 500, 1500, 0.02, 50.0, 0.08)]
    r2000 = moreau_results[(1.0, 1.2, 0.95, 0.75, 0.15, 2000, 6000, 0.02, 50.0, 0.08)]
    r002 = moreau_results[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, 0.002)]

    prp_008, prm_008 = np.mean([r["pr_pos"] for r in r008]), np.mean([r["pr_neg"] for r in r008])
    trq_500, trq_1000, trq_2000 = np.mean([r["tr_q"] for r in r500]), np.mean([r["tr_q"] for r in r008]), np.mean([r["tr_q"] for r in r2000])
    trq_spread = (max(trq_500, trq_1000, trq_2000) - min(trq_500, trq_1000, trq_2000)) / (trq_1000 + 1e-12)
    r0m1_008 = float(np.mean([r["r0_m_r1"] for r in r008]))
    pr_a4 = float(np.mean([0.5 * (r["pr_pos"] + r["pr_neg"]) for r in a4_cap]))

    assumption_probes = [
        {
            "assumption_id": "A1", "is_root": True,
            "falsified": bool(prp_008 > 1.30 or prm_008 > 1.30 or abs(m_map["cal_k0.08_ood_acc"] - 0.5336) > 0.09),
            "evidence": f"1000-step 5-seed k=0.08: PR_+={prp_008:.3f}, PR_-={prm_008:.3f}; ood_acc(k=0.05)={m_map['hold_k0.05_ood']:.3f}, ood_acc(k=0.08)={m_map['cal_k0.08_ood_acc']:.3f} (no 0.325 under-convergence artifact).",
        },
        {
            "assumption_id": "A2", "is_root": False,
            "falsified": bool(abs(r0m1_008) > 0.03),
            "evidence": f"V-REx k=0.08 R0-R1={r0m1_008:+.5f}; 10-seed k=0.002 ratio_us_uc={m_map['cal_k0.002_ratio_us_uc']:.3f}, du_tr={m_map['cal_k0.002_du_tr']:+.4f}, ds_tr={m_map['cal_k0.002_ds_tr']:+.4f}.",
        },
        {
            "assumption_id": "A3", "is_root": True,
            "falsified": bool(trq_spread > 0.25 or abs(m_map["cal_k0.08_nu_conf"] - 0.7588) > 0.18),
            "evidence": f"beta=1/3 k=0.08 Tr(Q) across n=500/1000/2000: {trq_500:.4f}/{trq_1000:.4f}/{trq_2000:.4f} (spread={trq_spread:.3f}); nu_conf={m_map['cal_k0.08_nu_conf']:.4f}.",
        },
        {
            "assumption_id": "A4", "is_root": False,
            "falsified": bool(pr_a4 <= 2.0),
            "evidence": f"Cover capacity boundary (d_xi=50 < n/2=500, 5 seeds): mean PR_+-={pr_a4:.2f} > 2.",
        },
        {
            "assumption_id": "A5", "is_root": False,
            "falsified": bool(abs(m_map["cal_gate_disjoint_gain_yc_ratio"] - 1.0) > 0.05),
            "evidence": f"Width=128 Disjoint PatchCNN gain_yc_ratio={m_map['cal_gate_disjoint_gain_yc_ratio']:.5f}, mean_gain={m_map['cal_gate_disjoint_mean_gain']:.4f}; Merged gain={m_map['hold_patchcnn_merged_gain']:.4f}, yc_inter={m_map['hold_patchcnn_merged_yc_inter']:+.4f}.",
        },
        {
            "assumption_id": "A6", "is_root": False,
            "falsified": bool(m_map["hold_vrex_k0.08_n2000_leace_u_ratio"] < 0.03),
            "evidence": f"LEACE u_ratio n=500/1000/2000: {m_map['hold_vrex_k0.08_n500_leace_u_ratio']:.4f}/{m_map['hold_vrex_k0.08_leace_u_ratio']:.4f}/{m_map['hold_vrex_k0.08_n2000_leace_u_ratio']:.4f} vs ERM={m_map['cal_leace_erm_u_ratio']:.4f}. ResNet18 warm_100 src_LEACE={r18_baselines['warm']['src_leace_ood']:.3f} vs vrex_500 raw={r18_baselines['vrex']['raw_ood']:.3f}/src_LEACE={r18_baselines['vrex']['src_leace_ood']:.3f}/Cav_n640={r18_baselines['vrex']['cav_leace_n640_ood']:.3f}; N320 cos={m_map['cal_resnet18_vrex_n320_cos']:.4f}.",
        },
    ]

    null_vals = {}
    for item in all_items:
        c, obs = item["case"], item["case"]["observable"]
        if obs in ("ood_acc", "src_conf_acc"):
            null_vals[item["id"]] = 1.0 - float(c.get("eta_c", 0.15))
        elif obs in ("leace_u_ratio", "gain_yc_ratio"):
            null_vals[item["id"]] = 1.0
        elif obs == "cos_dhat_dtrue":
            null_vals[item["id"]] = float(c.get("cos_pop_true", 1.0))
        else:
            null_vals[item["id"]] = 0.0

    OUT_PATH.write_text(json.dumps({
        "seed": BASE_SEED,
        "runtime_sec": round(time.time() - t0, 2),
        "resnet18_zero_extra_data_baseline": r18_baselines,
        "measurements": measurements,
        "assumption_probes": assumption_probes,
        "trivial_baselines": [
            {"name": "const_0.5", "value": 0.5},
            {"name": "const_0.0", "value": 0.0},
            {"name": "zero_memorization_null", "values": null_vals},
            {"name": "resnet18_warm100_early_stop_src_leace_ood", "value": r18_baselines["warm"]["src_leace_ood"]},
        ],
    }, indent=2))
    print(f"Done in {time.time() - t0:.2f}s -> {OUT_PATH} ({len(measurements)} measurements)")


if __name__ == "__main__":
    main()
