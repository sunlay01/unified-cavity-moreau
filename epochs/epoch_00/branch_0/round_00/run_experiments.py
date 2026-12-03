"""Blind short-experiment & confound probe suite (seed=0) for 2D Moreau, Patch-CNN, and ResNet-18."""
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
BASE_SEED = 0

ARCHIVE = Path("/Users/sunlay/Documents/Codex/2026-11-12/new-chat-4/work/birm_cifarmnist_seed21")
CF_THREE = Path("/Users/sunlay/Documents/Codex/2026-11-12/new-chat-4/work/cifarmnist_binary_three_seeds")
RAWDIR = Path("/Users/sunlay/Desktop/lora_birm/cifar/birm_official/data_dir/cifar_mnist")
LEACE_DIR = Path("/Users/sunlay/Documents/Codex/2026-11-07/https-github-com-sunlay01-ood-dynamics/work/audit_repo/experiments/class_conditional_leace_20261130/algorithms")


def _pr(w_sub: torch.Tensor) -> torch.Tensor:
    g = torch.bmm(w_sub.transpose(1, 2), w_sub)
    tr = g.diagonal(dim1=1, dim2=2).sum(1)
    return (tr * tr) / (g.square().sum(dim=(1, 2)) + 1e-12)


def _gen_tr(configs_seeds, n: int, d_xi: int):
    b_tot, d_in = len(configs_seeds), 2 + d_xi
    x_tr = torch.empty((b_tot, n, d_in), dtype=torch.float32, device=DEV)
    y_tr = torch.empty((b_tot, n), dtype=torch.float32, device=DEV)
    yc_tr = torch.empty((b_tot, n), dtype=torch.float32, device=DEV)
    s_tr = torch.empty((b_tot, n), dtype=torch.float32, device=DEV)
    e_tr = torch.empty((b_tot, n), dtype=torch.long, device=DEV)
    sigs = []
    for idx, (cfg, sd) in enumerate(configs_seeds):
        gen = torch.Generator(device="cpu").manual_seed(sd)
        gc, gs = float(cfg["gamma_c"]), float(cfg["gamma_s"])
        p0, p1, eta_c = float(cfg["p0"]), float(cfg["p1"]), float(cfg["eta_c"])
        sig = math.sqrt(float(cfg["kappa_xi"]) * n)
        sigs.append(sig)
        xi_std = sig / math.sqrt(d_xi) if d_xi > 0 else 0.0
        ev_tr = torch.cat([torch.zeros(n // 2, dtype=torch.long), torch.ones(n - n // 2, dtype=torch.long)])
        e_tr[idx] = ev_tr.to(DEV)
        p_vec = torch.where(ev_tr == 0, p0, p1)
        y = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)
        s = torch.where(torch.rand(n, generator=gen) < p_vec, y, -y)
        yc = torch.where(torch.rand(n, generator=gen) < eta_c, -y, y)
        x_tr[idx, :, 0] = (gc * yc).to(DEV)
        x_tr[idx, :, 1] = (gs * s).to(DEV)
        if sig > 0.0 and d_xi > 0:
            x_tr[idx, :, 2:] = torch.randn((n, d_xi), generator=gen, dtype=torch.float32).to(DEV) * xi_std
        elif d_xi > 0:
            x_tr[idx, :, 2:] = 0.0
        y_tr[idx], yc_tr[idx], s_tr[idx] = y.to(DEV), yc.to(DEV), s.to(DEV)
    return x_tr, y_tr, yc_tr, s_tr, e_tr, sigs


def _eval_split(w_i, v_i, cfg, sd, m_cnt, d_xi, p_a, p_b=None):
    gen = torch.Generator(device="cpu").manual_seed(sd + (500 if p_b is None else 700))
    gc, gs, eta_c = float(cfg["gamma_c"]), float(cfg["gamma_s"]), float(cfg["eta_c"])
    sig = math.sqrt(float(cfg["kappa_xi"]) * float(cfg["n"]))
    xi_std = sig / math.sqrt(d_xi) if d_xi > 0 else 0.0
    ev = torch.cat([torch.zeros(m_cnt // 2, dtype=torch.long), torch.ones(m_cnt - m_cnt // 2, dtype=torch.long)]) if p_b is not None else None
    p_vec = torch.where(ev == 0, p_a, p_b) if p_b is not None else torch.full((m_cnt,), p_a)
    y = torch.where(torch.rand(m_cnt, generator=gen) < 0.5, -1.0, 1.0)
    s = torch.where(torch.rand(m_cnt, generator=gen) < p_vec, y, -y)
    yc = torch.where(torch.rand(m_cnt, generator=gen) < eta_c, -y, y)
    x = torch.empty((m_cnt, 2 + d_xi), dtype=torch.float32, device=DEV)
    x[:, 0] = (gc * yc).to(DEV)
    x[:, 1] = (gs * s).to(DEV)
    if sig > 0.0 and d_xi > 0:
        x[:, 2:] = torch.randn((m_cnt, d_xi), generator=gen, dtype=torch.float32).to(DEV) * xi_std
    elif d_xi > 0:
        x[:, 2:] = 0.0
    h = F.relu(x @ w_i)
    z = (h @ v_i).squeeze(-1)
    x_sw = x.clone(); x_sw[:, 1] = -x_sw[:, 1]
    z_sw = (F.relu(x_sw @ w_i) @ v_i).squeeze(-1)
    return h, z, z_sw, y.to(DEV), s.to(DEV), (ev.to(DEV) if ev is not None else None)


def run_2d_moreau_batch(configs_seeds, width: int = 24, steps: int = 1000, use_fp16: bool = True):
    """Train converged (>=1000 steps, lr ~ 1/sqrt(d_in)) 2-layer ReLU MLPs in batch."""
    n = int(configs_seeds[0][0]["n"])
    eff_dxi = 0 if all(float(c["kappa_xi"]) == 0.0 for c, _ in configs_seeds) else int(configs_seeds[0][0]["d_xi"])
    orig_dxi = int(configs_seeds[0][0]["d_xi"])
    d_in, b_tot = 2 + eff_dxi, len(configs_seeds)
    x_tr, y_tr, yc_tr, s_tr, e_tr, sigs = _gen_tr(configs_seeds, n, eff_dxi)
    lams = torch.tensor([float(c["lam"]) for c, _ in configs_seeds], dtype=torch.float32, device=DEV)
    mus = torch.tensor([float(c["mu_l2"]) for c, _ in configs_seeds], dtype=torch.float32, device=DEV)
    y01 = (y_tr > 0).float()
    m0, m1 = (e_tr == 0).float(), (e_tr == 1).float()
    n0, n1 = m0.sum(1).clamp_min(1.0), m1.sum(1).clamp_min(1.0)

    torch.manual_seed(BASE_SEED)
    w = nn.Parameter(torch.randn(b_tot, d_in, width, device=DEV) * (0.1 / math.sqrt(2 + orig_dxi)))
    signs = torch.ones(width, device=DEV)
    signs[width // 2:] = -1.0
    v_vec = signs / math.sqrt(width)
    v = v_vec.view(1, width, 1).expand(b_tot, width, 1)

    lr0 = 0.5 / math.sqrt(2 + orig_dxi)
    opt = torch.optim.Adam([w], lr=lr0)
    x_f = x_tr.half() if (use_fp16 and DEV.type == "mps") else x_tr
    v_f = v.half() if (use_fp16 and DEV.type == "mps") else v

    for st in range(steps):
        if st == 600:
            for pg in opt.param_groups:
                pg["lr"] = lr0 * 0.25
        elif st == 850:
            for pg in opt.param_groups:
                pg["lr"] = lr0 * 0.08
        opt.zero_grad(set_to_none=True)
        if use_fp16 and DEV.type == "mps":
            logits = torch.bmm(F.relu(torch.bmm(x_f, w.half())), v_f).squeeze(-1).float()
        else:
            logits = torch.bmm(F.relu(torch.bmm(x_f, w)), v_f).squeeze(-1)
        losses = F.binary_cross_entropy_with_logits(logits, y01, reduction="none")
        r0, r1 = (losses * m0).sum(1) / n0, (losses * m1).sum(1) / n1
        w_pen = torch.zeros_like(lams) if st < 80 else lams
        (0.5 * (r0 + r1) + w_pen * (r0 - r1).square() + 0.5 * mus * w.square().sum((1, 2))).sum().backward()
        opt.step()
    del x_f

    rows = []
    with torch.no_grad():
        h_tr = F.relu(torch.bmm(x_tr, w))
        z_tr = torch.bmm(h_tr, v).squeeze(-1)
        x_tr_sw = x_tr.clone(); x_tr_sw[:, :, 1] = -x_tr_sw[:, :, 1]
        z_tr_sw = torch.bmm(F.relu(torch.bmm(x_tr_sw, w)), v).squeeze(-1)
        del x_tr_sw

        conf_m = s_tr != y_tr
        src_conf_acc = (((z_tr > 0) == (y_tr > 0)).float() * conf_m).sum(1) / conf_m.sum(1).clamp_min(1.0)
        u_tr, s_tr_v = 0.5 * (z_tr + z_tr_sw), 0.5 * (z_tr - z_tr_sw)
        me0, me1 = ((y_tr == 1) & (e_tr == 0)).float(), ((y_tr == 1) & (e_tr == 1)).float()
        du_tr = (u_tr * me0).sum(1) / me0.sum(1) - (u_tr * me1).sum(1) / me1.sum(1)
        ds_tr = (s_tr_v * me0).sum(1) / me0.sum(1) - (s_tr_v * me1).sum(1) / me1.sum(1)
        if eff_dxi > 0:
            gates = (torch.bmm(x_tr, w) > 0).float()
            xi_proj = torch.bmm(x_tr[:, :, 2:], w[:, 2:, :])
            nu_logit = (gates * xi_proj * v_vec.view(1, 1, width)).sum(2) * y_tr
            m_cc = conf_m & (yc_tr == y_tr)
            nu_conf = (nu_logit * m_cc).sum(1) / m_cc.sum(1).clamp_min(1.0)
            w_pp = torch.bmm(w[:, 2:, :width // 2], v_vec[:width // 2].view(1, width // 2, 1).expand(b_tot, width // 2, 1)).squeeze(-1)
            w_mp = torch.bmm(w[:, 2:, width // 2:], (-v_vec[width // 2:]).view(1, width // 2, 1).expand(b_tot, width // 2, 1)).squeeze(-1)
            tr_q = (torch.tensor(sigs, dtype=torch.float32, device=DEV) ** 2 / eff_dxi) * (w_pp.square().sum(1) + w_mp.square().sum(1))
        else:
            nu_conf = torch.zeros(b_tot, device=DEV)
            tr_q = torch.zeros(b_tot, device=DEV)
        pr_p, pr_m = _pr(w[:, :, :width // 2]), _pr(w[:, :, width // 2:])
        del x_tr

        n_te = 3000
        ood_acc = torch.empty(b_tot, device=DEV)
        ratio_us_uc = torch.empty(b_tot, device=DEV)
        for c0 in range(0, b_tot, 16):
            c1 = min(b_tot, c0 + 16)
            bc = c1 - c0
            x_te = torch.empty((bc, n_te, d_in), dtype=torch.float32, device=DEV)
            y_te = torch.empty((bc, n_te), dtype=torch.float32, device=DEV)
            s_te = torch.empty((bc, n_te), dtype=torch.float32, device=DEV)
            for j, (cfg, sd) in enumerate(configs_seeds[c0:c1]):
                gen = torch.Generator(device="cpu").manual_seed(sd + 500)
                sig = sigs[c0 + j]
                p_te = float(cfg.get("p_ood", 0.10))
                yb = torch.where(torch.rand(n_te, generator=gen) < 0.5, -1.0, 1.0)
                sb = torch.where(torch.rand(n_te, generator=gen) < p_te, yb, -yb)
                ycb = torch.where(torch.rand(n_te, generator=gen) < float(cfg["eta_c"]), -yb, yb)
                x_te[j, :, 0] = (float(cfg["gamma_c"]) * ycb).to(DEV)
                x_te[j, :, 1] = (float(cfg["gamma_s"]) * sb).to(DEV)
                if sig > 0.0 and eff_dxi > 0:
                    x_te[j, :, 2:] = torch.randn((n_te, eff_dxi), generator=gen, dtype=torch.float32).to(DEV) * (sig / math.sqrt(eff_dxi))
                elif eff_dxi > 0:
                    x_te[j, :, 2:] = 0.0
                y_te[j], s_te[j] = yb.to(DEV), sb.to(DEV)
            vc = v[c0:c1]
            z_te = torch.bmm(F.relu(torch.bmm(x_te, w[c0:c1])), vc).squeeze(-1)
            x_te[:, :, 1] = -x_te[:, :, 1]
            z_te_sw = torch.bmm(F.relu(torch.bmm(x_te, w[c0:c1])), vc).squeeze(-1)
            ood_acc[c0:c1] = ((z_te > 0) == (y_te > 0)).float().mean(1)
            u_te = 0.5 * (z_te + z_te_sw) * y_te
            s_te_eff = 0.5 * (z_te - z_te_sw) * s_te
            ratio_us_uc[c0:c1] = s_te_eff.mean(1).abs() / (u_te.mean(1).abs() + 1e-12)
            del x_te

        def _un_single(ha, ya, ea):
            c0 = ha[(ya == 1) & (ea == 0)].mean(0) - ha[(ya == 1) & (ea == 1)].mean(0)
            c1 = ha[(ya == -1) & (ea == 0)].mean(0) - ha[(ya == -1) & (ea == 1)].mean(0)
            return float(torch.sqrt(c0.square().sum() + c1.square().sum()).item())

        rows = []
        for bi, (cfg, sd) in enumerate(configs_seeds):
            ood_p25 = 0.0
            if abs(float(cfg.get("p_ood", 0.1)) - 0.25) < 1e-6:
                _, z25, _, y25, _, _ = _eval_split(w[bi], v_vec, cfg, sd + 111, 3000, eff_dxi, 0.25)
                ood_p25 = float(((z25 > 0) == (y25 > 0)).float().mean().item())
            lr_val = 0.0
            if cfg.get("_need_cav", False):
                h_cav, _, _, y_cav, _, e_cav = _eval_split(w[bi], v_vec, cfg, sd, 5000, eff_dxi, float(cfg["p0"]), float(cfg["p1"]))
                lr_val = _un_single(h_tr[bi], y_tr[bi], e_tr[bi]) / (_un_single(h_cav, y_cav, e_cav) + 1e-12)
            rows.append({
                "ood_acc": float(ood_acc[bi].item()), "ood_p25": ood_p25, "src_conf_acc": float(src_conf_acc[bi].item()),
                "ratio_us_uc": float(ratio_us_uc[bi].item()), "du_tr": float(du_tr[bi].item()), "ds_tr": float(ds_tr[bi].item()),
                "nu_conf": float(nu_conf[bi].item()), "leace_u_ratio": lr_val,
                "pr_p": float(pr_p[bi].item()), "pr_m": float(pr_m[bi].item()), "tr_q": float(tr_q[bi].item()),
            })
    if DEV.type == "mps":
        torch.mps.empty_cache()
    return rows


def eval_gate_rf_nn(case: dict, seeds=(0, 1, 2, 3, 4)):
    rf_type = case.get("rf_type", "merged")
    d_p, n_tr, n_te, b_s = int(case.get("d_p", 64)), int(case.get("n", 2000)), 4000, len(seeds)
    gc, gs, sig = float(case["gamma_c"]), float(case["gamma_s"]), float(case["sigma_xi"])
    eta_c, p_al, mu_l2 = float(case["eta_c"]), float(case["p_align"]), float(case["mu_l2"])
    mu_s, mu_c = np.zeros(d_p, dtype=np.float32), np.zeros(d_p, dtype=np.float32)
    mu_s[0], mu_c[0] = gs, gc
    width, in_dim = 128, (d_p if rf_type == "disjoint" else 2 * d_p)

    xt_l, xb_l, y_l = [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        y = rng.choice([-1.0, 1.0], size=n_tr)
        s = np.where(rng.random(n_tr) < p_al, y, -y)
        yc = np.where(rng.random(n_tr) < eta_c, -y, y)
        xt_l.append((s[:, None] * mu_s + rng.normal(0.0, sig / math.sqrt(d_p), (n_tr, d_p))).astype(np.float32))
        xb_l.append((yc[:, None] * mu_c + rng.normal(0.0, sig / math.sqrt(d_p), (n_tr, d_p))).astype(np.float32))
        y_l.append((y > 0).astype(np.float32))
    xt_t = torch.from_numpy(np.stack(xt_l)).to(DEV)
    xb_t = torch.from_numpy(np.stack(xb_l)).to(DEV)
    yt = torch.from_numpy(np.stack(y_l)).to(DEV)
    cat_tr = torch.cat([xb_t, xt_t], dim=-1) if rf_type != "disjoint" else None

    torch.manual_seed(BASE_SEED)
    w = nn.Parameter(torch.randn(b_s, in_dim, width, device=DEV) * (0.1 / math.sqrt(in_dim)))
    signs = torch.ones(width, device=DEV); signs[width // 2:] = -1.0
    v = (signs / math.sqrt(width)).view(1, width, 1).expand(b_s, width, 1)
    opt = torch.optim.Adam([w], lr=0.05 / math.sqrt(in_dim))
    for st in range(700):
        if st == 450:
            opt.param_groups[0]["lr"] *= 0.25
        opt.zero_grad()
        logits = (0.5 * torch.bmm(F.relu(torch.bmm(xt_t, w)) + F.relu(torch.bmm(xb_t, w)), v) if rf_type == "disjoint"
                  else torch.bmm(F.relu(torch.bmm(cat_tr, w)), v)).squeeze(-1)
        (F.binary_cross_entropy_with_logits(logits, yt, reduction="none").mean(1) + 0.5 * mu_l2 * w.square().sum((1, 2))).sum().backward()
        opt.step()

    gains, inters = [], []
    with torch.no_grad():
        for bi, sd in enumerate(seeds):
            rng = np.random.default_rng(sd + 300)
            yc_te = rng.choice([-1.0, 1.0], size=n_te).astype(np.float32)
            xi_t = rng.normal(0.0, sig / math.sqrt(d_p), (n_te, d_p)).astype(np.float32)
            xi_b = rng.normal(0.0, sig / math.sqrt(d_p), (n_te, d_p)).astype(np.float32)
            xp = torch.from_numpy((mu_s[None, :] + xi_t).astype(np.float32)).to(DEV)
            xm = torch.from_numpy((-mu_s[None, :] + xi_t).astype(np.float32)).to(DEV)
            xbe = torch.from_numpy((yc_te[:, None] * mu_c + xi_b).astype(np.float32)).to(DEV)
            v_1 = v[0, :, 0]
            if rf_type == "disjoint":
                zp, zm = 0.5 * ((F.relu(xp @ w[bi]) + F.relu(xbe @ w[bi])) @ v_1), 0.5 * ((F.relu(xm @ w[bi]) + F.relu(xbe @ w[bi])) @ v_1)
            else:
                zp, zm = F.relu(torch.cat([xbe, xp], dim=-1) @ w[bi]) @ v_1, F.relu(torch.cat([xbe, xm], dim=-1) @ w[bi]) @ v_1
            dz = 0.5 * (zp - zm).cpu().numpy()
            gains.append(float(dz.mean()))
            inters.append(float(0.5 * (dz[yc_te == 1].mean() - dz[yc_te == -1].mean())))
    return {"mean_gain": gains, "yc_interaction": inters}


def _digest(arr):
    return hashlib.blake2b(arr.tobytes(), digest_size=16).digest()


def _fast_within_y_leace(H: np.ndarray, y: np.ndarray, env: np.ndarray, reg: float, top_k: int | None = None):
    """Exact within-y LEACE+keep projector without redundant canonicalization lexsort overhead."""
    nv, d = H.shape
    mu_H = H.mean(axis=0)
    Hw = np.empty_like(H, dtype=np.float64)
    for yv in (0, 1):
        m = y == yv
        Hw[m] = H[m] - H[m].mean(axis=0)
    Sw = (Hw.T @ Hw) / nv + reg * np.eye(d)
    vals, vecs = np.linalg.eigh(Sw)
    vals = np.maximum(vals, reg)
    S_half = (vecs * np.sqrt(vals)) @ vecs.T
    S_inv_half = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    cols = [np.sqrt(np.sum((y == yv) & (env == ev)) / float(nv)) * Hw[(y == yv) & (env == ev)].mean(axis=0)
            for yv in (0, 1) for ev in (0, 1) if np.any((y == yv) & (env == ev))]
    M_env = np.column_stack(cols)
    U_w, s_w, _ = np.linalg.svd(S_inv_half @ M_env, full_matrices=False)
    s0 = float(s_w[0]) if len(s_w) else 0.0
    U_r = U_w[:, s_w > max(1e-8, 1e-6 * s0)]
    if top_k is not None:
        U_r = U_r[:, :top_k]
    P = np.eye(d) - S_half @ (U_r @ U_r.T) @ S_inv_half
    return P, mu_H


def eval_resnet18_real(cases):
    sys.path.insert(0, str(ARCHIVE))
    import run as ref
    from audit_uniform_saturation import paired_view

    px_src, y_src_t, e_src_t, _ = ref.load_split("source")
    px_te, y_te_t, _, ag_te_t = ref.load_split("test")
    used_cars = {_digest(px_src[i, :, 32:].numpy()) for i in range(len(px_src))} | {_digest(px_te[i, :, 32:].numpy()) for i in range(len(px_te))}
    used_digits = {_digest(px_src[i, 0, 2:30, 2:30].numpy()) for i in range(len(px_src))} | {_digest(px_te[i, 0, 2:30, 2:30].numpy()) for i in range(len(px_te))}
    unused_cars = []
    for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
        with (RAWDIR / "cifar-10-batches-py" / name).open("rb") as f:
            data = pickle.load(f, encoding="bytes")
        for row, label in zip(data[b"data"], data[b"labels"]):
            if label in (1, 9):
                img = row.reshape(3, 32, 32).astype(np.uint8)
                if _digest(img) not in used_cars:
                    unused_cars.append((img, int(label == 9)))
    unused_digits = {0: [], 1: []}
    for part in ("train", "t10k"):
        x = np.fromfile(RAWDIR / "MNIST/raw" / f"{part}-images-idx3-ubyte", dtype=np.uint8, offset=16).reshape(-1, 28, 28)
        y = np.fromfile(RAWDIR / "MNIST/raw" / f"{part}-labels-idx1-ubyte", dtype=np.uint8, offset=8)
        for row, label in zip(x, y):
            if label in (0, 1) and _digest(row) not in used_digits:
                unused_digits[int(label)].append(row)

    rng = np.random.default_rng(BASE_SEED)
    n_pool = 1600
    imgs = np.zeros((n_pool, 3, 64, 32), dtype=np.uint8)
    y_pool, e_pool = np.zeros(n_pool, dtype=int), np.zeros(n_pool, dtype=int)
    e_pool[n_pool // 2:] = 1
    for i, ci in enumerate(rng.choice(len(unused_cars), size=n_pool, replace=True)):
        car_img, clean_y = unused_cars[ci]
        y = clean_y if rng.random() >= 0.10 else (1 - clean_y)
        d_lbl = y if rng.random() < (0.999 if e_pool[i] == 0 else 0.70) else (1 - y)
        d_img = unused_digits[d_lbl][rng.integers(len(unused_digits[d_lbl]))]
        imgs[i, :, 2:30, 2:30] = d_img[None, :, :]; imgs[i, :, 32:, :] = car_img; y_pool[i] = y

    x_pool = ref.normalized(torch.from_numpy(imgs))
    x_src = ref.normalized(px_src); y_src = y_src_t.numpy().astype(int).reshape(-1); e_src = e_src_t.numpy().astype(int).reshape(-1)
    x_te = ref.normalized(px_te); sw_te = paired_view(x_te, y_te_t.bool(), ag_te_t.bool())
    y_te = y_te_t.numpy().astype(int).reshape(-1); ag_te = ag_te_t.bool().numpy().reshape(-1)
    digit_te = np.where(ag_te, y_te, 1 - y_te)
    net = ref.network()

    def _encode(data, fp16=False):
        with torch.inference_mode(), torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=(fp16 and DEV.type == "mps")):
            return np.concatenate([net.encoder(b_.to(DEV)).float().cpu().double().numpy() for b_ in data.split(1024)], 0)

    warm_oods = []
    for sd in (21, 22, 23):
        root = ARCHIVE if sd == 21 else CF_THREE / f"seed{sd}"
        cp = torch.load(root / "warm_100.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(cp["model"]); net.eval()
        w = net.class_classifier.weight.detach().cpu().double().numpy().reshape(-1)
        b = float(net.class_classifier.bias.detach().cpu().double().item())
        hs, ht = _encode(x_src, fp16=True), _encode(x_te, fp16=True)
        P_wy, mu_wy = _fast_within_y_leace(hs, y_src, e_src, reg=1e-2)
        wn = P_wy.T @ w
        bn = float(b + np.dot(w - wn, mu_wy))
        warm_oods.append(float(np.mean((ht @ wn + bn > 0) == (y_te == 1))))

    feats = {}
    for fam in ("vrex", "irmv1"):
        feats[fam] = []
        for sd in (21, 22, 23):
            root = ARCHIVE if sd == 21 else CF_THREE / f"seed{sd}"
            folder = (root if fam == "vrex" else root / "irmv1") if sd == 21 else root / fam
            cp = torch.load(folder / "native_500.pt", map_location="cpu", weights_only=True)
            net.load_state_dict(cp["model"]); net.eval()
            w = net.class_classifier.weight.detach().cpu().double().numpy().reshape(-1)
            b = float(net.class_classifier.bias.detach().cpu().double().item())
            hp, ht, hts = _encode(x_pool), _encode(x_te), _encode(sw_te)
            d_true = 0.5 * ((ht - hts)[digit_te == 1].mean(0) - (ht - hts)[digit_te == 0].mean(0))
            s_base = float(np.mean(np.abs(0.5 * ((ht - hts) @ w))))
            feats[fam].append((w, b, hp, ht, hts, d_true, s_base))

    out, ood_n640 = {}, {}
    req_pairs = sorted({(c["fam"], int(c["N_val"])) for c in cases} | {("vrex", 640)})
    for fam, n_val in req_pairs:
        cos_seeds, ret_seeds, ood_seeds = [], [], []
        gamma = 0.25 * math.sqrt(512.0 / n_val)
        for w, b, hp, ht, hts, d_true, s_base in feats[fam]:
            c_draws, r_draws, o_draws = [], [], []
            for _ in range(3):
                idx0 = rng.choice(np.where(e_pool == 0)[0], n_val // 2, replace=False)
                idx1 = rng.choice(np.where(e_pool == 1)[0], n_val // 2, replace=False)
                idx = np.concatenate([idx0, idx1])
                hv, yv, ev = hp[idx], y_pool[idx], e_pool[idx]
                d_hat = 0.5 * ((hv[(yv == 1) & (ev == 0)].mean(0) - hv[(yv == 1) & (ev == 1)].mean(0))
                               - (hv[(yv == 0) & (ev == 0)].mean(0) - hv[(yv == 0) & (ev == 1)].mean(0)))
                c_draws.append(float(abs(d_hat @ d_true) / (np.linalg.norm(d_hat) * np.linalg.norm(d_true) + 1e-12)))
                P_wy, mu_wy = _fast_within_y_leace(hv, yv, ev, reg=gamma, top_k=1)
                wn = P_wy.T @ w
                bn = float(b + np.dot(w - wn, mu_wy))
                s_after = float(np.mean(np.abs(0.5 * ((ht - hts) @ wn))))
                r_draws.append(s_after / (s_base + 1e-12))
                o_draws.append(float(np.mean((ht @ wn + bn > 0) == (y_te == 1))))
            cos_seeds.append(float(np.mean(c_draws)))
            ret_seeds.append(float(np.mean(r_draws)))
            ood_seeds.append(float(np.mean(o_draws)))
        out[(fam, n_val)] = {"cos_dhat_dtrue": cos_seeds, "shortcut_retention_ratio": ret_seeds, "ood": ood_seeds}
        if n_val == 640:
            ood_n640[fam] = float(np.mean(ood_seeds))
    return out, warm_oods, ood_n640


def main():
    t0 = time.time()
    locked = json.loads(LOCKED_PATH.read_text())
    preds = locked["predictions"]

    fresh_holdouts = [
        {"id": "fresh_hold_lam20_k0.06_ood", "split": "holdout", "tolerance": 0.07,
         "case": {"model": "2d_moreau", "gamma_c": 1.1, "gamma_s": 1.35, "p0": 0.92, "p1": 0.70, "eta_c": 0.12, "p_ood": 0.15, "n": 1000, "d_xi": 3000, "mu_l2": 0.02, "lam": 20.0, "kappa_xi": 0.06, "n_cav": 5000, "observable": "ood_acc"}},
        {"id": "fresh_hold_gate_merged_yc_inter", "split": "holdout", "tolerance": 0.08,
         "case": {"model": "gate_rf", "rf_type": "merged", "gamma_c": 1.0, "gamma_s": 1.4, "sigma_xi": 1.2, "eta_c": 0.15, "p_align": 0.90, "n": 2000, "d_p": 64, "mu_l2": 0.02, "observable": "yc_interaction"}},
        {"id": "fresh_hold_resnet18_irmv1_n640_cos", "split": "holdout", "tolerance": 0.02,
         "case": {"model": "resnet18_cavity", "dataset": "cifarmnist_resnet18", "fam": "irmv1", "arm": "native", "step": 500, "seeds": [21, 22, 23], "d_feat": 512, "norm_dpop2": 22.755448, "sigma_par2": 82.4592, "tr_noise_perp": 17.8858, "cos_pop_true": 0.999623, "lam1_wy": 88.2208, "pr_perp": 4.6273, "N_val": 640, "observable": "cos_dhat_dtrue"}},
        {"id": "fresh_hold_resnet18_irmv1_n1000_retention", "split": "holdout", "tolerance": 0.06,
         "case": {"model": "resnet18_cavity", "dataset": "cifarmnist_resnet18", "fam": "irmv1", "arm": "native", "step": 500, "seeds": [21, 22, 23], "d_feat": 512, "norm_dpop2": 22.755448, "sigma_par2": 82.4592, "tr_noise_perp": 17.8858, "cos_pop_true": 0.999623, "lam1_wy": 88.2208, "pr_perp": 4.6273, "N_val": 1000, "observable": "shortcut_retention_ratio"}},
    ]

    all_items = preds + fresh_holdouts
    moreau_groups, res_cases, gate_cases = {}, [], []
    for item in all_items:
        c = item["case"]
        m_type = c.get("model", "2d_moreau")
        if m_type == "2d_moreau":
            key = (c["gamma_c"], c["gamma_s"], c["p0"], c["p1"], c["eta_c"], c["n"], c["d_xi"], c["mu_l2"], c["lam"], c["kappa_xi"])
            ent = moreau_groups.setdefault(key, dict(c))
            if c["observable"] == "leace_u_ratio":
                ent["_need_cav"] = True
            if abs(float(c.get("p_ood", 0.1)) - 0.25) < 1e-6:
                ent["p_ood"] = 0.25
        elif m_type == "gate_rf":
            gate_cases.append(c)
        elif m_type in ("resnet18_cavity", "cavity_bbp"):
            res_cases.append(c)

    by_shape = {}
    for key, c in moreau_groups.items():
        shape_key = (int(c["n"]), int(c["d_xi"]), float(c["kappa_xi"]) == 0.0)
        by_shape.setdefault(shape_key, []).append((key, c, [BASE_SEED + i for i in range(5)]))

    moreau_samples = {}
    for sk, items in by_shape.items():
        ts = time.time()
        flat = [(c, sd, key) for key, c, sds in items for sd in sds]
        res_list = run_2d_moreau_batch([(c, sd) for c, sd, _ in flat])
        for (_, _, key), r in zip(flat, res_list):
            moreau_samples.setdefault(key, []).append(r)
        print(f"shape {sk} b={len(flat)}: {time.time()-ts:.2f}s", flush=True)

    ts = time.time()
    a4_cap = run_2d_moreau_batch([({"gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75, "eta_c": 0.15, "p_ood": 0.1, "n": 1000, "d_xi": 50, "mu_l2": 1e-4, "lam": 50.0, "kappa_xi": 0.5}, BASE_SEED + i) for i in range(5)], width=64, steps=1000, use_fp16=False)
    print(f"a4: {time.time()-ts:.2f}s", flush=True)

    ts = time.time()
    gate_cache = {}
    for c in gate_cases:
        gkey = tuple(sorted((k, str(v)) for k, v in c.items() if k != "observable"))
        if gkey not in gate_cache:
            gate_cache[gkey] = eval_gate_rf_nn(c)
    print(f"gate: {time.time()-ts:.2f}s", flush=True)

    ts = time.time()
    res_out, warm_oods, ood_n640 = eval_resnet18_real(res_cases)
    print(f"resnet18: {time.time()-ts:.2f}s", flush=True)

    measurements = []
    for item in all_items:
        c = item["case"]
        m_type, obs = c.get("model", "2d_moreau"), c["observable"]
        if m_type == "2d_moreau":
            key = (c["gamma_c"], c["gamma_s"], c["p0"], c["p1"], c["eta_c"], c["n"], c["d_xi"], c["mu_l2"], c["lam"], c["kappa_xi"])
            ok = "ood_p25" if (obs == "ood_acc" and abs(float(c.get("p_ood", 0.1)) - 0.25) < 1e-6) else obs
            samps = [r[ok] for r in moreau_samples[key]]
        elif m_type == "gate_rf":
            gkey = tuple(sorted((k, str(v)) for k, v in c.items() if k != "observable"))
            samps = gate_cache[gkey][obs]
        else:
            samps = res_out[(c["fam"], int(c["N_val"]))][obs]
        rec = {"id": item["id"], "split": item["split"], "value": float(np.mean(samps)), "samples": [float(x) for x in samps], "tolerance": float(item["tolerance"])}
        if item["split"] == "holdout":
            rec["case"] = c
        measurements.append(rec)

    m_map = {m["id"]: m["value"] for m in measurements}
    r008 = moreau_samples[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, 0.08)]
    r000 = moreau_samples[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, 0.0)]
    r500 = moreau_samples[(1.0, 1.2, 0.95, 0.75, 0.15, 500, 1500, 0.02, 50.0, 0.08)]
    r2000 = moreau_samples[(1.0, 1.2, 0.95, 0.75, 0.15, 2000, 6000, 0.02, 50.0, 0.08)]

    max_pr = max(max(float(np.mean([r["pr_p"] for r in moreau_samples[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, kp)]])),
                     float(np.mean([r["pr_m"] for r in moreau_samples[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, kp)]])))
                 for kp in (0.0, 0.01, 0.08))
    trqs = [float(np.mean([r["tr_q"] for r in rs])) for rs in (r500, r008, r2000)]
    trq_spread = (max(trqs) - min(trqs)) / (trqs[1] + 1e-12)
    a3_ood_err = max(abs(m_map[it["id"]] - it["value"]) for it in preds if it["case"].get("observable") == "ood_acc" and 0.03 <= float(it["case"].get("kappa_xi", -1)) <= 0.12)
    du0 = float(np.mean([r["du_tr"] for r in r000]))
    a4_min_pr = min(float(np.mean([r["pr_p"] for r in a4_cap])), float(np.mean([r["pr_m"] for r in a4_cap])))
    disjoint_yc = float(np.mean(gate_cache[tuple(sorted((k, str(v)) for k, v in gate_cases[0].items() if k != "observable"))]["yc_interaction"]))

    assumption_probes = [
        {"assumption_id": "A1", "is_root": True, "falsified": bool(max_pr > 1.30),
         "evidence": f"5-seed >=1000-step MLP max(PR_+, PR_-)={max_pr:.3f} across kappa<=0.08 (threshold <=1.30)."},
        {"assumption_id": "A2", "is_root": False, "falsified": bool(abs(du0) > 0.05),
         "evidence": f"k=0 du_tr={du0:+.4f} (|du_tr|<=0.05); k=0.002 ratio={m_map['cal_k0.002_ratio_us_uc']:.3f}, ds_tr={m_map['cal_k0.002_ds_tr']:.3f}."},
        {"assumption_id": "A3", "is_root": True, "falsified": bool(trq_spread > 0.25 or a3_ood_err > 0.08),
         "evidence": f"Tr(Q) n=500/1000/2000={trqs[0]:.4f}/{trqs[1]:.4f}/{trqs[2]:.4f} (rel_spread={trq_spread:.3f}); max k in [0.03,0.12] OOD diff={a3_ood_err:.4f}."},
        {"assumption_id": "A4", "is_root": False, "falsified": bool(a4_min_pr <= 2.0),
         "evidence": f"Cover capacity d_xi=50, n=1000: min(PR_+, PR_-)={a4_min_pr:.2f} > 2.0."},
        {"assumption_id": "A5", "is_root": False, "falsified": bool(abs(disjoint_yc) >= 0.02),
         "evidence": f"5-seed Patch-CNN Disjoint yc_inter={disjoint_yc:+.5f}, mean_gain={m_map['cal_gate_disjoint_mean_gain']:.4f}; Merged yc_inter={m_map['fresh_hold_gate_merged_yc_inter']:.4f}."},
        {"assumption_id": "A6", "is_root": False,
         "falsified": bool(not (m_map["hold_vrex_k0.08_n500_leace_u_ratio"] > m_map["hold_vrex_k0.08_leace_u_ratio"] > m_map["hold_vrex_k0.08_n2000_leace_u_ratio"])),
         "evidence": f"LEACE n=500/1000/2000={m_map['hold_vrex_k0.08_n500_leace_u_ratio']:.4f}/{m_map['hold_vrex_k0.08_leace_u_ratio']:.4f}/{m_map['hold_vrex_k0.08_n2000_leace_u_ratio']:.4f}; warm_100+LEACE OOD={np.mean(warm_oods)*100:.2f}% vs N_val=640 V-REx={ood_n640.get('vrex',0)*100:.2f}%."},
    ]

    null_vals = {
        it["id"]: (1.0 - float(it["case"].get("eta_c", 0.15)) if it["case"]["observable"] in ("ood_acc", "src_conf_acc")
                   else (1.0 if it["case"]["observable"] == "leace_u_ratio"
                         else (float(it["case"].get("cos_pop_true", 1.0)) if it["case"]["observable"] == "cos_dhat_dtrue" else 0.0)))
        for it in all_items
    }
    OUT_PATH.write_text(json.dumps({
        "seed": BASE_SEED, "runtime_sec": round(time.time() - t0, 2),
        "warm_100_leace_ood_seeds": warm_oods,
        "measurements": measurements, "assumption_probes": assumption_probes,
        "trivial_baselines": [
            {"name": "const_0.5", "value": 0.5},
            {"name": "const_0.0", "value": 0.0},
            {"name": "zero_memorization_null", "values": null_vals},
        ],
    }, indent=2))
    print(f"Done in {time.time() - t0:.2f}s -> {OUT_PATH} ({len(measurements)} measurements)")


if __name__ == "__main__":
    main()
