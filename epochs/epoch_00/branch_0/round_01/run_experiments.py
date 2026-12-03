"""Blind short-experiment & confound probe suite (seed=1) for 2D Moreau, Patch-CNN, and ResNet-18."""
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
BASE_SEED = 1
SEED_BASE = 1000 * BASE_SEED

ARCHIVE = Path("/Users/sunlay/Documents/Codex/2026-11-12/new-chat-4/work/birm_cifarmnist_seed21")
CF_THREE = Path("/Users/sunlay/Documents/Codex/2026-11-12/new-chat-4/work/cifarmnist_binary_three_seeds")
RAWDIR = Path("/Users/sunlay/Desktop/lora_birm/cifar/birm_official/data_dir/cifar_mnist")


def _pr(w_sub: torch.Tensor) -> torch.Tensor:
    g = torch.bmm(w_sub.transpose(1, 2), w_sub)
    tr = g.diagonal(dim1=1, dim2=2).sum(1)
    return (tr * tr) / (g.square().sum(dim=(1, 2)) + 1e-12)


def _draw_2d(sd: int, m_cnt: int, d_xi: int, gc: float, gs: float, eta_c: float, sig: float, p_vec):
    gen = torch.Generator(device="cpu").manual_seed(sd)
    y_cpu = torch.where(torch.rand(m_cnt, generator=gen) < 0.5, -1.0, 1.0)
    s_cpu = torch.where(torch.rand(m_cnt, generator=gen) < p_vec, y_cpu, -y_cpu)
    yc_cpu = torch.where(torch.rand(m_cnt, generator=gen) < eta_c, -y_cpu, y_cpu)
    y, s, yc = y_cpu.to(DEV), s_cpu.to(DEV), yc_cpu.to(DEV)
    x = torch.empty((m_cnt, 2 + d_xi), dtype=torch.float32, device=DEV)
    x[:, 0] = gc * yc
    x[:, 1] = gs * s
    if d_xi > 0:
        if sig > 0.0:
            torch.manual_seed(sd)
            x[:, 2:] = torch.randn((m_cnt, d_xi), dtype=torch.float32, device=DEV) * (sig / math.sqrt(d_xi))
        else:
            x[:, 2:] = 0.0
    return x, y, yc, s


def run_2d_moreau_batch(configs_seeds, width: int = 16, steps: int = 1000, use_fp16: bool = True):
    """Train converged (>=1000 steps, lr ~ 1/sqrt(d_in)) 2-layer ReLU MLPs in batch."""
    n = int(configs_seeds[0][0]["n"])
    eff_dxi = 0 if all(float(c["kappa_xi"]) == 0.0 for c, _ in configs_seeds) else int(configs_seeds[0][0]["d_xi"])
    orig_dxi = int(configs_seeds[0][0]["d_xi"])
    d_in, b_tot = 2 + eff_dxi, len(configs_seeds)
    fp16 = use_fp16 and DEV.type == "mps"
    tr_dtype = torch.float16 if fp16 else torch.float32

    x_tr = torch.empty((b_tot, n, d_in), dtype=tr_dtype, device=DEV)
    y_tr = torch.empty((b_tot, n), dtype=torch.float32, device=DEV)
    yc_tr = torch.empty((b_tot, n), dtype=torch.float32, device=DEV)
    s_tr = torch.empty((b_tot, n), dtype=torch.float32, device=DEV)
    e_tr = torch.empty((b_tot, n), dtype=torch.long, device=DEV)
    sigs = []
    ev_tr = torch.cat([torch.zeros(n // 2, dtype=torch.long), torch.ones(n - n // 2, dtype=torch.long)])
    ev_dev = ev_tr.to(DEV)
    for idx, (cfg, sd) in enumerate(configs_seeds):
        sig = math.sqrt(float(cfg["kappa_xi"]) * n)
        sigs.append(sig)
        pv = torch.where(ev_tr == 0, float(cfg["p0"]), float(cfg["p1"]))
        xb, yb, ycb, sb = _draw_2d(sd, n, eff_dxi, float(cfg["gamma_c"]), float(cfg["gamma_s"]), float(cfg["eta_c"]), sig, pv)
        x_tr[idx], y_tr[idx], yc_tr[idx], s_tr[idx] = xb.to(tr_dtype), yb, ycb, sb
        e_tr[idx] = ev_dev

    lams = torch.tensor([float(c["lam"]) for c, _ in configs_seeds], dtype=torch.float32, device=DEV)
    mus = torch.tensor([float(c["mu_l2"]) for c, _ in configs_seeds], dtype=torch.float32, device=DEV)
    y01 = (y_tr > 0).float()
    m0, m1 = (e_tr == 0).float(), (e_tr == 1).float()
    n0, n1 = m0.sum(1).clamp_min(1.0), m1.sum(1).clamp_min(1.0)

    torch.manual_seed(SEED_BASE)
    w = nn.Parameter(torch.randn(b_tot, d_in, width, device=DEV) * (0.1 / math.sqrt(2 + orig_dxi)))
    signs = torch.ones(width, device=DEV)
    signs[width // 2:] = -1.0
    v_vec = signs / math.sqrt(width)
    v = v_vec.view(1, width, 1).expand(b_tot, width, 1)

    lr0 = 0.5 / math.sqrt(2 + orig_dxi)
    opt = torch.optim.Adam([w], lr=lr0)
    v_f = v.half() if fp16 else v

    for st in range(steps):
        if st == 600:
            for pg in opt.param_groups:
                pg["lr"] = lr0 * 0.25
        elif st == 850:
            for pg in opt.param_groups:
                pg["lr"] = lr0 * 0.08
        opt.zero_grad(set_to_none=True)
        logits = torch.bmm(F.relu(torch.bmm(x_tr, w.half() if fp16 else w)), v_f).squeeze(-1).float()
        losses = F.binary_cross_entropy_with_logits(logits, y01, reduction="none")
        r0, r1 = (losses * m0).sum(1) / n0, (losses * m1).sum(1) / n1
        w_pen = torch.zeros_like(lams) if st < 80 else lams
        (0.5 * (r0 + r1) + w_pen * (r0 - r1).square() + 0.5 * mus * w.square().sum((1, 2))).sum().backward()
        opt.step()

    with torch.no_grad():
        pre_tr = torch.bmm(x_tr, w.half() if fp16 else w).float()
        h_tr = F.relu(pre_tr)
        z_tr = torch.bmm(h_tr, v).squeeze(-1)
        x_sw = x_tr.clone(); x_sw[:, :, 1] = -x_sw[:, :, 1]
        z_sw = torch.bmm(F.relu(torch.bmm(x_sw, w.half() if fp16 else w)).float(), v).squeeze(-1)
        del x_sw

        conf_m = s_tr != y_tr
        src_conf_acc = (((z_tr > 0) == (y_tr > 0)).float() * conf_m).sum(1) / conf_m.sum(1).clamp_min(1.0)
        u_tr, s_tr_v = 0.5 * (z_tr + z_sw), 0.5 * (z_tr - z_sw)
        me0, me1 = ((y_tr == 1) & (e_tr == 0)).float(), ((y_tr == 1) & (e_tr == 1)).float()
        du_tr = (u_tr * me0).sum(1) / me0.sum(1) - (u_tr * me1).sum(1) / me1.sum(1)
        ds_tr = (s_tr_v * me0).sum(1) / me0.sum(1) - (s_tr_v * me1).sum(1) / me1.sum(1)
        if eff_dxi > 0:
            gates = (pre_tr > 0).float()
            xi_proj = torch.bmm(x_tr[:, :, 2:], w[:, 2:, :].half() if fp16 else w[:, 2:, :]).float()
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

        n_te = 2500
        ood_acc = torch.empty(b_tot, device=DEV)
        ratio_us_uc = torch.empty(b_tot, device=DEV)
        for c0 in range(0, b_tot, 16):
            c1 = min(b_tot, c0 + 16)
            bc = c1 - c0
            x_te = torch.empty((bc, n_te, d_in), dtype=torch.float32, device=DEV)
            y_te = torch.empty((bc, n_te), dtype=torch.float32, device=DEV)
            s_te = torch.empty((bc, n_te), dtype=torch.float32, device=DEV)
            for j, (cfg, sd) in enumerate(configs_seeds[c0:c1]):
                pv_te = torch.full((n_te,), float(cfg.get("p_ood", 0.10)))
                x_te[j], y_te[j], _, s_te[j] = _draw_2d(sd + 500, n_te, eff_dxi, float(cfg["gamma_c"]), float(cfg["gamma_s"]), float(cfg["eta_c"]), sigs[c0 + j], pv_te)
            vc = v[c0:c1]
            z_te = torch.bmm(F.relu(torch.bmm(x_te, w[c0:c1])), vc).squeeze(-1)
            x_te[:, :, 1] = -x_te[:, :, 1]
            z_te_sw = torch.bmm(F.relu(torch.bmm(x_te, w[c0:c1])), vc).squeeze(-1)
            ood_acc[c0:c1] = ((z_te > 0) == (y_te > 0)).float().mean(1)
            u_te = 0.5 * (z_te + z_te_sw) * y_te
            s_te_eff = 0.5 * (z_te - z_te_sw) * s_te
            ratio_us_uc[c0:c1] = s_te_eff.mean(1).abs() / (u_te.mean(1).abs() + 1e-12)
            del x_te

        def _unorm(ha, ya, ea):
            c0 = ha[(ya == 1) & (ea == 0)].mean(0) - ha[(ya == 1) & (ea == 1)].mean(0)
            c1 = ha[(ya == -1) & (ea == 0)].mean(0) - ha[(ya == -1) & (ea == 1)].mean(0)
            return float(torch.sqrt(c0.square().sum() + c1.square().sum()).item())

        rows = []
        for bi, (cfg, sd) in enumerate(configs_seeds):
            extra_ood = {}
            for p_req in cfg.get("_extra_poods", ()):
                xb, yb, _, _ = _draw_2d(sd + int(round(1000 * p_req)), 3000, eff_dxi, float(cfg["gamma_c"]), float(cfg["gamma_s"]), float(cfg["eta_c"]), sigs[bi], torch.full((3000,), p_req))
                zt = (F.relu(xb @ w[bi]) @ v_vec).squeeze(-1)
                extra_ood[p_req] = float(((zt > 0) == (yb > 0)).float().mean().item())
            lr_val = 0.0
            if cfg.get("_need_cav", False):
                n_cav = 5000
                ev_c = torch.cat([torch.zeros(n_cav // 2, dtype=torch.long), torch.ones(n_cav - n_cav // 2, dtype=torch.long)])
                xc, yc_v, _, _ = _draw_2d(sd + 777, n_cav, eff_dxi, float(cfg["gamma_c"]), float(cfg["gamma_s"]), float(cfg["eta_c"]), sigs[bi], torch.where(ev_c == 0, float(cfg["p0"]), float(cfg["p1"])))
                h_cav = F.relu(xc @ w[bi])
                lr_val = _unorm(h_tr[bi], y_tr[bi], e_tr[bi]) / (_unorm(h_cav, yc_v, ev_c.to(DEV)) + 1e-12)
            rows.append({
                "ood_acc": float(ood_acc[bi].item()), "extra_ood": extra_ood, "src_conf_acc": float(src_conf_acc[bi].item()),
                "ratio_us_uc": float(ratio_us_uc[bi].item()), "du_tr": float(du_tr[bi].item()), "ds_tr": float(ds_tr[bi].item()),
                "nu_conf": float(nu_conf[bi].item()), "leace_u_ratio": lr_val,
                "pr_p": float(pr_p[bi].item()), "pr_m": float(pr_m[bi].item()), "tr_q": float(tr_q[bi].item()),
            })
    if DEV.type == "mps":
        torch.mps.empty_cache()
    return rows


def eval_gate_rf_nn(case: dict, seeds=(SEED_BASE, SEED_BASE + 1, SEED_BASE + 2, SEED_BASE + 3, SEED_BASE + 4)):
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
    xt_t, xb_t, yt = torch.from_numpy(np.stack(xt_l)).to(DEV), torch.from_numpy(np.stack(xb_l)).to(DEV), torch.from_numpy(np.stack(y_l)).to(DEV)
    cat_tr = torch.cat([xb_t, xt_t], dim=-1) if rf_type != "disjoint" else None

    torch.manual_seed(SEED_BASE)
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
            xp, xm = torch.from_numpy((mu_s[None, :] + xi_t).astype(np.float32)).to(DEV), torch.from_numpy((-mu_s[None, :] + xi_t).astype(np.float32)).to(DEV)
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
    return np.eye(d) - S_half @ (U_r @ U_r.T) @ S_inv_half, mu_H


def eval_resnet18_real(cases):
    sys.path.insert(0, str(ARCHIVE))
    import run as ref
    from audit_uniform_saturation import paired_view

    px_src, y_src_t, e_src_t, _ = ref.load_split("source")
    px_te, y_te_t, _, ag_te_t = ref.load_split("test")
    used_cars = {px_src[i, :, 32:].numpy().tobytes() for i in range(len(px_src))} | {px_te[i, :, 32:].numpy().tobytes() for i in range(len(px_te))}
    used_digits = {px_src[i, 0, 2:30, 2:30].numpy().tobytes() for i in range(len(px_src))} | {px_te[i, 0, 2:30, 2:30].numpy().tobytes() for i in range(len(px_te))}

    unused_cars = []
    for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
        with (RAWDIR / "cifar-10-batches-py" / name).open("rb") as f:
            data = pickle.load(f, encoding="bytes")
        for row, label in zip(data[b"data"], data[b"labels"]):
            if label in (1, 9):
                img = row.reshape(3, 32, 32).astype(np.uint8)
                if img.tobytes() not in used_cars:
                    unused_cars.append((img, int(label == 9)))
    unused_digits = {0: [], 1: []}
    for part in ("train", "t10k"):
        x = np.fromfile(RAWDIR / "MNIST/raw" / f"{part}-images-idx3-ubyte", dtype=np.uint8, offset=16).reshape(-1, 28, 28)
        y = np.fromfile(RAWDIR / "MNIST/raw" / f"{part}-labels-idx1-ubyte", dtype=np.uint8, offset=8)
        for row, label in zip(x, y):
            if label in (0, 1) and row.tobytes() not in used_digits:
                unused_digits[int(label)].append(row)

    rng = np.random.default_rng(SEED_BASE)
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

    def _encode(data, fp16=True):
        with torch.inference_mode(), torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=(fp16 and DEV.type == "mps")):
            return np.concatenate([net.encoder(b_.to(DEV)).float().cpu().double().numpy() for b_ in data.split(1024)], 0)

    warm_oods = []
    for sd in (21, 22, 23):
        root = ARCHIVE if sd == 21 else CF_THREE / f"seed{sd}"
        cp = torch.load(root / "warm_100.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(cp["model"]); net.eval()
        w = net.class_classifier.weight.detach().cpu().double().numpy().reshape(-1)
        b = float(net.class_classifier.bias.detach().cpu().double().item())
        hs, ht = _encode(x_src), _encode(x_te)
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
            h_all = _encode(torch.cat([x_pool, x_te, sw_te], dim=0))
            hp, ht, hts = h_all[:n_pool], h_all[n_pool:n_pool + len(x_te)], h_all[n_pool + len(x_te):]
            d_true = 0.5 * ((ht - hts)[digit_te == 1].mean(0) - (ht - hts)[digit_te == 0].mean(0))
            s_base = float(np.mean(np.abs(0.5 * ((ht - hts) @ w))))
            feats[fam].append((w, b, hp, ht, hts, d_true, s_base))

    out, ood_by_pair = {}, {}
    req_pairs = sorted({(c["fam"], int(c["N_val"])) for c in cases} | {("vrex", 640)})
    for fam, n_val in req_pairs:
        cos_seeds, ret_seeds, ood_seeds = [], [], []
        gamma = 0.25 * math.sqrt(512.0 / n_val)
        for w, b, hp, ht, hts, d_true, s_base in feats[fam]:
            c_draws, r_draws, o_draws = [], [], []
            for _ in range(5):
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
                r_draws.append(float(np.mean(np.abs(0.5 * ((ht - hts) @ wn)))) / (s_base + 1e-12))
                o_draws.append(float(np.mean((ht @ wn + bn > 0) == (y_te == 1))))
            cos_seeds.append(float(np.mean(c_draws)))
            ret_seeds.append(float(np.mean(r_draws)))
            ood_seeds.append(float(np.mean(o_draws)))
        out[(fam, n_val)] = {"cos_dhat_dtrue": cos_seeds, "shortcut_retention_ratio": ret_seeds}
        ood_by_pair[f"{fam}_n{n_val}"] = float(np.mean(ood_seeds))
    return out, warm_oods, ood_by_pair


def main():
    t0 = time.time()
    locked = json.loads(LOCKED_PATH.read_text())
    preds = locked["predictions"]

    fresh_holdouts = [
        {"id": "fresh_hold_near_margin_k0.045_ood", "split": "holdout", "tolerance": 0.07,
         "case": {"model": "2d_moreau", "gamma_c": 1.05, "gamma_s": 1.35, "p0": 0.93, "p1": 0.72, "eta_c": 0.14, "p_ood": 0.12, "n": 1000, "d_xi": 3000, "mu_l2": 0.02, "lam": 35.0, "kappa_xi": 0.045, "n_cav": 5000, "observable": "ood_acc"}},
        {"id": "fresh_hold_lowmem_k0.002_lam20_ratio", "split": "holdout", "tolerance": 0.18,
         "case": {"model": "2d_moreau", "gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75, "eta_c": 0.15, "p_ood": 0.10, "n": 1000, "d_xi": 3000, "mu_l2": 0.02, "lam": 20.0, "kappa_xi": 0.002, "n_cav": 5000, "observable": "ratio_us_uc"}},
        {"id": "fresh_hold_gate_merged_yc_inter", "split": "holdout", "tolerance": 0.08,
         "case": {"model": "gate_rf", "rf_type": "merged", "gamma_c": 1.0, "gamma_s": 1.4, "sigma_xi": 1.2, "eta_c": 0.15, "p_align": 0.90, "n": 2000, "d_p": 64, "mu_l2": 0.02, "observable": "yc_interaction"}},
        {"id": "fresh_hold_resnet18_vrex_n480_retention", "split": "holdout", "tolerance": 0.07,
         "case": {"model": "resnet18_cavity", "dataset": "cifarmnist_resnet18", "fam": "vrex", "arm": "native", "step": 500, "seeds": [21, 22, 23], "d_feat": 512, "norm_dpop2": 20.58738, "sigma_par2": 73.4544, "tr_noise_perp": 16.2589, "cos_pop_true": 0.999679, "lam1_wy": 78.6545, "pr_perp": 5.0275, "N_val": 480, "observable": "shortcut_retention_ratio"}},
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
            p_ood_v = float(c.get("p_ood", 0.1))
            if abs(p_ood_v - float(ent.get("p_ood", 0.1))) > 1e-6:
                ent.setdefault("_extra_poods", set()).add(p_ood_v)
        elif m_type == "gate_rf":
            gate_cases.append(c)
        elif m_type in ("resnet18_cavity", "cavity_bbp"):
            res_cases.append(c)

    by_shape = {}
    for key, c in moreau_groups.items():
        if "_extra_poods" in c:
            c["_extra_poods"] = tuple(sorted(c["_extra_poods"]))
        n_seeds = 20 if (float(c["kappa_xi"]) in (0.0, 0.002) and abs(float(c["lam"]) - 50.0) < 1e-6) else 5
        sk = (int(c["n"]), int(c["d_xi"]), float(c["kappa_xi"]) == 0.0)
        by_shape.setdefault(sk, []).append((key, c, [SEED_BASE + i for i in range(n_seeds)]))

    moreau_samples = {}
    for sk, items in by_shape.items():
        ts = time.time()
        flat = [(c, sd, key) for key, c, sds in items for sd in sds]
        for i in range(0, len(flat), 130):
            chunk = flat[i : i + 130]
            res_list = run_2d_moreau_batch([(c, sd) for c, sd, _ in chunk])
            for (_, _, key), r in zip(chunk, res_list):
                moreau_samples.setdefault(key, []).append(r)
        print(f"shape {sk} b={len(flat)}: {time.time()-ts:.2f}s", flush=True)

    ts = time.time()
    a4_cap = run_2d_moreau_batch([({"gamma_c": 1.0, "gamma_s": 1.2, "p0": 0.95, "p1": 0.75, "eta_c": 0.15, "p_ood": 0.1, "n": 1000, "d_xi": 50, "mu_l2": 1e-4, "lam": 50.0, "kappa_xi": 0.5}, SEED_BASE + i) for i in range(5)], width=64, steps=1000, use_fp16=False)
    print(f"a4: {time.time()-ts:.2f}s", flush=True)

    ts = time.time()
    gate_cache = {}
    for c in gate_cases:
        gkey = tuple(sorted((k, str(v)) for k, v in c.items() if k != "observable"))
        if gkey not in gate_cache:
            gate_cache[gkey] = eval_gate_rf_nn(c)
    print(f"gate: {time.time()-ts:.2f}s", flush=True)

    ts = time.time()
    res_out, warm_oods, res_ood = eval_resnet18_real(res_cases)
    print(f"resnet18: {time.time()-ts:.2f}s", flush=True)

    measurements = []
    for item in all_items:
        c = item["case"]
        m_type, obs = c.get("model", "2d_moreau"), c["observable"]
        if m_type == "2d_moreau":
            key = (c["gamma_c"], c["gamma_s"], c["p0"], c["p1"], c["eta_c"], c["n"], c["d_xi"], c["mu_l2"], c["lam"], c["kappa_xi"])
            p_req = float(c.get("p_ood", 0.1))
            if obs == "ood_acc" and p_req in moreau_samples[key][0]["extra_ood"]:
                samps = [r["extra_ood"][p_req] for r in moreau_samples[key]]
            else:
                samps = [r[obs] for r in moreau_samples[key]]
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
    p_map = {it["id"]: it for it in preds}
    r008 = moreau_samples[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, 0.08)]
    r000 = moreau_samples[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, 0.0)]
    r500 = moreau_samples[(1.0, 1.2, 0.95, 0.75, 0.15, 500, 1500, 0.02, 50.0, 0.08)]
    r2000 = moreau_samples[(1.0, 1.2, 0.95, 0.75, 0.15, 2000, 6000, 0.02, 50.0, 0.08)]

    max_pr = max(max(float(np.mean([r["pr_p"] for r in moreau_samples[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, kp)]])),
                     float(np.mean([r["pr_m"] for r in moreau_samples[(1.0, 1.2, 0.95, 0.75, 0.15, 1000, 3000, 0.02, 50.0, kp)]])))
                 for kp in (0.0, 0.002, 0.01, 0.03, 0.08))
    trqs = [float(np.mean([r["tr_q"] for r in rs])) for rs in (r500, r008, r2000)]
    trq_spread = (max(trqs) - min(trqs)) / (trqs[1] + 1e-12)
    a3_ood_err = max(abs(m_map[it["id"]] - it["value"]) for it in preds if it["case"].get("observable") == "ood_acc" and 0.03 <= float(it["case"].get("kappa_xi", -1)) <= 0.12)
    du0 = float(np.mean([r["du_tr"] for r in r000]))
    a2_ids = ("cal_k0.0_ratio_us_uc", "cal_k0.0_ds_tr", "cal_k0.0_lam10_ratio_us_uc", "cal_k0.0_lam10_ds_tr", "cal_k0.002_ratio_us_uc", "cal_k0.002_ds_tr")
    a2_fail = abs(du0) > 0.05 or any(abs(m_map[i] - p_map[i]["value"]) > p_map[i]["tolerance"] for i in a2_ids)
    a4_min_pr = min(float(np.mean([r["pr_p"] for r in a4_cap])), float(np.mean([r["pr_m"] for r in a4_cap])))
    disjoint_yc = float(np.mean(gate_cache[tuple(sorted((k, str(v)) for k, v in gate_cases[0].items() if k != "observable"))]["yc_interaction"]))
    a5_fail = abs(disjoint_yc) >= 0.02 or any(abs(m_map[it["id"]] - it["value"]) > it["tolerance"] for it in preds if it["case"].get("model") == "gate_rf")
    a6_mono = m_map["hold_vrex_k0.08_n500_leace_u_ratio"] > m_map["hold_vrex_k0.08_leace_u_ratio"] > m_map["hold_vrex_k0.08_n2000_leace_u_ratio"]
    a6_res_fail = any(abs(m_map[it["id"]] - it["value"]) > it["tolerance"] for it in preds if it["case"].get("model") == "resnet18_cavity")

    assumption_probes = [
        {"assumption_id": "A1", "is_root": True, "falsified": bool(max_pr > 1.30),
         "evidence": f"5-to-20-seed >=1000-step MLP max(PR_+, PR_-)={max_pr:.3f} across kappa<=0.08 (threshold <=1.30)."},
        {"assumption_id": "A2", "is_root": False, "falsified": bool(a2_fail),
         "evidence": f"20-seed k=0 du_tr={du0:+.4f}, ratio={m_map['cal_k0.0_ratio_us_uc']:.3f}, ds_tr={m_map['cal_k0.0_ds_tr']:.3f}; k=0.002 ratio={m_map['cal_k0.002_ratio_us_uc']:.3f}, ds_tr={m_map['cal_k0.002_ds_tr']:.3f}."},
        {"assumption_id": "A3", "is_root": True, "falsified": bool(trq_spread > 0.25 or a3_ood_err > 0.08),
         "evidence": f"Tr(Q) n=500/1000/2000={trqs[0]:.4f}/{trqs[1]:.4f}/{trqs[2]:.4f} (rel_spread={trq_spread:.3f}); max k in [0.03,0.12] OOD diff={a3_ood_err:.4f}."},
        {"assumption_id": "A4", "is_root": False, "falsified": bool(a4_min_pr <= 2.0),
         "evidence": f"Cover capacity d_xi=50, n=1000: min(PR_+, PR_-)={a4_min_pr:.2f} > 2.0."},
        {"assumption_id": "A5", "is_root": False, "falsified": bool(a5_fail),
         "evidence": f"5-seed Patch-CNN Disjoint yc_inter={disjoint_yc:+.5f}, mean_gain={m_map['cal_gate_disjoint_mean_gain']:.4f}; Merged yc_inter={m_map['fresh_hold_gate_merged_yc_inter']:.4f}."},
        {"assumption_id": "A6", "is_root": False, "falsified": bool((not a6_mono) or a6_res_fail),
         "evidence": f"LEACE n=500/1000/2000={m_map['hold_vrex_k0.08_n500_leace_u_ratio']:.4f}/{m_map['hold_vrex_k0.08_leace_u_ratio']:.4f}/{m_map['hold_vrex_k0.08_n2000_leace_u_ratio']:.4f}; warm_100+LEACE OOD={np.mean(warm_oods)*100:.2f}% vs V-REx N_val=640={res_ood.get('vrex_n640',0)*100:.2f}%."},
    ]

    null_vals = {
        it["id"]: (1.0 - float(it["case"].get("eta_c", 0.15)) if it["case"]["observable"] in ("ood_acc", "src_conf_acc")
                   else (1.0 if it["case"]["observable"] == "leace_u_ratio"
                         else (float(it["case"].get("cos_pop_true", 1.0)) if it["case"]["observable"] == "cos_dhat_dtrue" else 0.0)))
        for it in all_items
    }
    OUT_PATH.write_text(json.dumps({
        "seed": BASE_SEED, "runtime_sec": round(time.time() - t0, 2),
        "warm_100_leace_ood_seeds": warm_oods, "resnet18_leace_ood_by_nval": res_ood,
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
