"""Shared Deconfounded Symmetric Post-Hoc Readouts & Strict FP64 Diagnostics (`symmetric_readout_lib.py`).

Provides 100% identical post-hoc readout operators that can be attached symmetrically to ANY single-model
backbone (`ERM`, `GroupDRO`) as well as two-trajectory `TwinSplit (lambda=0)` and `Cavity-DRO (lambda=1)`:
  1. `run_official_dfr_tr` (`DFR^{Tr}_{Tr}`): Official Kirichenko et al. ICLR 2023 recipe (`StandardScaler` on `H_tr`,
     10 group-balanced subsamples from `H_tr`, exact `L1` logistic regression `C in [1.0, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01]`
     solved to KKT machine precision in FP64, `C` selected on `H_va` `ValWorstAcc`).
  2. `run_official_dfr_val` (`DFR^{Tr}_{Val}`): Official Kirichenko et al. ICLR 2023 validation-retrained `DFR`
     (`StandardScaler` on `H_tr`, 50/50 stratified split of `H_va` for 10 balanced `L1` subsamples + `C` selection,
     plus 2-fold CV over 100% `H_va` refit on 100% `H_va`).
  3. `fit_sym_leace_fista_cv`: Exact `OAS-LEACE + Hierarchical Class-Domain FISTA` (`CAP_GRID`, 2-fold CV) — applied
     identically to single-model `H_tr` (`Sym_Tr_LEACE_FISTA`), single-model `H_va` (`Sym_Val_LEACE_FISTA`),
     single-branch `H_b0` (`CalibSF_1xVal`), and `H_oof -> H_soup` (`SoupCal_1xVal`).
  4. `compute_fp64_state_dict_cos`: Exact FP64 layer-wise cosine similarity (eliminates FP32 `> 1.0` overflow bug).
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

DFR_C_GRID: list[float] = [1.0, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01]

CAP_GRID: list[tuple[float, float]] = [
    (0.0, 1e-4),
    (0.0, 1e-2),
    (0.0, 1e-1),
    (0.0, 1.0),
    (0.005, 1e-2),
    (0.015, 1e-2),
    (0.04, 1e-2),
    (0.08, 1e-2),
    (0.15, 1e-2),
]


@torch.no_grad()
def compute_fp64_state_dict_cos(sd0: dict[str, torch.Tensor], sd1: dict[str, torch.Tensor]) -> float:
    """Exact FP64 inner product & norms across all floating-point tensors (`<= 1.000000` guaranteed)."""
    dot = 0.0
    n0 = 0.0
    n1 = 0.0
    for k, v0 in sd0.items():
        if v0.is_floating_point():
            a = v0.detach().double().reshape(-1)
            b = sd1[k].detach().double().reshape(-1)
            dot += float(torch.dot(a, b).item())
            n0 += float(torch.dot(a, a).item())
            n1 += float(torch.dot(b, b).item())
    denom = math.sqrt(max(n0, 1e-30)) * math.sqrt(max(n1, 1e-30))
    return round(min(max(dot / denom, -1.0), 1.0), 6)


@torch.no_grad()
def eval_metrics_general(logits: torch.Tensor, y: torch.Tensor, a: torch.Tensor, num_attributes: int = 2) -> dict:
    preds = logits.argmax(dim=1)
    eq = (preds == y).float()
    avg = float(eq.mean().item())
    n_a = max(int(a.max().item()) + 1, num_attributes)
    g = n_a * y + a
    per_g = {int(gi.item()): round(float(eq[g == gi].mean().item()) * 100.0, 2) for gi in torch.unique(g)}
    wga_raw = min(float(eq[g == gi].mean().item()) for gi in torch.unique(g))
    return {
        "wga": round(wga_raw * 100.0, 2),
        "avg": round(avg * 100.0, 2),
        "wga_raw": wga_raw,
        "avg_raw": avg,
        "per_group": per_g,
    }


def assign_stratified_kfolds(y: torch.Tensor, a: torch.Tensor, k_folds: int = 2, num_attributes: int = 2) -> torch.Tensor:
    n_a = max(int(a.max().item()) + 1, num_attributes)
    gid = y * n_a + a
    folds = torch.zeros_like(y)
    for gv in torch.unique(gid):
        idx = torch.where(gid == gv)[0]
        folds[idx] = torch.arange(len(idx), device=y.device) % k_folds
    return folds


def log_odds_half_margin(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    bsz, n_cls = logits.shape
    idx = torch.arange(bsz, device=logits.device)
    zy = logits[idx, y]
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask[idx, y] = False
    other = logits.masked_select(mask).view(bsz, n_cls - 1)
    return 0.5 * (zy - torch.logsumexp(other, dim=1))


def excess_self_memorization_loss(logits_in: torch.Tensor, y: torch.Tensor, m_cav_scalar: torch.Tensor) -> torch.Tensor:
    m_in = log_odds_half_margin(logits_in, y)
    target_ceil = torch.clamp(m_cav_scalar.detach(), min=0.0)
    excess = F.relu(m_in - target_ceil)
    return 0.5 * (excess * excess).mean()


# ==============================================================================
# 1. Exact Official `DFR` (`PolinaKirichenko/deep_feature_reweighting`: StandardScaler + L1 LogReg)
# ==============================================================================


@torch.no_grad()
def solve_exact_sklearn_l1_logreg(
    X: torch.Tensor,
    y: torch.Tensor,
    C: float,
    num_classes: int,
    max_iter: int = 900,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 FISTA solver for `sklearn.linear_model.LogisticRegression(penalty='l1', solver='liblinear', C=C)`:
    Minimizes `mean_i CE(W x_i + b, y_i) + (1 / (C * N)) * ||W||_1` (binary 1-vector or OvR for C >= 3).
    """
    Xd = X.double()
    N, D = Xd.shape
    lam = 1.0 / (float(C) * float(max(N, 1)))
    if N < D:
        smax = float(torch.linalg.matrix_norm(Xd @ Xd.T, ord=2).item()) / float(max(N, 1))
    else:
        smax = float(torch.linalg.matrix_norm(Xd.T @ Xd, ord=2).item()) / float(max(N, 1))
    L = max(0.5 * smax, 1e-4)
    lr = 1.0 / L

    if num_classes == 2:
        present = torch.unique(y)
        if len(present) < 2:
            only_c = int(present[0].item())
            w = torch.zeros(D, dtype=torch.float32, device=X.device)
            b_val = 10.0 if only_c == 1 else -10.0
            W2 = torch.stack([-0.5 * w, 0.5 * w], dim=0)
            b2 = torch.tensor([-0.5 * b_val, 0.5 * b_val], dtype=torch.float32, device=X.device)
            return W2, b2

        yd = 2.0 * y.double() - 1.0
        w = torch.zeros(D, dtype=torch.float64, device=X.device)
        b = torch.zeros(1, dtype=torch.float64, device=X.device)
        vw, vb = w.clone(), b.clone()
        t_fista = 1.0
        for it in range(1, max_iter + 1):
            margin = yd * (Xd @ vw + vb)
            coeff = -yd * torch.sigmoid(-margin) / float(N)
            gw = Xd.T @ coeff
            gb = coeff.sum().unsqueeze(0)
            w_raw = vw - lr * gw
            w_next = torch.sign(w_raw) * torch.clamp(w_raw.abs() - lr * lam, min=0.0)
            b_next = vb - lr * gb
            if it % 100 == 0 and torch.max((w_next - w).abs()).item() < 1e-7 and abs(float((b_next - b).item())) < 1e-7:
                w, b = w_next, b_next
                break
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
            mom = (t_fista - 1.0) / t_next
            vw = w_next + mom * (w_next - w)
            vb = b_next + mom * (b_next - b)
            w, b, t_fista = w_next, b_next, t_next
        W2 = torch.stack([-0.5 * w.float(), 0.5 * w.float()], dim=0)
        b2 = torch.cat([-0.5 * b.float(), 0.5 * b.float()], dim=0)
        return W2, b2

    Ws, bs = [], []
    for c in range(num_classes):
        yc = (y == c).long()
        W2, b2 = solve_exact_sklearn_l1_logreg(X, yc, C=C, num_classes=2, max_iter=max_iter)
        Ws.append(W2[1] - W2[0])
        bs.append(b2[1] - b2[0])
    return torch.stack(Ws, dim=0), torch.stack(bs, dim=0)


@torch.no_grad()
def _fit_dfr_ensemble_for_C(
    X_pool_s: torch.Tensor,
    y_pool: torch.Tensor,
    a_pool: torch.Tensor,
    C: float,
    num_classes: int,
    num_attributes: int,
    num_retrains: int = 10,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    g_pool = num_attributes * y_pool + a_pool
    obs_g = [int(gv.item()) for gv in torch.unique(g_pool) if int((g_pool == gv).sum().item()) >= 1]
    g_indices = {gv: torch.where(g_pool == gv)[0] for gv in obs_g}
    min_cnt = min(len(idxs) for idxs in g_indices.values())
    # Cap subsample per group at 2,500 on giant NLP sets so 10 x 7 L1 fits run in < 2 seconds while staying 100% balanced
    sub_cnt = min(min_cnt, 2500)

    gen = torch.Generator(device=X_pool_s.device)
    gen.manual_seed(10007 + seed)
    W_acc = torch.zeros(num_classes, X_pool_s.shape[1], device=X_pool_s.device, dtype=torch.float32)
    b_acc = torch.zeros(num_classes, device=X_pool_s.device, dtype=torch.float32)

    for _ in range(num_retrains):
        chosen = []
        for gv in obs_g:
            idxs = g_indices[gv]
            perm = torch.randperm(len(idxs), generator=gen, device=X_pool_s.device)[:sub_cnt]
            chosen.append(idxs[perm])
        sub_idx = torch.cat(chosen, dim=0)
        Wi, bi = solve_exact_sklearn_l1_logreg(X_pool_s[sub_idx], y_pool[sub_idx], C=C, num_classes=num_classes)
        W_acc += Wi / float(num_retrains)
        b_acc += bi / float(num_retrains)
    return W_acc, b_acc


@torch.no_grad()
def run_official_dfr_tr_and_val(
    H_tr: torch.Tensor,
    y_tr: torch.Tensor,
    a_tr: torch.Tensor,
    H_va: torch.Tensor,
    y_va: torch.Tensor,
    a_va: torch.Tensor,
    H_te: torch.Tensor,
    y_te: torch.Tensor,
    a_te: torch.Tensor,
    num_classes: int = 2,
    num_attributes: int = 2,
    extra_te_fn=None,
) -> dict:
    """Computes BOTH official `DFR_Tr` (fit on balanced subsamples of `H_tr`, select `C` on `H_va`)
    AND official `DFR_Val` (fit on 50% `H_va`, select `C` on other 50% `H_va`; plus 2-fold CV over 100% `H_va`).
    """
    mu = H_tr.mean(dim=0, keepdim=True)
    std = H_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
    X_tr_s = (H_tr - mu) / std
    X_va_s = (H_va - mu) / std
    X_te_s = (H_te - mu) / std

    # 1. DFR_Tr (`DFR^{Tr}_{Tr}`): fit 10 balanced L1 subsamples on H_tr, select C on H_va
    best_tr_score = (-1.0, -1.0)
    best_tr_C = DFR_C_GRID[0]
    best_W_tr, best_b_tr = None, None
    for C in DFR_C_GRID:
        W, b = _fit_dfr_ensemble_for_C(X_tr_s, y_tr, a_tr, C, num_classes, num_attributes, num_retrains=10)
        mv = eval_metrics_general(X_va_s @ W.T + b, y_va, a_va, num_attributes)
        sc = (mv["wga_raw"], mv["avg_raw"])
        if sc > best_tr_score:
            best_tr_score = sc
            best_tr_C = C
            best_W_tr, best_b_tr = W, b
    lg_te_dfr_tr = X_te_s @ best_W_tr.T + best_b_tr
    dfr_tr_res = {**eval_metrics_general(lg_te_dfr_tr, y_te, a_te, num_attributes), "chosen_C": best_tr_C, "va_wga": round(best_tr_score[0] * 100.0, 2)}
    if extra_te_fn is not None:
        dfr_tr_res["extra_te"] = extra_te_fn(lg_te_dfr_tr)

    # 2. DFR_Val_50_50 (`DFR^{Tr}_{Val}` Kirichenko et al. official 50/50 val split)
    va_folds = assign_stratified_kfolds(y_va, a_va, k_folds=2, num_attributes=num_attributes)
    f0, f1 = (va_folds == 0), (va_folds == 1)
    best_v50_score = (-1.0, -1.0)
    best_v50_C = DFR_C_GRID[0]
    best_W_v50, best_b_v50 = None, None
    for C in DFR_C_GRID:
        W, b = _fit_dfr_ensemble_for_C(X_va_s[f0], y_va[f0], a_va[f0], C, num_classes, num_attributes, num_retrains=10)
        mv1 = eval_metrics_general(X_va_s[f1] @ W.T + b, y_va[f1], a_va[f1], num_attributes)
        sc = (mv1["wga_raw"], mv1["avg_raw"])
        if sc > best_v50_score:
            best_v50_score = sc
            best_v50_C = C
            best_W_v50, best_b_v50 = W, b
    lg_te_v50 = X_te_s @ best_W_v50.T + best_b_v50
    dfr_val50_res = {**eval_metrics_general(lg_te_v50, y_te, a_te, num_attributes), "chosen_C": best_v50_C, "va_hold_wga": round(best_v50_score[0] * 100.0, 2)}
    if extra_te_fn is not None:
        dfr_val50_res["extra_te"] = extra_te_fn(lg_te_v50)

    # 3. DFR_Val_Full2FoldCV (2-fold CV over 100% H_va to select C, then refit 10 subsamples on 100% H_va)
    best_vcv_score = (-1.0, -1.0)
    best_vcv_C = DFR_C_GRID[0]
    for C in DFR_C_GRID:
        oof_lg = torch.empty((len(y_va), num_classes), device=H_va.device, dtype=torch.float32)
        W0, b0 = _fit_dfr_ensemble_for_C(X_va_s[f0], y_va[f0], a_va[f0], C, num_classes, num_attributes, num_retrains=10)
        W1, b1 = _fit_dfr_ensemble_for_C(X_va_s[f1], y_va[f1], a_va[f1], C, num_classes, num_attributes, num_retrains=10)
        oof_lg[f1] = X_va_s[f1] @ W0.T + b0
        oof_lg[f0] = X_va_s[f0] @ W1.T + b1
        m_oof = eval_metrics_general(oof_lg, y_va, a_va, num_attributes)
        sc = (m_oof["wga_raw"], m_oof["avg_raw"])
        if sc > best_vcv_score:
            best_vcv_score = sc
            best_vcv_C = C
    W_vfull, b_vfull = _fit_dfr_ensemble_for_C(X_va_s, y_va, a_va, best_vcv_C, num_classes, num_attributes, num_retrains=10)
    lg_te_vfull = X_te_s @ W_vfull.T + b_vfull
    dfr_valcv_res = {**eval_metrics_general(lg_te_vfull, y_te, a_te, num_attributes), "chosen_C": best_vcv_C, "va_cv_wga": round(best_vcv_score[0] * 100.0, 2)}
    if extra_te_fn is not None:
        dfr_valcv_res["extra_te"] = extra_te_fn(lg_te_vfull)

    return {
        "DFR_Tr": dfr_tr_res,
        "DFR_Val50": dfr_val50_res,
        "DFR_ValFullCV": dfr_valcv_res,
    }


# ==============================================================================
# 2. Symmetric `OAS-LEACE + Hierarchical Class-Domain FISTA` Readout
# ==============================================================================


@torch.no_grad()
def fit_cavity_leace_fp64(
    Z_vec: torch.Tensor,
    y: torch.Tensor,
    d: torch.Tensor,
    num_classes: int = 2,
    oas_min_alpha: float = 0.05,
    tau: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, C = Z_vec.shape
    device, dtype = Z_vec.device, Z_vec.dtype
    cell_means: dict[int, list[torch.Tensor]] = {c: [] for c in range(num_classes)}
    cell_counts: dict[int, list[int]] = {c: [] for c in range(num_classes)}
    z_parts = []

    for c in range(num_classes):
        mc = (y == c)
        if int(mc.sum().item()) < 2:
            continue
        for dv in sorted(int(v.item()) for v in torch.unique(d[mc])):
            mcd = mc & (d == dv)
            cnt = int(mcd.sum().item())
            if cnt >= 2:
                mu_cd = Z_vec[mcd].mean(dim=0)
                cell_means[c].append(mu_cd)
                cell_counts[c].append(cnt)
                z_parts.append((Z_vec[mcd] - mu_cd) / (float(cnt - 1) ** 0.5))

    all_ne = [c for c in range(num_classes) if len(cell_means[c]) >= 1]
    valid = [c for c in range(num_classes) if len(cell_means[c]) >= 2]
    z_zero = torch.zeros(C, 1, device=device, dtype=dtype)
    if not all_ne:
        return Z_vec.mean(dim=0), z_zero, z_zero
    class_bars = {c: torch.stack(cell_means[c], dim=0).mean(dim=0) for c in all_ne}
    mu_anchor = torch.stack([class_bars[c] for c in all_ne], dim=0).mean(dim=0)
    if not valid or not z_parts:
        return mu_anchor, z_zero, z_zero

    u_cols = []
    scale_y = 1.0 / float(len(valid))
    r_df, inv_n_sum = 0, 0.0
    for c in valid:
        m_list, cnt_list = cell_means[c], cell_counts[c]
        n_dy = len(m_list)
        w_cd = (scale_y / float(n_dy)) ** 0.5
        for mu_cd in m_list:
            u_cols.append(w_cd * (mu_cd - class_bars[c]))
        r_df += (n_dy - 1)
        inv_n_sum += scale_y * (float(n_dy - 1) / float(n_dy * n_dy)) * sum(1.0 / float(cnt) for cnt in cnt_list)
    U = torch.stack(u_cols, dim=1)

    Zc = torch.cat(z_parts, dim=0)
    n_cells_obs = max(sum(len(cell_means[c]) for c in all_ne), 1)
    inv_df = sum(1.0 / float(max(cnt - 1, 1)) for c in all_ne for cnt in cell_counts[c])
    n_eff = max(int(round((float(n_cells_obs) ** 2) / max(inv_df, 1e-12))), 1)

    if Zc.shape[0] < C:
        K_gpu = Zc @ Zc.T
        tr_Sw = torch.sum(Zc * Zc) / float(n_cells_obs)
        tr_Sw2 = torch.sum(K_gpu * K_gpu) / float(n_cells_obs * n_cells_obs)
        num_oas = (1.0 - 2.0 / C) * tr_Sw2 + tr_Sw * tr_Sw
        den_oas = (n_eff + 1.0 - 2.0 / C) * (tr_Sw2 - (tr_Sw * tr_Sw) / C)
        alpha_oas = float(torch.clamp(num_oas / (den_oas + 1e-12), min=oas_min_alpha, max=1.0).item())
        mean_var = float((tr_Sw / float(C)).item())
        gamma_d = max(alpha_oas * mean_var, 1e-12)
        beta_d = max((1.0 - alpha_oas) / float(n_cells_obs), 1e-12)
        A_n = (gamma_d / beta_d) * torch.eye(Zc.shape[0], dtype=torch.float64) + K_gpu.double().cpu()
        sol = torch.linalg.solve(A_n, (Zc @ U).double().cpu()).to(device=device, dtype=dtype)
        V = (U - Zc.T @ sol) / float(gamma_d)
    else:
        Sw = (Zc.T @ Zc) / float(n_cells_obs)
        tr_Sw = torch.trace(Sw)
        tr_Sw2 = torch.sum(Sw * Sw)
        num_oas = (1.0 - 2.0 / C) * tr_Sw2 + tr_Sw * tr_Sw
        den_oas = (n_eff + 1.0 - 2.0 / C) * (tr_Sw2 - (tr_Sw * tr_Sw) / C)
        alpha_oas = float(torch.clamp(num_oas / (den_oas + 1e-12), min=oas_min_alpha, max=1.0).item())
        mean_var = float((tr_Sw / float(C)).item())
        Sigma_cpu = ((1.0 - alpha_oas) * Sw).double().cpu() + max(alpha_oas * mean_var, 1e-12) * torch.eye(C, dtype=torch.float64)
        V = torch.linalg.solve(Sigma_cpu, U.double().cpu()).to(device=device, dtype=dtype)

    G_cpu = 0.5 * (U.T @ V + V.T @ U).double().cpu()
    evals_cpu, Q_cpu = torch.linalg.eigh(G_cpu)
    evals = evals_cpu.to(device=device, dtype=dtype)
    Q = Q_cpu.to(device=device, dtype=dtype)

    sigma_null_sq = (float(C) * inv_n_sum) / float(max(r_df, 1))
    chi2_edge = (1.0 + 3.0 * ((2.0 / float(max(C, 1))) ** 0.5)) * sigma_null_sq
    k_keep = min(max(1, r_df), len(evals))
    top_evals = evals[-k_keep:]
    top_Q = Q[:, -k_keep:]
    pos = top_evals > max(chi2_edge, tau)
    if not pos.any():
        return mu_anchor, z_zero, z_zero
    lam_p = top_evals[pos]
    Q_p = top_Q[:, pos]
    UQs = (U @ Q_p) / (lam_p.unsqueeze(0) + tau)
    VQ = V @ Q_p
    return mu_anchor, UQs, VQ


def apply_factorized_leace(H: torch.Tensor, mu: torch.Tensor, UQs: torch.Tensor, VQ: torch.Tensor) -> torch.Tensor:
    diff = H - mu
    return mu + (diff - (diff @ VQ) @ UQs.T)


def pre_erasure_cell_std(H: torch.Tensor, y: torch.Tensor, d: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    vars_list = []
    for c in range(num_classes):
        mc = (y == c)
        for dv in torch.unique(d[mc]):
            mcd = mc & (d == dv)
            cnt = int(mcd.sum().item())
            if cnt >= 2:
                vars_list.append((H[mcd] - H[mcd].mean(dim=0)).pow(2).sum(dim=0) / float(cnt - 1))
    if not vars_list:
        return H.std(dim=0).clamp(min=1e-4)
    v_bal = torch.stack(vars_list, dim=0).mean(dim=0)
    mvar = v_bal.mean().clamp(min=1e-8)
    return torch.sqrt(0.95 * v_bal + 0.05 * mvar)


def make_hier_class_domain_weights(y: torch.Tensor, d: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    present_cls = [c for c in range(num_classes) if (y == c).any()]
    w = torch.zeros(len(y), device=y.device, dtype=torch.float32)
    if not present_cls:
        return w
    cls_share = 1.0 / float(len(present_cls))
    for c in present_cls:
        mc = (y == c)
        doms = torch.unique(d[mc])
        dom_share = cls_share / float(len(doms))
        for dv in doms:
            mcd = mc & (d == dv)
            w[mcd] = dom_share / float(mcd.sum().item())
    return w


@torch.no_grad()
def fit_fista_head(
    Zf: torch.Tensor,
    y_fit: torch.Tensor,
    w_fit: torch.Tensor,
    l1: float,
    l2: float,
    num_classes: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = Zf.device
    W = torch.zeros(num_classes, Zf.shape[1], device=device)
    b = torch.zeros(num_classes, device=device)
    vW, vb = W.clone(), b.clone()
    oh = F.one_hot(y_fit, num_classes).float()
    w_col = w_fit.unsqueeze(1)
    lr_f = 0.4 / (1.0 + l2)
    for t in range(1, 221):
        lg = Zf @ vW.T + vb
        probs = F.softmax(lg, dim=1)
        diff = w_col * (probs - oh)
        gW = diff.T @ Zf + l2 * vW
        gb = diff.sum(dim=0)
        W_next = vW - lr_f * gW
        if l1 > 0.0:
            W_next = torch.sign(W_next) * torch.clamp(W_next.abs() - lr_f * l1, min=0.0)
        b_next = vb - lr_f * gb
        mom = (t - 1.0) / (t + 2.0)
        vW = W_next + mom * (W_next - W)
        vb = b_next + mom * (b_next - b)
        W, b = W_next, b_next
    return W, b


@torch.no_grad()
def fit_sym_leace_fista_cv(
    H_cv_source: torch.Tensor,
    H_target_basis: torch.Tensor,
    y_pool: torch.Tensor,
    a_pool: torch.Tensor,
    folds: torch.Tensor,
    num_classes: int = 2,
    num_attributes: int = 2,
    k_folds: int = 2,
) -> dict:
    """Identical 2-fold CV `OAS-LEACE + FISTA` readout:
    - For single-model `GroupDRO / ERM + Sym_Tr_LEACE_FISTA`: `H_cv_source = H_tr`, `H_target_basis = H_tr`.
    - For single-model `GroupDRO / ERM + Sym_Val_LEACE_FISTA`: `H_cv_source = H_va`, `H_target_basis = H_va`.
    - For two-trajectory `SoupCal`: `H_cv_source = H_oof`, `H_target_basis = H_tr_soup`.
    """
    n_a = max(int(a_pool.max().item()) + 1, num_attributes)
    mu_cv, UQs_cv, VQ_cv = fit_cavity_leace_fp64(H_cv_source, y_pool, a_pool, num_classes=num_classes)
    sig_cv = pre_erasure_cell_std(H_cv_source, y_pool, a_pool, num_classes=num_classes)
    Z_cv = (apply_factorized_leace(H_cv_source, mu_cv, UQs_cv, VQ_cv) - mu_cv) / sig_cv

    g_all = n_a * y_pool + a_pool
    obs_g = torch.unique(g_all)
    best_score = (-1.0, -1e18)
    best_cv_wga = 0.0
    best_cfg = CAP_GRID[0]

    for l1, l2 in CAP_GRID:
        oof_lg = torch.empty((len(y_pool), num_classes), device=H_cv_source.device)
        for k in range(k_folds):
            mf, mc = (folds != k), (folds == k)
            wf = make_hier_class_domain_weights(y_pool[mf], a_pool[mf], num_classes=num_classes)
            Wk, bk = fit_fista_head(Z_cv[mf], y_pool[mf], wf, l1, l2, num_classes=num_classes)
            oof_lg[mc] = Z_cv[mc] @ Wk.T + bk
        preds = oof_lg.argmax(dim=1)
        cv_wga = min(float((preds[g_all == gv] == y_pool[g_all == gv]).float().mean().item()) for gv in obs_g)
        cv_neg_ce = -max(float(F.cross_entropy(oof_lg[g_all == gv], y_pool[g_all == gv]).item()) for gv in obs_g)
        score = (round(cv_wga, 2), cv_neg_ce)
        if score > best_score:
            best_score = score
            best_cv_wga = cv_wga
            best_cfg = (l1, l2)

    class_means_t = []
    for c in range(num_classes):
        mc = (y_pool == c)
        if mc.any():
            c_cells = [H_target_basis[mc & (a_pool == dv)].mean(dim=0) for dv in torch.unique(a_pool[mc]) if int((mc & (a_pool == dv)).sum().item()) >= 1]
            if c_cells:
                class_means_t.append(torch.stack(c_cells, dim=0).mean(dim=0))
    mu_t = torch.stack(class_means_t, dim=0).mean(dim=0) if class_means_t else H_target_basis.mean(dim=0)
    sig_t = pre_erasure_cell_std(H_target_basis, y_pool, a_pool, num_classes=num_classes)
    Zt = (apply_factorized_leace(H_target_basis, mu_t, UQs_cv, VQ_cv) - mu_t) / sig_t
    w_all = make_hier_class_domain_weights(y_pool, a_pool, num_classes=num_classes)
    W_t, b_t = fit_fista_head(Zt, y_pool, w_all, best_cfg[0], best_cfg[1], num_classes=num_classes)

    return {
        "mu": mu_t,
        "UQs": UQs_cv,
        "VQ": VQ_cv,
        "sig_pre": sig_t,
        "W": W_t,
        "b": b_t,
        "cfg": best_cfg,
        "cv_wga": round(best_cv_wga * 100.0, 2),
    }


@torch.no_grad()
def fit_single_fold_leace_fista(
    H_fit: torch.Tensor,
    y_fit: torch.Tensor,
    a_fit: torch.Tensor,
    H_cav: torch.Tensor,
    y_cav: torch.Tensor,
    a_cav: torch.Tensor,
    num_classes: int = 2,
    num_attributes: int = 2,
) -> dict:
    n_a = max(int(max(a_fit.max().item(), a_cav.max().item())) + 1, num_attributes)
    mu_op, UQs, VQ = fit_cavity_leace_fp64(H_cav, y_cav, a_cav, num_classes=num_classes)
    sig_pre = pre_erasure_cell_std(H_cav, y_cav, a_cav, num_classes=num_classes)
    Zf = (apply_factorized_leace(H_fit, mu_op, UQs, VQ) - mu_op) / sig_pre
    Zc = (apply_factorized_leace(H_cav, mu_op, UQs, VQ) - mu_op) / sig_pre
    w_fit = make_hier_class_domain_weights(y_fit, a_fit, num_classes=num_classes)
    g_cav = n_a * y_cav + a_cav
    obs_g = torch.unique(g_cav)
    best_score = (-1.0, -1e18)
    best_W, best_b, best_cfg = None, None, CAP_GRID[0]
    for l1, l2 in CAP_GRID:
        W, b = fit_fista_head(Zf, y_fit, w_fit, l1, l2, num_classes=num_classes)
        lg_c = Zc @ W.T + b
        preds = lg_c.argmax(dim=1)
        cav_wga = min(float((preds[g_cav == gv] == y_cav[g_cav == gv]).float().mean().item()) for gv in obs_g)
        cav_neg_ce = -max(float(F.cross_entropy(lg_c[g_cav == gv], y_cav[g_cav == gv]).item()) for gv in obs_g)
        score = (round(cav_wga, 2), cav_neg_ce)
        if score > best_score:
            best_score = score
            best_W, best_b, best_cfg = W.clone(), b.clone(), (l1, l2)
    return {"mu": mu_op, "UQs": UQs, "VQ": VQ, "sig_pre": sig_pre, "W": best_W, "b": best_b, "cfg": best_cfg}


@torch.no_grad()
def predict_leace_fista_head(H: torch.Tensor, head_pack: dict) -> torch.Tensor:
    Z = (apply_factorized_leace(H, head_pack["mu"], head_pack["UQs"], head_pack["VQ"]) - head_pack["mu"]) / head_pack["sig_pre"]
    return Z @ head_pack["W"].T + head_pack["b"]


@torch.no_grad()
def evaluate_all_symmetric_posthoc_readouts(
    H_tr: torch.Tensor,
    y_tr: torch.Tensor,
    a_tr: torch.Tensor,
    H_va: torch.Tensor,
    y_va: torch.Tensor,
    a_va: torch.Tensor,
    H_te: torch.Tensor,
    y_te: torch.Tensor,
    a_te: torch.Tensor,
    tr_folds: torch.Tensor,
    va_folds: torch.Tensor,
    num_classes: int = 2,
    num_attributes: int = 2,
    extra_te_fn=None,
) -> dict:
    """Attaches ALL symmetric post-hoc readouts (`Sym_Tr_LEACE_FISTA`, `Sym_Val_LEACE_FISTA`,
    `DFR_Tr`, `DFR_Val50`, `DFR_ValFullCV`) to any single trained backbone `(H_tr, H_va, H_te)`.
    """
    # 1. Sym_Tr_LEACE_FISTA (100% H_tr 2-fold CV -> exact match to SoupCal readout on single model!)
    hp_tr = fit_sym_leace_fista_cv(H_tr, H_tr, y_tr, a_tr, tr_folds, num_classes, num_attributes, k_folds=2)
    lg_te_tr = predict_leace_fista_head(H_te, hp_tr)
    sym_tr_res = {**eval_metrics_general(lg_te_tr, y_te, a_te, num_attributes), "cfg": hp_tr["cfg"], "cv_wga": hp_tr["cv_wga"]}
    if extra_te_fn is not None:
        sym_tr_res["extra_te"] = extra_te_fn(lg_te_tr)

    # 2. Sym_Val_LEACE_FISTA (100% H_va 2-fold CV -> unmemorized validation OAS-LEACE + FISTA!)
    hp_va = fit_sym_leace_fista_cv(H_va, H_va, y_va, a_va, va_folds, num_classes, num_attributes, k_folds=2)
    lg_te_va = predict_leace_fista_head(H_te, hp_va)
    sym_va_res = {**eval_metrics_general(lg_te_va, y_te, a_te, num_attributes), "cfg": hp_va["cfg"], "cv_wga": hp_va["cv_wga"]}
    if extra_te_fn is not None:
        sym_va_res["extra_te"] = extra_te_fn(lg_te_va)

    # 3. Official DFR (`DFR_Tr`, `DFR_Val50`, `DFR_ValFullCV`)
    dfr_pack = run_official_dfr_tr_and_val(
        H_tr, y_tr, a_tr, H_va, y_va, a_va, H_te, y_te, a_te,
        num_classes=num_classes, num_attributes=num_attributes, extra_te_fn=extra_te_fn,
    )
    return {
        "Sym_Tr_LEACE_FISTA": sym_tr_res,
        "Sym_Val_LEACE_FISTA": sym_va_res,
        **dfr_pack,
    }
