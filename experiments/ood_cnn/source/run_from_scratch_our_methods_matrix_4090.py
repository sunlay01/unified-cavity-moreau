"""Unified From-Scratch (`pretrained=False`) Evaluation of Derived Cavity-DRO & Cross-Cavity Pre-Cone Unfolding
Inside the Exact `Backbone Training x 11 Classifier-Head Refitters` Matrix (`run_from_scratch_our_methods_matrix_4090.py`).

Evaluates both already-derived zero-switch algorithms side-by-side under 100% parity (exact same seeds, data splits,
`XRM Phase-1` inferred `(a_hat_tr, a_hat_va)`, optimizer/LR schedules, `1.000x` backward-image budget, `1x` single-model
inference, and all 11 classifier-head refitters under strict 4-Group WGA):

  1. Trajectory-Decoupled Cross-Cavity Anti-Memorization (`Cavity-DRO`, `run_cavity_dro_vision_core_4090.py`):
     - `XRM_TwinSplit_NoCavity_SF` & `_Soup` `(✗, ✗)` (`lambda_cav = 0.0` ablation)
     - `XRM_CavityDRO_BatchMean_SF` & `_Soup` `(✗, ✗)` (`lambda_cav = 1.0`, verbatim batch-mean `excess_self_memorization_loss`)
     - `XRM_CavityDRO_GrpConsistent_SF` & `_Soup` `(✗, ✗)` (`lambda_cav = 1.0`, group-consistent DRO inner risk eliminating `1/|B|` majority dilution)
     - `Oracle_CavityDRO_GrpConsistent_SF` & `_Soup` `(✓, ✓)` (`lambda_cav = 1.0`, symmetric oracle reference matching `Oracle_GroupDRO_E2E`)

  2. Cross-Cavity Pre-Cone Unfolding (`Cross-Cavity Pre-Cone`, `verify_zeropatch_5fold_convnet_4090.py` & `run_cnn_cone_theory_4090.py`):
     - `XRM_5Fold_InputPreCone` `(✗, ✗)` & `Oracle_5Fold_InputPreCone` `(✓, ✓)`:
       5-fold cross-cavity input-channel oblique LEACE (`chi2` null-edge gated) + per-sample RMS norm + uniform-batch DRO (`1.000x` compute).
     - `XRM_CavityPreCone_SpatialM2` `(✗, ✗)` & `Oracle_CavityPreCone_SpatialM2` `(✓, ✓)`:
       0-step closed-form row-wise `chi2`-gated spatial pre-cone LEACE cascade (`stage 2 -> stage 3`) fitted strictly on
       `Cavity-DRO`'s unmemorized training cavity `F_0` (`folds == 0`) with cell-balanced spatial fixed points + BN recalibration.
     - `XRM_CavityPreCone_SpatialM5_Rank8` `(✗, ✗)` & `Oracle_CavityPreCone_SpatialM5_Rank8` `(✓, ✓)`:
       150-step frozen-backbone Rank-8 spatial pre-cone adapter (`PreConeLowRankSpatialAdapter(rank=8)`) before `stage 3` ReLU,
       trained strictly on unmemorized training cavity `F_0` (`folds == 0`, zero validation data used!).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOCAL_XRM = Path(__file__).resolve().parent
LOCAL_CM = LOCAL_XRM.parent / "experiments/cifarmnist_4090"
if str(LOCAL_XRM) not in sys.path:
    sys.path.insert(0, str(LOCAL_XRM))
if LOCAL_CM.exists() and str(LOCAL_CM) not in sys.path:
    sys.path.insert(0, str(LOCAL_CM))

from run_from_scratch_erm_head_probe_4090 import (
    CIFAR_CT_NPZ,
    MNIST_NPZ,
    OUT_DIR,
    build_backbone,
    build_cmnist_regime,
    build_dominoes_regime,
    extract_features_and_logits,
    save_json_atomic,
    set_all_seeds,
)
from run_from_scratch_external_baselines_matrix_4090 import (
    augment_dominoes_bottom,
    evaluate_single_backbone_all_heads,
    run_official_xrm_phase1_twin_flips,
)
from symmetric_readout_lib import (
    assign_stratified_kfolds,
    eval_metrics_general,
)


# ==============================================================================
# 1. Core Operators: Log-Odds Margin, CPU-FP64 Chi2-Gated Cavity LEACE & BN Sync
# ==============================================================================


def log_odds_half_margin(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Universal multi-class half log-odds margin `0.5 * (z_y - logsumexp_{c != y} z_c)`."""
    bsz, n_cls = logits.shape
    idx = torch.arange(bsz, device=logits.device)
    zy = logits[idx, y]
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask[idx, y] = False
    other = logits.masked_select(mask).view(bsz, n_cls - 1)
    return 0.5 * (zy - torch.logsumexp(other, dim=1))


def sample_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-parameter per-sample scalar RMS normalization (`verify_zeropatch_5fold_convnet_4090.py`)."""
    dims = tuple(range(1, x.ndim))
    rms = torch.sqrt(x.pow(2).mean(dim=dims, keepdim=True) + eps)
    return x / rms


@torch.no_grad()
def recalibrate_bn_running_stats(model: nn.Module, x_data: torch.Tensor, batch_size: int = 256) -> None:
    """Recomputes BatchNorm2d `running_mean / running_var` over unlabeled `x_data` (`no_grad`, 0 labels used)."""
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bn_layers:
        model.eval()
        return
    saved_mom = [m.momentum for m in bn_layers]
    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average for exact population mean/var
    model.train()
    for i in range(0, len(x_data), batch_size):
        _ = model(x_data[i : i + batch_size])
    for m, mom in zip(bn_layers, saved_mom):
        m.momentum = mom
    model.eval()


@torch.no_grad()
def fit_cavity_leace_fp64(
    Z_vec: torch.Tensor,
    y: torch.Tensor,
    d: torch.Tensor,
    num_classes: int = 2,
    oas_min_alpha: float = 0.05,
    tau: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU-FP64 Woodbury + `eigh` Within-Class Oblique LEACE with Chi-Square Null-Edge Gate
    (`run_cavity_dro_vision_core_4090.py:L241-L337`). Never zero-fills missing `(y, d)` cells.
    """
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

    if C == 1:
        return mu_anchor, z_zero, z_zero

    if Zc.shape[0] < C:
        K_gpu = Zc @ Zc.T
        tr_Sw = torch.sum(Zc * Zc) / float(n_cells_obs)
        if float(tr_Sw.item()) <= 1e-12:
            return mu_anchor, z_zero, z_zero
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
        if float(tr_Sw.item()) <= 1e-12:
            return mu_anchor, z_zero, z_zero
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


def make_dense_channel_projector(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    d_tr: torch.Tensor,
    num_classes: int = 2,
) -> tuple[torch.Tensor, bool]:
    """Computes `C x C` spatial-pooled channel oblique LEACE matrix `P_tau` (`verify_identifiable_operator_colormnist_4090.py`)."""
    z_pool = x_tr.mean(dim=(2, 3)) if x_tr.ndim == 4 else x_tr
    C = z_pool.shape[1]
    _, UQs, VQ = fit_cavity_leace_fp64(z_pool, y_tr, d_tr, num_classes=num_classes)
    active = bool(UQs.abs().sum().item() > 0.0)
    if not active:
        return torch.eye(C, device=x_tr.device, dtype=x_tr.dtype), False
    P_tau = torch.eye(C, device=x_tr.device, dtype=x_tr.dtype) - UQs @ VQ.T
    return P_tau, True


# ==============================================================================
# 2. Method Family A: Trajectory-Decoupled Cross-Cavity DRO (`Cavity-DRO`)
# ==============================================================================


class FoldRandomSampler:
    """Uniform random batch sampler strictly confined to a single fold `pool_idx`."""

    def __init__(self, pool_idx: torch.Tensor, bs: int):
        self.pool = pool_idx
        self.n = len(pool_idx)
        self.bs = bs
        self.device = pool_idx.device
        self.perm = torch.randperm(self.n, device=self.device)
        self.ptr = 0

    def next_idx(self) -> torch.Tensor:
        if self.ptr + self.bs > self.n:
            self.perm = torch.randperm(self.n, device=self.device)
            self.ptr = 0
        if self.n < self.bs:
            rel = torch.randint(0, self.n, (self.bs,), device=self.device)
            return self.pool[rel]
        out = self.pool[self.perm[self.ptr : self.ptr + self.bs]]
        self.ptr += self.bs
        return out


def _make_scratch_opt_and_sched(model: nn.Module, arch: str, img_w: int, n_steps: int, bs_scale: float = 1.0):
    """100% identical optimizer & LR schedule to `train_groupdro_e2e_from_scratch` (with linear batch-size scaling for SGD)."""
    if arch == "ConvNet4":
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        return opt, None
    lr0 = (0.05 if img_w <= 28 else 0.10) * bs_scale
    wd = 1e-4 if img_w <= 28 else 5e-4
    opt = torch.optim.SGD(model.parameters(), lr=lr0, momentum=0.9, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    return opt, sched


@torch.no_grad()
def _build_soup_backbone(
    arch: str,
    sd0: dict[str, torch.Tensor],
    sd1: dict[str, torch.Tensor],
    x_tr: torch.Tensor,
    device: torch.device,
) -> nn.Module:
    soup = build_backbone(arch, device)
    sd_soup = {}
    for k in sd0:
        v0, v1 = sd0[k].to(device), sd1[k].to(device)
        sd_soup[k] = (0.5 * (v0.float() + v1.float())).to(v0.dtype) if v0.is_floating_point() else v0
    soup.load_state_dict(sd_soup)
    recalibrate_bn_running_stats(soup, x_tr)
    return soup


def train_cavity_dro_from_scratch(
    arch: str,
    pack: dict,
    a_group_tr: torch.Tensor,
    a_group_va: torch.Tensor,
    n_steps: int,
    eval_every: int,
    seed: int,
    use_cifar_aug: bool,
    lambda_cav: float = 1.0,
    penalty_mode: str = "group_consistent",
    eta_dro: float = 0.01,
) -> dict:
    """Exact `1.000x` backward-budget (`64 + 64 = 128` imgs/step) From-Scratch Trajectory-Decoupled `Cavity-DRO`.
    - `net0` ONLY ever backpropagates (and warms up BN) on `F_1` (`folds == 1`), so `F_0` is a 100% zero-leakage true cavity.
    - `net1` ONLY ever backpropagates (and warms up BN) on `F_0` (`folds == 0`), so `F_1` is a 100% zero-leakage true cavity.
    - Selects `best_val` strictly by `1x` single-model `(y_va, a_group_va)` WGA (zero `2x` ensemble selection leak!).
    """
    assert penalty_mode in ("batch_mean", "group_consistent")
    set_all_seeds(seed)
    x_tr, y_tr, _ = pack["tr"]
    x_va, y_va, _ = pack["va"]
    device = x_tr.device
    bs_fold = 64  # 64 + 64 = 128 exact 1.000x parity with single-model bs=128

    folds = assign_stratified_kfolds(y_tr, a_group_tr, k_folds=2, num_attributes=2)
    idx_f0 = torch.where(folds == 0)[0]
    idx_f1 = torch.where(folds == 1)[0]

    # Shared initial point theta_init (backbone + fc) so both branches start in identical coordinate basis
    net0 = build_backbone(arch, device)
    net1 = build_backbone(arch, device)
    net1.load_state_dict(net0.state_dict(), strict=True)
    nets = [net0, net1]
    bn_lists = [[m for m in net.modules() if isinstance(m, nn.BatchNorm2d)] for net in nets]

    opts, scheds = [], []
    for net in nets:
        op, sc = _make_scratch_opt_and_sched(net, arch, x_tr.shape[-1], n_steps, bs_scale=0.5)
        opts.append(op)
        scheds.append(sc)

    fold_samplers = [FoldRandomSampler(idx_f0, bs_fold), FoldRandomSampler(idx_f1, bs_fold)]
    q_dros = [torch.ones(4, device=device, dtype=torch.float32) / 4.0 for _ in range(2)]

    best_sf_sc = (-1.0, -1.0)
    best_sf_step = 0
    best_sd0_sf = {k: v.detach().clone() for k, v in net0.state_dict().items()}

    best_soup_sc = (-1.0, -1.0)
    best_soup_step = 0
    best_sds_soup = [{k: v.detach().clone() for k, v in net.state_dict().items()} for net in nets]

    last_mem_gap_t = torch.zeros((), device=device)

    for step in range(1, n_steps + 1):
        b_idx = [fold_samplers[0].next_idx(), fold_samplers[1].next_idx()]
        xb_clean = [x_tr[b_idx[0]], x_tr[b_idx[1]]]
        xb_aug = [
            augment_dominoes_bottom(xb_clean[0], use_cifar_aug),
            augment_dominoes_bottom(xb_clean[1], use_cifar_aug),
        ]
        yb_f = [y_tr[b_idx[0]], y_tr[b_idx[1]]]
        ab_f = [a_group_tr[b_idx[0]], a_group_tr[b_idx[1]]]

        # Step A: Evaluate unseen cavity margin & update dual `q_dros` strictly on unseen cavity fold (`no_grad`).
        # Uses stateless batch-BN (`momentum=0.0`, 0% running-stat mutation!) so `m_cav` & `m_in` share exact BN metric!
        m_cav_fold: list[torch.Tensor] = [torch.empty(0), torch.empty(0)]
        with torch.no_grad():
            for k in (0, 1):
                bns_k = bn_lists[k]
                saved_mom = [m.momentum for m in bns_k]
                for m in bns_k:
                    m.momentum = 0.0
                nets[k].train()
                lg_c = nets[k](xb_aug[k])  # `xb_aug[k]` is from fold `k`, NEVER seen by `nets[k]`!
                for m, mom in zip(bns_k, saved_mom):
                    m.momentum = mom
                    if m.num_batches_tracked is not None:
                        m.num_batches_tracked.sub_(1)
                m_cav_fold[k] = log_odds_half_margin(lg_c, yb_f[k])
                ls_c = F.cross_entropy(lg_c, yb_f[k], reduction="none")
                gc_oh = F.one_hot(2 * yb_f[k] + ab_f[k], num_classes=4).float()  # [B, 4]
                cnt_c = gc_oh.sum(dim=0)
                present_c = (cnt_c > 0.5)
                mean_ls_c = (ls_c.unsqueeze(1) * gc_oh).sum(dim=0) / cnt_c.clamp(min=1.0)
                upd = torch.where(present_c, torch.clamp(eta_dro * mean_ls_c, max=10.0).exp(), torch.ones_like(mean_ls_c))
                q_dros[k] = q_dros[k] * upd
                q_dros[k] = q_dros[k] / q_dros[k].sum()

        # Step B: Synchronous gradient step on learning fold `other = 1 - k` (zero `.item()` CPU-GPU syncs!)
        gap_acc_t = torch.zeros((), device=device)
        for k in (0, 1):
            other = 1 - k
            nets[k].train()
            lg_in = nets[k](xb_aug[other])
            ce_in = F.cross_entropy(lg_in, yb_f[other], reduction="none")
            m_in = log_odds_half_margin(lg_in, yb_f[other])
            m_ceil = torch.clamp(m_cav_fold[other].detach(), min=0.0)
            ex = F.relu(m_in - m_ceil)
            excess_sq = F.smooth_l1_loss(ex, torch.zeros_like(ex), reduction="none", beta=1.0)
            gap_acc_t = gap_acc_t + 0.5 * (m_in.detach() - m_cav_fold[other].detach()).mean()

            gf_oh = F.one_hot(2 * yb_f[other] + ab_f[other], num_classes=4).float()  # [B, 4]
            cnt_f = gf_oh.sum(dim=0)
            present_f = (cnt_f > 0.5).float()
            if lambda_cav > 0.0 and penalty_mode == "group_consistent":
                per_sample = ce_in + lambda_cav * excess_sq
                grp_means = (per_sample.unsqueeze(1) * gf_oh).sum(dim=0) / cnt_f.clamp(min=1.0)
                loss = (q_dros[k] * grp_means * present_f).sum()
            else:
                grp_means = (ce_in.unsqueeze(1) * gf_oh).sum(dim=0) / cnt_f.clamp(min=1.0)
                dro_loss = (q_dros[k] * grp_means * present_f).sum()
                loss = dro_loss + (lambda_cav * excess_sq.mean() if lambda_cav > 0.0 else 0.0)

            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            opts[k].step()
            if scheds[k] is not None:
                scheds[k].step()
        last_mem_gap_t = gap_acc_t

        if step % eval_every == 0 or step == n_steps:
            # 1) Pure 1x Single-Fold (`net0`) validation selection
            _, lg_va0 = extract_features_and_logits(net0, x_va)
            mv0 = eval_metrics_general(lg_va0, y_va, a_group_va, num_attributes=2)
            sc0 = (mv0["wga_raw"], mv0["avg_raw"])
            if sc0 >= best_sf_sc:
                best_sf_sc = sc0
                best_sf_step = step
                best_sd0_sf = {k: v.detach().clone() for k, v in net0.state_dict().items()}

            # 2) Pure 1x BN-recalibrated Weight-Soup validation selection
            cur_sd0 = {k: v.detach().clone() for k, v in net0.state_dict().items()}
            cur_sd1 = {k: v.detach().clone() for k, v in net1.state_dict().items()}
            soup_tmp = _build_soup_backbone(arch, cur_sd0, cur_sd1, x_tr[:1024], device)
            _, lg_vas = extract_features_and_logits(soup_tmp, x_va)
            mvs = eval_metrics_general(lg_vas, y_va, a_group_va, num_attributes=2)
            scs = (mvs["wga_raw"], mvs["avg_raw"])
            if scs >= best_soup_sc:
                best_soup_sc = scs
                best_soup_step = step
                best_sds_soup = [cur_sd0, cur_sd1]
            del soup_tmp

    # Build final & best-val 1x single models
    fin_sd0 = {k: v.detach().clone() for k, v in net0.state_dict().items()}
    fin_sd1 = {k: v.detach().clone() for k, v in net1.state_dict().items()}

    sf_fin = build_backbone(arch, device)
    sf_fin.load_state_dict(fin_sd0)
    sf_bst = build_backbone(arch, device)
    sf_bst.load_state_dict(best_sd0_sf)

    soup_fin = _build_soup_backbone(arch, fin_sd0, fin_sd1, x_tr, device)
    soup_bst = _build_soup_backbone(arch, best_sds_soup[0], best_sds_soup[1], x_tr, device)

    vec0 = torch.cat([v.float().flatten() for v in fin_sd0.values() if v.is_floating_point()])
    vec1 = torch.cat([v.float().flatten() for v in fin_sd1.values() if v.is_floating_point()])
    w_cos = round(float(F.cosine_similarity(vec0.unsqueeze(0), vec1.unsqueeze(0)).item()), 5)
    del vec0, vec1

    _, lg_tr_sf = extract_features_and_logits(sf_fin, x_tr)
    tr_acc_sf = round(float((lg_tr_sf.argmax(dim=1) == y_tr).float().mean().item()) * 100.0, 2)

    return {
        "folds": folds,
        "sf_final": sf_fin,
        "sf_best": sf_bst,
        "soup_final": soup_fin,
        "soup_best": soup_bst,
        "info": {
            "lambda_cav": lambda_cav,
            "penalty_mode": penalty_mode,
            "best_sf_step": best_sf_step,
            "best_sf_val_wga": round(best_sf_sc[0] * 100.0, 2),
            "best_soup_step": best_soup_step,
            "best_soup_val_wga": round(best_soup_sc[0] * 100.0, 2),
            "final_weight_cos": w_cos,
            "final_batch_mem_gap": round(float(last_mem_gap_t.item()), 4),
            "final_train_acc_sf": tr_acc_sf,
        },
    }


# ==============================================================================
# 3. Method Family B1: 5-Fold Cross-Cavity Input-Channel Pre-Cone + DRO
#    (`verify_zeropatch_5fold_convnet_4090.py`)
# ==============================================================================


class InputPreConeWrappedBackbone(nn.Module):
    """Wraps a standard backbone with fixed `C x C` pre-cone channel oblique projector `P_all` + `sample_rms_norm`."""

    def __init__(self, base_model: nn.Module, P_all: torch.Tensor):
        super().__init__()
        self.base_model = base_model
        self.register_buffer("P_all", P_all.detach().clone())

    @property
    def fc(self) -> nn.Linear:
        return self.base_model.fc

    def _preproject(self, x: torch.Tensor) -> torch.Tensor:
        return sample_rms_norm(torch.einsum("dc,bchw->bdhw", self.P_all, x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model.encode(self._preproject(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.encode(x))


def train_5fold_input_precone_dro(
    arch: str,
    pack: dict,
    a_group_tr: torch.Tensor,
    a_group_va: torch.Tensor,
    n_steps: int,
    eval_every: int,
    seed: int,
    use_cifar_aug: bool,
    eta_dro: float = 0.01,
) -> tuple[nn.Module, nn.Module, dict]:
    """Exact `ZeroPatch_5Fold_PreCone_GDRO` (`verify_zeropatch_5fold_convnet_4090.py:L105-L185`)
    evaluated cleanly across any CNN/ResNet architecture (`1.000x` single-model compute).
    """
    set_all_seeds(seed)
    x_tr, y_tr, _ = pack["tr"]
    x_va, y_va, _ = pack["va"]
    device = x_tr.device
    n = len(y_tr)
    bs = 128

    folds5 = assign_stratified_kfolds(y_tr, a_group_tr, k_folds=5, num_attributes=2)
    x_oof = torch.empty_like(x_tr)
    active_folds = 0
    for kf in range(5):
        m_other, m_cur = (folds5 != kf), (folds5 == kf)
        P_k, act_k = make_dense_channel_projector(x_tr[m_other], y_tr[m_other], a_group_tr[m_other], num_classes=2)
        if act_k:
            active_folds += 1
        x_oof[m_cur] = sample_rms_norm(torch.einsum("dc,bchw->bdhw", P_k, x_tr[m_cur]))
    P_all, act_all = make_dense_channel_projector(x_tr, y_tr, a_group_tr, num_classes=2)
    x_va_proj = sample_rms_norm(torch.einsum("dc,bchw->bdhw", P_all, x_va))

    set_all_seeds(seed)
    base_net = build_backbone(arch, device)
    best_base = build_backbone(arch, device)
    opt, sched = _make_scratch_opt_and_sched(base_net, arch, x_tr.shape[-1], n_steps)

    q = torch.ones(4, device=device, dtype=torch.float32) / 4.0
    perm = torch.randperm(n, device=device)
    ptr = 0
    best_va_sc = (-1.0, -1.0)
    best_step = 0
    best_sd = {k: v.detach().clone() for k, v in base_net.state_dict().items()}

    for step in range(1, n_steps + 1):
        base_net.train()
        if ptr + bs > n:
            perm = torch.randperm(n, device=device)
            ptr = 0
        idx = perm[ptr : ptr + bs]
        ptr += bs

        xb = augment_dominoes_bottom(x_oof[idx], use_cifar_aug)
        yb = y_tr[idx]
        ab = a_group_tr[idx]
        g = 2 * yb + ab

        losses = F.cross_entropy(base_net(xb), yb, reduction="none")
        gl = torch.zeros(4, device=device, dtype=torch.float32)
        for gi in torch.unique(g):
            ii = int(gi.item())
            gl[ii] = losses[g == gi].mean()
            q[ii] = q[ii] * math.exp(min(10.0, eta_dro * float(gl[ii].detach().item())))
        q = q / q.sum()
        loss = (q * gl).sum()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()

        if step % eval_every == 0 or step == n_steps:
            _, lg_va = extract_features_and_logits(base_net, x_va_proj)
            mv = eval_metrics_general(lg_va, y_va, a_group_va, num_attributes=2)
            sc = (mv["wga_raw"], mv["avg_raw"])
            if sc >= best_va_sc:
                best_va_sc = sc
                best_step = step
                best_sd = {k: v.detach().clone() for k, v in base_net.state_dict().items()}

    best_base.load_state_dict(best_sd)
    fin_wrapped = InputPreConeWrappedBackbone(base_net, P_all).to(device)
    bst_wrapped = InputPreConeWrappedBackbone(best_base, P_all).to(device)
    _, lg_tr_fin = extract_features_and_logits(fin_wrapped, x_tr)
    tr_acc = round(float((lg_tr_fin.argmax(dim=1) == y_tr).float().mean().item()) * 100.0, 2)
    return fin_wrapped, bst_wrapped, {
        "best_val_step": best_step,
        "best_val_wga": round(best_va_sc[0] * 100.0, 2),
        "active_folds": active_folds,
        "active_full_op": act_all,
        "final_train_acc": tr_acc,
    }


# ==============================================================================
# 4. Method Family B2: True-Cavity Spatial Pre-Cone Unfolding (`M2` & `M5` on `F_0`)
#    (`run_cnn_cone_theory_4090.py` & `run_cnn_cone_theory_resnet50_4090.py`)
# ==============================================================================


class PreConeLowRankSpatialAdapter(nn.Module):
    """Exact `PreConeLowRankSpatialAdapter` (`run_cnn_cone_theory_4090.py:L284-L296`)."""

    def __init__(self, channels: int, height: int, rank: int = 8):
        super().__init__()
        r_eff = min(rank, max(1, channels // 2))
        self.down = nn.Conv2d(channels, r_eff, kernel_size=1, bias=False)
        self.up = nn.Conv2d(r_eff, channels, kernel_size=1, bias=False)
        self.row_gate = nn.Parameter(torch.ones(1, 1, height, 1))
        nn.init.orthogonal_(self.down.weight)
        nn.init.zeros_(self.up.weight)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return u + self.row_gate * self.up(self.down(u))


@torch.no_grad()
def forward_to_pre_stage_generic(model: nn.Module, arch: str, x: torch.Tensor, stage: int) -> torch.Tensor:
    """Computes pre-ReLU spatial tensor `u_stage` `[N, C, H, W]` at `stage in {2, 3}` for `ConvNet4 / ResNet18 / ResNet50`."""
    model.eval()
    outs = []
    for xb in x.split(256):
        if arch == "ConvNet4":
            h1 = model.bn0(F.relu(model.conv1(xb)))
            if stage == 2:
                outs.append(model.conv2(h1))
                continue
            h2 = model.bn1(F.relu(model.conv2(h1)))
            outs.append(model.conv3(h2))
        else:
            b = model.backbone
            s = b.maxpool(F.relu(b.bn1(b.conv1(xb)), inplace=False))
            s = b.layer1(s)
            if stage == 2:
                u2, _ = b.layer2[-1].forward_with_pre(b.layer2[:-1](s))
                outs.append(u2)
                continue
            s = b.layer2(s)
            u3, _ = b.layer3[-1].forward_with_pre(b.layer3[:-1](s))
            outs.append(u3)
    return torch.cat(outs, dim=0)


class ClosedFormRowPreConeStageOp(nn.Module):
    """Stores row-wise cell-balanced fixed points `mu_bal[r, w]` and factorized oblique projectors `(UQs_r, VQ_r)`."""

    def __init__(
        self,
        height: int,
        width: int,
        channels: int,
        active_rows: list[int],
        mu_rw: torch.Tensor,
        uqs_dict: dict[int, torch.Tensor],
        vq_dict: dict[int, torch.Tensor],
    ):
        super().__init__()
        self.height = height
        self.width = width
        self.channels = channels
        self.active_rows = sorted(active_rows)
        self.register_buffer("mu_rw", mu_rw)  # [C, H, W]
        self.uqs = nn.ParameterDict({str(r): nn.Parameter(uqs_dict[r], requires_grad=False) for r in self.active_rows})
        self.vq = nn.ParameterDict({str(r): nn.Parameter(vq_dict[r], requires_grad=False) for r in self.active_rows})

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        if not self.active_rows:
            return u
        out = u.clone()
        for r in self.active_rows:
            UQs_r = self.uqs[str(r)]  # [C, k]
            VQ_r = self.vq[str(r)]    # [C, k]
            mu_r = self.mu_rw[:, r, :]  # [C, W]
            # u[:, :, r, :] is [B, C, W] -> transpose to [B, W, C]
            diff = (u[:, :, r, :] - mu_r.unsqueeze(0)).permute(0, 2, 1)  # [B, W, C]
            proj = diff - (diff @ VQ_r) @ UQs_r.T
            out[:, :, r, :] = mu_r.unsqueeze(0) + proj.permute(0, 2, 1)
        return out


class SpatialPreConeBackboneWrapper(nn.Module):
    """Standard `1x` `nn.Module` applying pre-ReLU spatial unfolding `op2` (at stage 2) and/or `op3` (at stage 3)."""

    def __init__(self, base_model: nn.Module, arch: str, op2: nn.Module | None = None, op3: nn.Module | None = None):
        super().__init__()
        self.base_model = copy.deepcopy(base_model)
        self.arch = arch
        self.op2 = op2
        self.op3 = op3

    @property
    def fc(self) -> nn.Linear:
        return self.base_model.fc

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.arch == "ConvNet4":
            m = self.base_model
            h1 = m.bn0(F.relu(m.conv1(x)))
            u2 = m.conv2(h1)
            if self.op2 is not None:
                u2 = self.op2(u2)
            h2 = m.bn1(F.relu(u2))
            u3 = m.conv3(h2)
            if self.op3 is not None:
                u3 = self.op3(u3)
            h3 = m.bn2(F.relu(u3))
            return m.avgpool(m.bn3(F.relu(m.conv4(h3)))).flatten(1)

        b = self.base_model.backbone
        s = b.maxpool(F.relu(b.bn1(b.conv1(x)), inplace=False))
        s = b.layer1(s)
        if self.op2 is not None:
            u2, _ = b.layer2[-1].forward_with_pre(b.layer2[:-1](s))
            s = F.relu(self.op2(u2), inplace=False)
        else:
            s = b.layer2(s)
        if self.op3 is not None:
            u3, _ = b.layer3[-1].forward_with_pre(b.layer3[:-1](s))
            s = F.relu(self.op3(u3), inplace=False)
        else:
            s = b.layer3(s)
        s = b.layer4(s)
        return torch.flatten(b.avgpool(s), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.encode(x))


@torch.no_grad()
def _cell_balanced_spatial_mean(U_cav: torch.Tensor, y_cav: torch.Tensor, a_cav: torch.Tensor) -> torch.Tensor:
    """Computes cell-balanced spatial fixed point `mu_bal` `[C, H, W]` (Lorebook P2: prevents 99%-majority shift!)."""
    cells = []
    for c in (0, 1):
        mc = (y_cav == c)
        for dv in torch.unique(a_cav[mc]):
            mcd = mc & (a_cav == dv)
            if int(mcd.sum().item()) >= 1:
                cells.append(U_cav[mcd].mean(dim=0))
    if not cells:
        return U_cav.mean(dim=0)
    return torch.stack(cells, dim=0).mean(dim=0)


@torch.no_grad()
def _fit_one_stage_closed_form_row_op(
    U_cav: torch.Tensor,
    y_cav: torch.Tensor,
    a_cav: torch.Tensor,
) -> tuple[ClosedFormRowPreConeStageOp, list[int]]:
    _, C, H_sp, W_sp = U_cav.shape
    mu_rw = _cell_balanced_spatial_mean(U_cav, y_cav, a_cav)
    active_rows = []
    uqs_dict, vq_dict = {}, {}
    for r in range(H_sp):
        Ur_bar = U_cav[:, :, r, :].mean(dim=2)  # [N_cav, C]
        _, UQs_r, VQ_r = fit_cavity_leace_fp64(Ur_bar, y_cav, a_cav, num_classes=2)
        if bool(UQs_r.abs().sum().item() > 0.0):
            active_rows.append(r)
            uqs_dict[r] = UQs_r.detach().clone()
            vq_dict[r] = VQ_r.detach().clone()
    op = ClosedFormRowPreConeStageOp(H_sp, W_sp, C, active_rows, mu_rw, uqs_dict, vq_dict).to(U_cav.device)
    return op, active_rows


@torch.no_grad()
def build_cavity_precone_m2_cascade(
    frozen_sf_model: nn.Module,
    arch: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    a_group_tr: torch.Tensor,
    cav_mask: torch.Tensor,
) -> tuple[nn.Module, dict]:
    """0-Step Closed-Form Row-Wise Spatial Pre-Cone Cascade (`stage 2 -> stage 3`) fitted STRICTLY on
    `frozen_sf_model`'s unmemorized training cavity `cav_mask` (`folds == 0`, 0% val data used!).
    """
    x_cav = x_tr[cav_mask]
    y_cav = y_tr[cav_mask]
    a_cav = a_group_tr[cav_mask]

    H_cav_orig, _ = extract_features_and_logits(frozen_sf_model, x_cav)

    # Stage 2 fit on unmemorized cavity
    U2_cav = forward_to_pre_stage_generic(frozen_sf_model, arch, x_cav, stage=2)
    op2, rows2 = _fit_one_stage_closed_form_row_op(U2_cav, y_cav, a_cav)
    del U2_cav

    # Propagate stage-2 unfolded features to stage-3 pre-ReLU on unmemorized cavity
    mid_wrap = SpatialPreConeBackboneWrapper(frozen_sf_model, arch, op2=op2, op3=None).to(x_tr.device)
    mid_wrap.eval()
    if arch == "ConvNet4":
        U3_cav_list = []
        for xb in x_cav.split(256):
            m = mid_wrap.base_model
            h1 = m.bn0(F.relu(m.conv1(xb)))
            h2 = m.bn1(F.relu(mid_wrap.op2(m.conv2(h1))))
            U3_cav_list.append(m.conv3(h2))
        U3_cav = torch.cat(U3_cav_list, dim=0)
    else:
        U3_cav_list = []
        for xb in x_cav.split(256):
            b = mid_wrap.base_model.backbone
            s = b.maxpool(F.relu(b.bn1(b.conv1(xb)), inplace=False))
            s = b.layer1(s)
            u2, _ = b.layer2[-1].forward_with_pre(b.layer2[:-1](s))
            s2 = F.relu(mid_wrap.op2(u2), inplace=False)
            u3, _ = b.layer3[-1].forward_with_pre(b.layer3[:-1](s2))
            U3_cav_list.append(u3)
        U3_cav = torch.cat(U3_cav_list, dim=0)
    del mid_wrap

    op3, rows3 = _fit_one_stage_closed_form_row_op(U3_cav, y_cav, a_cav)
    del U3_cav

    full_wrap = SpatialPreConeBackboneWrapper(frozen_sf_model, arch, op2=op2, op3=op3).to(x_tr.device)
    recalibrate_bn_running_stats(full_wrap, x_tr)

    # Mean-preserving raw logit intercept calibration (`run_cnn_cone_theory_resnet50_4090.py:L108`)
    H_cav_new, _ = extract_features_and_logits(full_wrap, x_cav)
    delta_mu = (H_cav_orig.mean(dim=0) - H_cav_new.mean(dim=0))
    full_wrap.fc.bias.data.add_(full_wrap.fc.weight.data @ delta_mu)

    return full_wrap, {"stage2_open_rows": rows2, "stage3_open_rows": rows3}


def build_cavity_precone_m5_rank8_adapter(
    frozen_sf_model: nn.Module,
    arch: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    a_group_tr: torch.Tensor,
    cav_mask: torch.Tensor,
    seed: int,
    adapter_steps: int = 150,
    eta_dro: float = 0.02,
) -> tuple[nn.Module, dict]:
    """150-Step Frozen-Backbone Rank-8 Pre-Cone Spatial Adapter (`M5`, `run_cnn_cone_theory_resnet50_4090.py:L202-L260`)
    trained STRICTLY on `frozen_sf_model`'s unmemorized training cavity `cav_mask` (`folds == 0`, 0% val data used!).
    """
    set_all_seeds(seed + 303)
    device = x_tr.device
    x_cav = x_tr[cav_mask]
    y_cav = y_tr[cav_mask]
    a_cav = a_group_tr[cav_mask]

    with torch.no_grad():
        U3_cav = forward_to_pre_stage_generic(frozen_sf_model, arch, x_cav, stage=3)
    _, C3, H3, _ = U3_cav.shape

    adapter = PreConeLowRankSpatialAdapter(C3, H3, rank=8).to(device)
    wrap = SpatialPreConeBackboneWrapper(frozen_sf_model, arch, op2=None, op3=adapter).to(device)
    for p in wrap.base_model.parameters():
        p.requires_grad_(False)
    wrap.fc.bias.requires_grad_(True)
    wrap.base_model.eval()

    ad_opt = torch.optim.Adam(list(adapter.parameters()) + [wrap.fc.bias], lr=2e-3, weight_decay=1e-3)
    sampler = FoldRandomSampler(torch.arange(len(y_cav), device=device), bs=min(128, len(y_cav)))
    q = torch.ones(4, device=device, dtype=torch.float32) / 4.0

    for _ in range(adapter_steps):
        idx = sampler.next_idx()
        ub, yb, ab = U3_cav[idx], y_cav[idx], a_cav[idx]
        g = 2 * yb + ab

        u_ad = adapter(ub)
        if arch == "ConvNet4":
            m = wrap.base_model
            h3 = m.bn2(F.relu(u_ad))
            h = m.avgpool(m.bn3(F.relu(m.conv4(h3)))).flatten(1)
        else:
            b = wrap.base_model.backbone
            s4 = b.layer4(F.relu(u_ad, inplace=False))
            h = torch.flatten(b.avgpool(s4), 1)
        lg = wrap.fc(h)
        losses = F.cross_entropy(lg, yb, reduction="none")
        gl = torch.zeros(4, device=device, dtype=torch.float32)
        for gi in torch.unique(g):
            ii = int(gi.item())
            gl[ii] = losses[g == gi].mean()
            q[ii] = q[ii] * math.exp(min(10.0, eta_dro * float(gl[ii].detach().item())))
        q = q / q.sum()
        loss = (q * gl).sum()

        ad_opt.zero_grad(set_to_none=True)
        loss.backward()
        ad_opt.step()

    del U3_cav
    for p in wrap.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        wrap.eval()
        _, lg_before = extract_features_and_logits(wrap, x_cav)
        recalibrate_bn_running_stats(wrap, x_tr)
        _, lg_after = extract_features_and_logits(wrap, x_cav)
        wrap.fc.bias.data.add_(lg_before.mean(dim=0) - lg_after.mean(dim=0))
    row_gate_vals = [round(float(v), 4) for v in adapter.row_gate.detach().flatten().cpu().tolist()]
    return wrap, {"adapter_params": sum(p.numel() for p in adapter.parameters()), "row_gate": row_gate_vals}


# ==============================================================================
# 5. Master Cell Runner Across Both Method Families x All 11 Head Refitters
# ==============================================================================


def run_our_methods_for_regime(
    dataset_tag: str,
    arch: str,
    regime: str,
    pack: dict,
    n_steps: int,
    eval_every: int,
    n_steps_xrm_p1: int,
    seed: int,
    use_cifar_aug: bool,
    out_path: Path,
    results_dict: dict,
    adapter_steps: int = 150,
) -> None:
    cell_out = results_dict["experiments"].setdefault(f"{dataset_tag}__{arch}", {}).setdefault(regime, {})
    cell_out["train_group_counts"] = pack["train_group_counts"]

    # Bit-for-bit identical `XRM Phase-1` `(a_hat_tr, a_hat_va)` (`seed + 700`) as `run_from_scratch_external_baselines_matrix_4090.py`
    a_hat_tr, a_hat_va, xrm_p1_info = run_official_xrm_phase1_twin_flips(
        arch, pack, n_steps_p1=n_steps_xrm_p1, seed=seed, use_cifar_aug=use_cifar_aug,
    )
    cell_out["xrm_phase1_official"] = xrm_p1_info
    methods_out = cell_out.setdefault("methods", {})

    def _eval_and_save(mname: str, m_fin: nn.Module, m_bst: nn.Module, info: dict, elapsed: float):
        entry = {
            "train_info": info,
            "final_ckpt_heads": evaluate_single_backbone_all_heads(m_fin, pack, a_hat_tr, a_hat_va),
            "best_val_ckpt_heads": evaluate_single_backbone_all_heads(m_bst, pack, a_hat_tr, a_hat_va),
            "elapsed_sec": round(elapsed, 2),
        }
        methods_out[mname] = entry
        save_json_atomic(out_path, results_dict)
        hf, hb = entry["final_ckpt_heads"], entry["best_val_ckpt_heads"]
        print(
            f"[{dataset_tag} | {arch} | {regime} | {mname:34s}] "
            f"Raw={hf['Raw_E2E_NoGrp']['wga']:5.2f}(bst:{hb['Raw_E2E_NoGrp']['wga']:5.2f}) | "
            f"XRM_Va={hf['XRM_DFR_ValCV_NoGrp']['wga']:5.2f}(bst:{hb['XRM_DFR_ValCV_NoGrp']['wga']:5.2f}) | "
            f"DFR_Va={hf['Official_DFR_ValCV_Oracle']['wga']:5.2f}(bst:{hb['Official_DFR_ValCV_Oracle']['wga']:5.2f}) "
            f"({entry['elapsed_sec']}s)",
            flush=True,
        )

    # --- A1. `(✗, ✗)` Ablation: `XRM_TwinSplit_NoCavity` (`lambda_cav = 0.0`) ---
    t0 = perf_counter()
    res_lam0 = train_cavity_dro_from_scratch(
        arch, pack, a_hat_tr, a_hat_va, n_steps, eval_every, seed, use_cifar_aug,
        lambda_cav=0.0, penalty_mode="batch_mean",
    )
    dt = perf_counter() - t0
    _eval_and_save("XRM_TwinSplit_lam0_SF", res_lam0["sf_final"], res_lam0["sf_best"], res_lam0["info"], dt)
    _eval_and_save("XRM_TwinSplit_lam0_Soup", res_lam0["soup_final"], res_lam0["soup_best"], res_lam0["info"], dt)

    # --- A2. `(✗, ✗)` Verbatim `XRM_CavityDRO_BatchMean` (`lambda_cav = 1.0`) ---
    t0 = perf_counter()
    res_bm = train_cavity_dro_from_scratch(
        arch, pack, a_hat_tr, a_hat_va, n_steps, eval_every, seed, use_cifar_aug,
        lambda_cav=1.0, penalty_mode="batch_mean",
    )
    dt = perf_counter() - t0
    _eval_and_save("XRM_CavityDRO_BatchMean_SF", res_bm["sf_final"], res_bm["sf_best"], res_bm["info"], dt)
    _eval_and_save("XRM_CavityDRO_BatchMean_Soup", res_bm["soup_final"], res_bm["soup_best"], res_bm["info"], dt)

    # --- A3. `(✗, ✗)` Group-Consistent `XRM_CavityDRO_GrpConsistent` (`lambda_cav = 1.0`) ---
    t0 = perf_counter()
    res_gc = train_cavity_dro_from_scratch(
        arch, pack, a_hat_tr, a_hat_va, n_steps, eval_every, seed, use_cifar_aug,
        lambda_cav=1.0, penalty_mode="group_consistent",
    )
    dt = perf_counter() - t0
    _eval_and_save("XRM_CavityDRO_GrpConsistent_SF", res_gc["sf_final"], res_gc["sf_best"], res_gc["info"], dt)
    _eval_and_save("XRM_CavityDRO_GrpConsistent_Soup", res_gc["soup_final"], res_gc["soup_best"], res_gc["info"], dt)

    # --- B1. `(✗, ✗)` 5-Fold Cross-Cavity Input-Channel Pre-Cone + DRO ---
    t0 = perf_counter()
    pc5_fin, pc5_bst, pc5_info = train_5fold_input_precone_dro(
        arch, pack, a_hat_tr, a_hat_va, n_steps, eval_every, seed, use_cifar_aug,
    )
    _eval_and_save("XRM_5Fold_InputPreCone", pc5_fin, pc5_bst, pc5_info, perf_counter() - t0)

    # --- B2. `(✗, ✗)` True-Cavity Spatial Pre-Cone Unfolding (`M2` Closed-Form & `M5` Rank-8 Adapter on `F_0`) ---
    cav_mask_xrm = (res_gc["folds"] == 0)
    x_tr, y_tr, a_tr = pack["tr"]
    t0 = perf_counter()
    m2_fin, m2_info_f = build_cavity_precone_m2_cascade(res_gc["sf_final"], arch, x_tr, y_tr, a_hat_tr, cav_mask_xrm)
    m2_bst, m2_info_b = build_cavity_precone_m2_cascade(res_gc["sf_best"], arch, x_tr, y_tr, a_hat_tr, cav_mask_xrm)
    _eval_and_save("XRM_CavityPreCone_SpatialM2", m2_fin, m2_bst, {"final": m2_info_f, "best": m2_info_b}, perf_counter() - t0)

    t0 = perf_counter()
    m5_fin, m5_info_f = build_cavity_precone_m5_rank8_adapter(
        res_gc["sf_final"], arch, x_tr, y_tr, a_hat_tr, cav_mask_xrm, seed, adapter_steps=adapter_steps,
    )
    m5_bst, m5_info_b = build_cavity_precone_m5_rank8_adapter(
        res_gc["sf_best"], arch, x_tr, y_tr, a_hat_tr, cav_mask_xrm, seed, adapter_steps=adapter_steps,
    )
    _eval_and_save("XRM_CavityPreCone_SpatialM5_Rank8", m5_fin, m5_bst, {"final": m5_info_f, "best": m5_info_b}, perf_counter() - t0)

    # --- C. Symmetric `(✓, ✓)` Oracle Reference Upper Bounds (matching `Oracle_GroupDRO_E2E`) ---
    a_va = pack["va"][2]
    t0 = perf_counter()
    res_ora_gc = train_cavity_dro_from_scratch(
        arch, pack, a_tr, a_va, n_steps, eval_every, seed, use_cifar_aug,
        lambda_cav=1.0, penalty_mode="group_consistent",
    )
    dt = perf_counter() - t0
    _eval_and_save("Oracle_CavityDRO_GrpConsistent_SF", res_ora_gc["sf_final"], res_ora_gc["sf_best"], res_ora_gc["info"], dt)
    _eval_and_save("Oracle_CavityDRO_GrpConsistent_Soup", res_ora_gc["soup_final"], res_ora_gc["soup_best"], res_ora_gc["info"], dt)

    t0 = perf_counter()
    opc5_fin, opc5_bst, opc5_info = train_5fold_input_precone_dro(
        arch, pack, a_tr, a_va, n_steps, eval_every, seed, use_cifar_aug,
    )
    _eval_and_save("Oracle_5Fold_InputPreCone", opc5_fin, opc5_bst, opc5_info, perf_counter() - t0)

    cav_mask_ora = (res_ora_gc["folds"] == 0)
    t0 = perf_counter()
    om2_fin, om2_if = build_cavity_precone_m2_cascade(res_ora_gc["sf_final"], arch, x_tr, y_tr, a_tr, cav_mask_ora)
    om2_bst, om2_ib = build_cavity_precone_m2_cascade(res_ora_gc["sf_best"], arch, x_tr, y_tr, a_tr, cav_mask_ora)
    _eval_and_save("Oracle_CavityPreCone_SpatialM2", om2_fin, om2_bst, {"final": om2_if, "best": om2_ib}, perf_counter() - t0)

    t0 = perf_counter()
    om5_fin, om5_if = build_cavity_precone_m5_rank8_adapter(
        res_ora_gc["sf_final"], arch, x_tr, y_tr, a_tr, cav_mask_ora, seed, adapter_steps=adapter_steps,
    )
    om5_bst, om5_ib = build_cavity_precone_m5_rank8_adapter(
        res_ora_gc["sf_best"], arch, x_tr, y_tr, a_tr, cav_mask_ora, seed, adapter_steps=adapter_steps,
    )
    _eval_and_save("Oracle_CavityPreCone_SpatialM5_Rank8", om5_fin, om5_bst, {"final": om5_if, "best": om5_ib}, perf_counter() - t0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shard",
        type=str,
        required=True,
        choices=[
            "o1_cmnist_convnet4",
            "o2_clean_r18",
            "o3_noisy_r18",
            "o4_clean_r50",
            "o5_noisy_r50",
            "local_smoke",
        ],
    )
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--regimes", nargs="*", default=None)
    parser.add_argument("--suffix", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.shard == "local_smoke":
        local_mnist = LOCAL_XRM.parent / "experiments/domainbed_cmnist/data/mnist_70k.npz"
        local_cifar = LOCAL_XRM.parent / "experiments/cifarmnist_4090/data/cifar_car_truck.npz"
        tmp_out = Path("/tmp/smoke_our_methods_matrix.json")
        res = {"shard": "local_smoke", "seed": args.seed, "pretrained": False, "experiments": {}}
        pack_dm = build_dominoes_regime(local_mnist, local_cifar, "rho95", 0.10, seed=args.seed, device=device)
        for k in ("tr", "va", "te"):
            x, y, a = pack_dm[k]
            pack_dm[k] = (x[:40], y[:40], a[:40])
        for arch in ("ResNet18", "ResNet50"):
            run_our_methods_for_regime(
                "Dominoes_10Noise", arch, "rho95", pack_dm, 2, 1, 2, args.seed, True, tmp_out, res, adapter_steps=2,
            )
        print("LOCAL SMOKE TEST PASSED 100%!", flush=True)
        return

    sfx = f"_{args.suffix}" if args.suffix else ""
    out_path = OUT_DIR / f"from_scratch_our_methods_matrix_{args.shard}{sfx}_s{args.seed}.json"
    results = {"shard": f"{args.shard}{sfx}", "seed": args.seed, "pretrained": False, "experiments": {}}

    if args.shard == "o1_cmnist_convnet4":
        regs = args.regimes or ["rho95", "rho99", "rho995", "OmitSubpop"]
        for reg in regs:
            pack = build_cmnist_regime(MNIST_NPZ, reg, "ConvNet4", seed=args.seed, device=device)
            run_our_methods_for_regime(
                "CMNIST_25Noise", "ConvNet4", reg, pack,
                n_steps=1200, eval_every=120, n_steps_xrm_p1=400, seed=args.seed, use_cifar_aug=False,
                out_path=out_path, results_dict=results,
            )

    elif args.shard == "o2_clean_r18":
        regs = args.regimes or ["rho95", "rho99", "rho995"]
        for reg in regs:
            pack = build_dominoes_regime(MNIST_NPZ, CIFAR_CT_NPZ, reg, label_noise=0.0, seed=args.seed, device=device)
            run_our_methods_for_regime(
                "Dominoes_0Noise", "ResNet18", reg, pack,
                n_steps=2500, eval_every=250, n_steps_xrm_p1=600, seed=args.seed, use_cifar_aug=True,
                out_path=out_path, results_dict=results,
            )

    elif args.shard == "o3_noisy_r18":
        regs = args.regimes or ["rho95", "rho99", "rho995"]
        for reg in regs:
            pack = build_dominoes_regime(MNIST_NPZ, CIFAR_CT_NPZ, reg, label_noise=0.10, seed=args.seed, device=device)
            run_our_methods_for_regime(
                "Dominoes_10Noise", "ResNet18", reg, pack,
                n_steps=2500, eval_every=250, n_steps_xrm_p1=600, seed=args.seed, use_cifar_aug=True,
                out_path=out_path, results_dict=results,
            )

    elif args.shard == "o4_clean_r50":
        regs = args.regimes or ["rho95", "rho99", "rho995"]
        for reg in regs:
            pack = build_dominoes_regime(MNIST_NPZ, CIFAR_CT_NPZ, reg, label_noise=0.0, seed=args.seed, device=device)
            run_our_methods_for_regime(
                "Dominoes_0Noise", "ResNet50", reg, pack,
                n_steps=2500, eval_every=250, n_steps_xrm_p1=600, seed=args.seed, use_cifar_aug=True,
                out_path=out_path, results_dict=results,
            )

    elif args.shard == "o5_noisy_r50":
        regs = args.regimes or ["rho95", "rho99", "rho995"]
        for reg in regs:
            pack = build_dominoes_regime(MNIST_NPZ, CIFAR_CT_NPZ, reg, label_noise=0.10, seed=args.seed, device=device)
            run_our_methods_for_regime(
                "Dominoes_10Noise", "ResNet50", reg, pack,
                n_steps=2500, eval_every=250, n_steps_xrm_p1=600, seed=args.seed, use_cifar_aug=True,
                out_path=out_path, results_dict=results,
            )


if __name__ == "__main__":
    main()
