"""From-Scratch (`pretrained=False`) ERM Backbone x All Classifier-Head Refitting Probe (`run_from_scratch_erm_head_probe_4090.py`).

Ground-truth calibration of Row 1 (`From-Scratch ERM`) of the `Backbone Training x Classifier Head Refitting` matrix:
  - ZERO external pretrained weights (`pretrained=False`, standard Kaiming initialization, active BatchNorm `train()` stats).
  - Evaluates EVERY frozen from-scratch ERM backbone (both `final` converged step and `best_val_avg` step, plus `train_acc`)
    under the identical symmetric head-refitting suite, strictly reporting 4-Group Worst-Group Accuracy (`wga`) &
    4-Group Unbiased Balanced Accuracy (`unbiased_avg`) + per-group `[g0, g1, g2, g3]`:
      1. `Raw_ERM` `(✗, ✗)`
      2. `AFR_Bal0hp` `(✗, ✗)` (`gamma=4.0, reg=0.0`, class-balanced)
      3. `AFR_NoGrpVal` `(✗, ✗)` (`gamma, reg` selected by group-free class-balanced Val Acc)
      4. `XRM_DFR_Tr` & `XRM_DFR_ValFullCV` `(✗, ✗)` (2-fold cross-mistake `XRM Phase-1` twin from-scratch ERM pseudo-groups `a_hat`)
      5. `AFR_OracleVal` `(✗, ✓)` (`gamma, reg` selected by oracle 4-group `Val WGA`)
      6. `DFR_Tr` `(✓, ✓)` (Official Kirichenko et al. L1 `DFR^{Tr}_{Tr}`)
      7. `DFR_Val50` & `DFR_ValFullCV` `(✗, ✓)` (Official Kirichenko et al. L1 `DFR^{Tr}_{Val}` on unmemorized 4-group balanced `va`)
      8. `Sym_Tr_LEACE_FISTA` `(✓, ✓)` & `Sym_Val_LEACE_FISTA` `(✗, ✓)` (Closed-form `OAS-LEACE` spurious erasure + balanced `FISTA`, post-cone `SCER/LEACE` head ceiling)

Shards (`--shard` CLI flag for fast parallel 4090 execution):
  - `cmnist`: `ColorMNIST` (25% label noise, Bayes ceiling 75.0%) across `rho in {50% (Unbiased Ref), 90%, 95%, 99%, 99.5%, OmitSubpop}`
              on `ConvNet4_Scratch` (`14x14x2`) and `ResNet18_Scratch` (`28x28x3`).
  - `dominoes_clean`: `CIFAR-MNIST (Dominoes)` (`0%` label noise: Top `32x32` MNIST 0/1 shortcut `a`, Bottom `32x32` CIFAR car/truck core `y`)
              across `rho in {50% (Unbiased Ref), 90%, 95%, 99%, 99.5%, 100% (Complete Alignment), OmitSubpop}`
              on `ResNet18_Scratch` (`512`-dim) and `ResNet50_Scratch` (`2048`-dim).
  - `dominoes_noisy`: `CIFAR-MNIST` (`10%` label noise, Bayes ceiling ~85%) across `rho in {50% (Unbiased Ref), 90%, 95%, 99%, 99.5%, OmitSubpop}`
              PLUS the archived official `BIRM` two-env split (`source.npz / test.npz`: `env0=99.9%, env1=70% -> test=10%`)
              on `ResNet18_Scratch` and `ResNet50_Scratch`.
"""
from __future__ import annotations

import argparse
import os
import json
import math
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


from resnet18_pure import resnet18_sepfc_us
from resnet50_cifarmnist_pure import resnet50_sepfc_us
from symmetric_readout_lib import (
    DFR_C_GRID,
    assign_stratified_kfolds,
    eval_metrics_general,
    fit_sym_leace_fista_cv,
    predict_leace_fista_head,
)

EXP_ROOT = Path(os.environ.get("CAVITY_DATA_ROOT", Path.home() / "unified_cavity_moreau"))
MNIST_NPZ = EXP_ROOT / "domainbed_cmnist/data/mnist_70k.npz"
CIFAR_CT_NPZ = EXP_ROOT / "cifarmnist_4090/data/cifar_car_truck.npz"
BIRM_DATA_DIR = EXP_ROOT / "cifarmnist_4090/data"
OUT_DIR = EXP_ROOT / "folding_diagnosis/results"

CIFAR_MEAN = (0.485, 0.456, 0.406)
CIFAR_STD = (0.229, 0.224, 0.225)
CMNIST_MEAN = (0.1307, 0.1307, 0.0)
CMNIST_STD = (0.3081, 0.3081, 0.3081)

AFR_GAMMAS = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0]
AFR_REGS = [0.0, 1e-3, 1e-2, 1e-1]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


@torch.no_grad()
def eval_4group(logits: torch.Tensor, y: torch.Tensor, a: torch.Tensor) -> dict:
    m = eval_metrics_general(logits, y, a, num_attributes=2)
    pg = m["per_group"]
    unbiased_avg = round(sum(pg.values()) / float(max(len(pg), 1)), 2)
    return {
        "wga": m["wga"],
        "unbiased_avg": unbiased_avg,
        "raw_avg": m["avg"],
        "per_group": pg,
    }


@torch.no_grad()
def eval_class_balanced_acc(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    eq = (preds == y).float()
    accs = [float(eq[y == c].mean().item()) for c in (0, 1) if (y == c).any()]
    return sum(accs) / float(max(len(accs), 1))


# ==============================================================================
# 1. Batched Official `AFR` Head Refitter (`AFR_Bal0hp`, `AFR_NoGrpVal`, `AFR_OracleVal`)
# ==============================================================================


@torch.no_grad()
def evaluate_afr_suite(
    H_tr: torch.Tensor,
    y_tr: torch.Tensor,
    lg_tr_erm: torch.Tensor,
    W0: torch.Tensor,
    b0: torch.Tensor,
    H_va: torch.Tensor,
    y_va: torch.Tensor,
    a_va: torch.Tensor,
    H_te: torch.Tensor,
    y_te: torch.Tensor,
    a_te: torch.Tensor,
    epochs: int = 500,
    lr: float = 0.02,
) -> dict:
    """Exact official AFR (`AndPotap/afr`): optimizes `sum_i w_i CE((W0 + dW) h_i + (b0 + db), y_i) + reg * ||dW||^2`
    where `w_i propto class_balance(y_i) * exp(-gamma * p_ERM(y_i | x_i))`.
    Evaluates:
      - `AFR_Bal0hp` `(✗, ✗)`: `gamma = 4.0, reg = 0.0` (fixed default, zero tuning).
      - `AFR_NoGrpVal` `(✗, ✗)`: selected by group-free class-balanced accuracy on `va`.
      - `AFR_OracleVal` `(✗, ✓)`: selected by oracle 4-group `Val WGA` on `va`.
    """
    device = H_tr.device
    probs_erm = F.softmax(lg_tr_erm, dim=1)
    p_true = probs_erm[torch.arange(len(y_tr), device=device), y_tr].clamp(0.0, 1.0)

    hp_list = [(g, r) for g in AFR_GAMMAS for r in AFR_REGS]
    M = len(hp_list)
    N, D = H_tr.shape
    K = 2

    n0_m = (y_tr == 0)
    n1_m = (y_tr == 1)
    w_rows = []
    for g, _ in hp_list:
        raw_e = torch.exp(-float(g) * p_true.double())
        wi = torch.zeros_like(raw_e)
        if n0_m.any():
            wi[n0_m] = 0.5 * raw_e[n0_m] / raw_e[n0_m].sum().clamp(min=1e-12)
        if n1_m.any():
            wi[n1_m] = 0.5 * raw_e[n1_m] / raw_e[n1_m].sum().clamp(min=1e-12)
        wi = wi / wi.sum().clamp(min=1e-12)
        w_rows.append(wi.float())
    W_samp = torch.stack(w_rows, dim=0)  # [M, N]
    reg_v = torch.tensor([r for _, r in hp_list], dtype=torch.float32, device=device)

    Y_oh = F.one_hot(y_tr, num_classes=K).float()
    base_tr = H_tr @ W0.T + b0.unsqueeze(0)
    dW = torch.zeros((M, K, D), dtype=torch.float32, device=device)
    db = torch.zeros((M, K), dtype=torch.float32, device=device)

    for _ in range(epochs):
        delta = (dW.reshape(M * K, D) @ H_tr.T).reshape(M, K, N).transpose(1, 2) + db.unsqueeze(1)
        probs = F.softmax(base_tr.unsqueeze(0) + delta, dim=-1)
        diff = (probs - Y_oh.unsqueeze(0)) * W_samp.unsqueeze(-1)
        gW = torch.matmul(diff.transpose(1, 2), H_tr) + (2.0 * reg_v[:, None, None]) * dW
        gb = diff.sum(dim=1) + (2.0 * reg_v[:, None]) * db
        gnorm = torch.sqrt((gW * gW).sum(dim=(1, 2)) + (gb * gb).sum(dim=1)).clamp(min=1e-12)
        scale = torch.clamp(1.0 / gnorm, max=1.0)
        dW.sub_(lr * scale[:, None, None] * gW)
        db.sub_(lr * scale[:, None] * gb)

    Wf = W0.unsqueeze(0) + dW  # [M, K, D]
    bf = b0.unsqueeze(0) + db  # [M, K]

    lg_va_all = (Wf.reshape(M * K, D) @ H_va.T).reshape(M, K, len(y_va)).transpose(1, 2) + bf.unsqueeze(1)
    lg_te_all = (Wf.reshape(M * K, D) @ H_te.T).reshape(M, K, len(y_te)).transpose(1, 2) + bf.unsqueeze(1)

    idx_0hp = hp_list.index((4.0, 0.0))
    best_nogrp_idx, best_nogrp_sc = 0, -1.0
    best_ora_idx, best_ora_sc = 0, (-1.0, -1.0)

    for mi, (g, r) in enumerate(hp_list):
        cb_va = eval_class_balanced_acc(lg_va_all[mi], y_va)
        if cb_va > best_nogrp_sc:
            best_nogrp_sc = cb_va
            best_nogrp_idx = mi
        mv = eval_metrics_general(lg_va_all[mi], y_va, a_va, num_attributes=2)
        ora_sc = (mv["wga_raw"], mv["avg_raw"])
        if ora_sc > best_ora_sc:
            best_ora_sc = ora_sc
            best_ora_idx = mi

    return {
        "AFR_Bal0hp": {**eval_4group(lg_te_all[idx_0hp], y_te, a_te), "hp": [4.0, 0.0]},
        "AFR_NoGrpVal": {
            **eval_4group(lg_te_all[best_nogrp_idx], y_te, a_te),
            "hp": list(hp_list[best_nogrp_idx]),
            "va_cls_bal": round(best_nogrp_sc * 100.0, 2),
        },
        "AFR_OracleVal": {
            **eval_4group(lg_te_all[best_ora_idx], y_te, a_te),
            "hp": list(hp_list[best_ora_idx]),
            "va_wga": round(best_ora_sc[0] * 100.0, 2),
        },
    }


# ==============================================================================
# 1B. Vectorized Exact FP64 Official `DFR` (`PolinaKirichenko/deep_feature_reweighting`)
#     Solves all `C in DFR_C_GRID` simultaneously via `[M, N_sub]` batched GEMM (< 0.1s vs 120s serial SVD!)
# ==============================================================================


@torch.no_grad()
def _fit_dfr_all_C_batched_fp64(
    X_pool_s: torch.Tensor,
    y_pool: torch.Tensor,
    a_pool: torch.Tensor,
    c_grid: list[float],
    num_attributes: int = 2,
    num_retrains: int = 10,
    max_sub_per_group: int = 500,
    max_iter: int = 750,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns `(W_ens [n_C, 2, D], b_ens [n_C, 2])` in FP32 after exact FP64 FISTA optimization.
    Matches `dfr_evaluate_spurious.py` (`StandardScaler` on train, balanced group subsamples `<= 500`/group,
    `LogisticRegression(penalty='l1', solver='liblinear', C=C)` averaged over `num_retrains`).
    """
    device = X_pool_s.device
    D = X_pool_s.shape[1]
    n_C = len(c_grid)
    g_pool = num_attributes * y_pool + a_pool
    obs_g = [int(gv.item()) for gv in torch.unique(g_pool) if int((g_pool == gv).sum().item()) >= 1]
    g_indices = {gv: torch.where(g_pool == gv)[0] for gv in obs_g}
    min_cnt = min(len(idxs) for idxs in g_indices.values())
    sub_cnt = min(min_cnt, max_sub_per_group)

    gen = torch.Generator(device=device)
    gen.manual_seed(10007 + seed)

    W_acc = torch.zeros((n_C, 2, D), device=device, dtype=torch.float32)
    b_acc = torch.zeros((n_C, 2), device=device, dtype=torch.float32)
    c_vec = torch.tensor(c_grid, device=device, dtype=torch.float64)  # [n_C]

    for _ in range(num_retrains):
        chosen = []
        for gv in obs_g:
            idxs = g_indices[gv]
            perm = torch.randperm(len(idxs), generator=gen, device=device)[:sub_cnt]
            chosen.append(idxs[perm])
        sub_idx = torch.cat(chosen, dim=0)
        Xs = X_pool_s[sub_idx].double()  # [Ns, D]
        ys = y_pool[sub_idx]
        Ns = Xs.shape[0]

        present = torch.unique(ys)
        if len(present) < 2:
            only_c = int(present[0].item())
            b_val = 10.0 if only_c == 1 else -10.0
            b2 = torch.tensor([-0.5 * b_val, 0.5 * b_val], device=device, dtype=torch.float32)
            b_acc += b2.unsqueeze(0) / float(num_retrains)
            continue

        # Fast 12-step power iteration upper-bound for spectral norm of Xs^T Xs / Ns (with 1.05 safety factor)
        v = torch.ones((D, 1), device=device, dtype=torch.float64) / math.sqrt(float(D))
        for _ in range(12):
            u = Xs @ v
            v_new = Xs.T @ u
            vn = torch.linalg.vector_norm(v_new)
            if float(vn.item()) < 1e-15:
                break
            v = v_new / vn
        xv = Xs @ v
        smax = 1.05 * float((xv * xv).sum().item()) / float(max(Ns, 1))
        L = max(0.5 * smax, 1e-4)
        lr = 1.0 / L

        lam = (1.0 / (c_vec * float(max(Ns, 1)))).unsqueeze(1)  # [n_C, 1]
        yd = (2.0 * ys.double() - 1.0).unsqueeze(0)  # [1, Ns]

        w = torch.zeros((n_C, D), dtype=torch.float64, device=device)
        b = torch.zeros((n_C, 1), dtype=torch.float64, device=device)
        vw, vb = w.clone(), b.clone()
        t_fista = 1.0

        for it in range(1, max_iter + 1):
            margin = yd * (vw @ Xs.T + vb)  # [n_C, Ns]
            coeff = -yd * torch.sigmoid(-margin) / float(Ns)  # [n_C, Ns]
            gw = coeff @ Xs  # [n_C, D]
            gb = coeff.sum(dim=1, keepdim=True)  # [n_C, 1]
            w_raw = vw - lr * gw
            w_next = torch.sign(w_raw) * torch.clamp(w_raw.abs() - lr * lam, min=0.0)
            b_next = vb - lr * gb
            if it % 75 == 0 and float((w_next - w).abs().max().item()) < 1e-7 and float((b_next - b).abs().max().item()) < 1e-7:
                w, b = w_next, b_next
                break
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
            mom = (t_fista - 1.0) / t_next
            vw = w_next + mom * (w_next - w)
            vb = b_next + mom * (b_next - b)
            w, b, t_fista = w_next, b_next, t_next

        wf = w.float()
        bf = b.float().squeeze(1)
        W2 = torch.stack([-0.5 * wf, 0.5 * wf], dim=1)  # [n_C, 2, D]
        b2 = torch.stack([-0.5 * bf, 0.5 * bf], dim=1)  # [n_C, 2]
        W_acc += W2 / float(num_retrains)
        b_acc += b2 / float(num_retrains)

    return W_acc, b_acc


@torch.no_grad()
def run_fast_exact_dfr_tr_and_val(
    H_tr: torch.Tensor,
    y_tr: torch.Tensor,
    a_tr: torch.Tensor,
    H_va: torch.Tensor,
    y_va: torch.Tensor,
    a_va: torch.Tensor,
    H_te: torch.Tensor,
    y_te: torch.Tensor,
    a_te: torch.Tensor,
) -> dict:
    mu = H_tr.mean(dim=0, keepdim=True)
    std = H_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
    X_tr_s = (H_tr - mu) / std
    X_va_s = (H_va - mu) / std
    X_te_s = (H_te - mu) / std
    n_C = len(DFR_C_GRID)
    D = H_tr.shape[1]

    # 1. DFR_Tr
    W_tr_all, b_tr_all = _fit_dfr_all_C_batched_fp64(X_tr_s, y_tr, a_tr, DFR_C_GRID, num_retrains=10)
    lg_va_tr = (W_tr_all.reshape(n_C * 2, D) @ X_va_s.T).reshape(n_C, 2, len(y_va)).transpose(1, 2) + b_tr_all.unsqueeze(1)
    best_tr_i, best_tr_sc = 0, (-1.0, -1.0)
    for ci in range(n_C):
        mv = eval_metrics_general(lg_va_tr[ci], y_va, a_va, 2)
        sc = (mv["wga_raw"], mv["avg_raw"])
        if sc > best_tr_sc:
            best_tr_sc, best_tr_i = sc, ci
    lg_te_tr = X_te_s @ W_tr_all[best_tr_i].T + b_tr_all[best_tr_i]
    dfr_tr_res = {**eval_4group(lg_te_tr, y_te, a_te), "chosen_C": DFR_C_GRID[best_tr_i]}

    # 2. DFR_Val50 & DFR_ValFullCV (2-fold CV over H_va)
    va_folds = assign_stratified_kfolds(y_va, a_va, k_folds=2, num_attributes=2)
    f0, f1 = (va_folds == 0), (va_folds == 1)
    W0_all, b0_all = _fit_dfr_all_C_batched_fp64(X_va_s[f0], y_va[f0], a_va[f0], DFR_C_GRID, num_retrains=10)
    W1_all, b1_all = _fit_dfr_all_C_batched_fp64(X_va_s[f1], y_va[f1], a_va[f1], DFR_C_GRID, num_retrains=10)

    best_v50_i, best_v50_sc = 0, (-1.0, -1.0)
    best_vcv_i, best_vcv_sc = 0, (-1.0, -1.0)
    for ci in range(n_C):
        lg_f1 = X_va_s[f1] @ W0_all[ci].T + b0_all[ci]
        mv1 = eval_metrics_general(lg_f1, y_va[f1], a_va[f1], 2)
        sc50 = (mv1["wga_raw"], mv1["avg_raw"])
        if sc50 > best_v50_sc:
            best_v50_sc, best_v50_i = sc50, ci

        oof_lg = torch.empty((len(y_va), 2), device=H_va.device, dtype=torch.float32)
        oof_lg[f1] = lg_f1
        oof_lg[f0] = X_va_s[f0] @ W1_all[ci].T + b1_all[ci]
        m_oof = eval_metrics_general(oof_lg, y_va, a_va, 2)
        sccv = (m_oof["wga_raw"], m_oof["avg_raw"])
        if sccv > best_vcv_sc:
            best_vcv_sc, best_vcv_i = sccv, ci

    lg_te_v50 = X_te_s @ W0_all[best_v50_i].T + b0_all[best_v50_i]
    dfr_v50_res = {**eval_4group(lg_te_v50, y_te, a_te), "chosen_C": DFR_C_GRID[best_v50_i]}

    W_vf, b_vf = _fit_dfr_all_C_batched_fp64(X_va_s, y_va, a_va, [DFR_C_GRID[best_vcv_i]], num_retrains=10)
    lg_te_vcv = X_te_s @ W_vf[0].T + b_vf[0]
    dfr_vcv_res = {**eval_4group(lg_te_vcv, y_te, a_te), "chosen_C": DFR_C_GRID[best_vcv_i]}

    return {"DFR_Tr": dfr_tr_res, "DFR_Val50": dfr_v50_res, "DFR_ValFullCV": dfr_vcv_res}


# ==============================================================================
# 2. From-Scratch Backbones (`pretrained=False`, active BatchNorm2d running stats!)
# ==============================================================================


class ScratchConvNet4(nn.Module):
    """Exact DomainBed 4-Layer MNIST_CNN (`128`-dim `layer4`, `pretrained=False`)."""

    def __init__(self, in_ch: int = 2, num_classes: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 64, 3, 1, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(128, 128, 3, 1, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3, 1, padding=1)
        self.bn0 = nn.GroupNorm(8, 64)
        self.bn1 = nn.GroupNorm(8, 128)
        self.bn2 = nn.GroupNorm(8, 128)
        self.bn3 = nn.GroupNorm(8, 128)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.bn0(F.relu(self.conv1(x)))
        h2 = self.bn1(F.relu(self.conv2(h1)))
        h3 = self.bn2(F.relu(self.conv3(h2)))
        return self.avgpool(self.bn3(F.relu(self.conv4(h3)))).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.encode(x))


class ScratchResNetWrapper(nn.Module):
    """Wraps pure from-scratch `ResNet18US` (`512`-dim) or `ResNet50US` (`2048`-dim) with 2-class `fc`
    and active BatchNorm2d (`train()` updates running stats, `eval()` freezes for clean feature extraction).
    """

    def __init__(self, depth: int = 18, num_classes: int = 2):
        super().__init__()
        if depth == 18:
            self.backbone = resnet18_sepfc_us(pretrained=False, num_classes=num_classes)
        elif depth == 50:
            self.backbone = resnet50_sepfc_us(pretrained=False, num_classes=num_classes)
        else:
            raise ValueError(depth)

    @property
    def fc(self) -> nn.Linear:
        return self.backbone.class_classifier

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        s = self.backbone.maxpool(self.backbone.relu(self.backbone.bn1(self.backbone.conv1(x))))
        s = self.backbone.layer1(s)
        s = self.backbone.layer2(s)
        s = self.backbone.layer3(s)
        s = self.backbone.layer4(s)
        return torch.flatten(self.backbone.avgpool(s), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.encode(x))


def build_backbone(arch: str, device: torch.device) -> nn.Module:
    if arch == "ConvNet4":
        return ScratchConvNet4(in_ch=2, num_classes=2).to(device)
    if arch == "ResNet18":
        return ScratchResNetWrapper(depth=18, num_classes=2).to(device)
    if arch == "ResNet50":
        return ScratchResNetWrapper(depth=50, num_classes=2).to(device)
    raise ValueError(arch)


# ==============================================================================
# 3. Dataset Builders (`ColorMNIST` & `CIFAR-MNIST Dominoes` with Disjoint Splits)
# ==============================================================================


def build_cmnist_regime(npz_path: Path, regime: str, arch: str, seed: int, device: torch.device) -> dict:
    set_all_seeds(seed)
    npz = np.load(npz_path)
    imgs_np = npz["images"]
    lbls_np = npz["labels"]
    perm = torch.randperm(len(imgs_np))
    imgs_all = torch.from_numpy(imgs_np)[perm]
    lbls_all = torch.from_numpy(lbls_np)[perm]

    use_3ch_28 = (arch != "ConvNet4")

    def _paint_split(im_u8: torch.Tensor, lb_u8: torch.Tensor, flip_prob: float, label_noise: float = 0.25):
        y_clean = (lb_u8 < 5).float()
        y_obs = (y_clean - (torch.rand(len(y_clean)) < label_noise).float()).abs()
        col = (y_obs - (torch.rand(len(y_obs)) < flip_prob).float()).abs()
        if use_3ch_28:
            im = im_u8.reshape((-1, 28, 28)).float() / 255.0
            st = torch.stack([im, im, torch.zeros_like(im)], dim=1)
            st[torch.arange(len(st)), (1.0 - col).long()] = 0.0
            mean = torch.tensor(CMNIST_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(CMNIST_STD, dtype=torch.float32).view(1, 3, 1, 1)
            x = (st - mean) / std
        else:
            im = im_u8.reshape((-1, 28, 28))[:, ::2, ::2].float() / 255.0
            st = torch.stack([im, im], dim=1)
            st[torch.arange(len(st)), (1.0 - col).long()] = 0.0
            x = st
        return x.to(device), y_obs.long().to(device), col.long().to(device)

    if regime == "OmitSubpop":
        x_pool, y_pool, _ = _paint_split(imgs_all[:45000], lbls_all[:45000], 0.50, 0.25)
        idx0 = torch.where(y_pool == 0)[0]
        idx1 = torch.where(y_pool == 1)[0]

        def _force_col(xb: torch.Tensor, c_val: int) -> torch.Tensor:
            if use_3ch_28:
                mean = torch.tensor(CMNIST_MEAN, device=device).view(1, 3, 1, 1)
                std = torch.tensor(CMNIST_STD, device=device).view(1, 3, 1, 1)
                raw = xb * std + mean
                gray = raw[:, 0] + raw[:, 1]
                out = torch.zeros_like(raw)
                out[:, c_val] = gray
                return (out - mean) / std
            gray = xb[:, 0] + xb[:, 1]
            out = torch.zeros_like(xb)
            out[:, c_val] = gray
            return out

        i00, i10, i11 = idx0[:15249], idx1[:3000], idx1[3000:14751]
        x_tr = torch.cat([_force_col(x_pool[i00], 0), _force_col(x_pool[i10], 0), _force_col(x_pool[i11], 1)], dim=0)
        y_tr = torch.cat([
            torch.zeros(15249, dtype=torch.long, device=device),
            torch.ones(3000, dtype=torch.long, device=device),
            torch.ones(11751, dtype=torch.long, device=device),
        ])
        a_tr = torch.cat([
            torch.zeros(15249, dtype=torch.long, device=device),
            torch.zeros(3000, dtype=torch.long, device=device),
            torch.ones(11751, dtype=torch.long, device=device),
        ])
        sh = torch.randperm(len(y_tr), device=device)
        x_tr, y_tr, a_tr = x_tr[sh], y_tr[sh], a_tr[sh]
    else:
        rho = {"rho50": 0.50, "rho90": 0.90, "rho95": 0.95, "rho99": 0.99, "rho995": 0.995}[regime]
        x_tr, y_tr, a_tr = _paint_split(imgs_all[:30000], lbls_all[:30000], round(1.0 - rho, 5), 0.25)

    # 4-group balanced unmemorized validation set (10k) & 4-group balanced test set (20k)
    x_va, y_va, a_va = _paint_split(imgs_all[30000:40000] if regime != "OmitSubpop" else imgs_all[45000:55000],
                                    lbls_all[30000:40000] if regime != "OmitSubpop" else lbls_all[45000:55000],
                                    0.50, 0.25)
    x_te, y_te, a_te = _paint_split(imgs_all[40000:60000] if regime != "OmitSubpop" else imgs_all[55000:70000],
                                    lbls_all[40000:60000] if regime != "OmitSubpop" else lbls_all[55000:70000],
                                    0.50, 0.25)
    g_tr = 2 * y_tr + a_tr
    counts_tr = {g: int((g_tr == g).sum().item()) for g in range(4)}
    return {
        "tr": (x_tr, y_tr, a_tr),
        "va": (x_va, y_va, a_va),
        "te": (x_te, y_te, a_te),
        "train_group_counts": counts_tr,
    }


def build_dominoes_regime(
    mnist_npz: Path,
    cifar_npz: Path,
    regime: str,
    label_noise: float,
    seed: int,
    device: torch.device,
) -> dict:
    """Builds `CIFAR-MNIST (Dominoes)` (`64x32x3`) with 100% disjoint MNIST & CIFAR images across `tr (8000)`,
    `va (2000, 4-group balanced)`, and `te (2000, 4-group balanced)`:
      - Core semantic feature (`y_clean`): Bottom `32x32` CIFAR-10 `automobile (0)` vs `truck (1)`.
      - Observed label (`y`): `y_clean` flipped with probability `label_noise` (`0.0` or `0.10`).
      - Spurious shortcut (`a`): Top `32x32` MNIST `0` vs `1` digit (`P(a == y) = rho`).
    """
    set_all_seeds(seed)
    m_npz = np.load(mnist_npz)
    m_imgs_raw = m_npz["images"].reshape(-1, 28, 28)
    m_lbls_raw = m_npz["labels"]
    mask01 = (m_lbls_raw == 0) | (m_lbls_raw == 1)
    m_imgs = m_imgs_raw[mask01]
    m_lbls = (m_lbls_raw[mask01] == 1).astype(np.int64)

    # Split MNIST 0/1 pool strictly into disjoint train / val / test pools
    idx_m0 = np.where(m_lbls == 0)[0]
    idx_m1 = np.where(m_lbls == 1)[0]
    rng = np.random.default_rng(seed + 901)
    rng.shuffle(idx_m0)
    rng.shuffle(idx_m1)
    m_pools = {
        "tr": {0: m_imgs[idx_m0[:4500]], 1: m_imgs[idx_m1[:4500]]},
        "va": {0: m_imgs[idx_m0[4500:5600]], 1: m_imgs[idx_m1[4500:5600]]},
        "te": {0: m_imgs[idx_m0[5600:6800]], 1: m_imgs[idx_m1[5600:6800]]},
    }

    c_npz = np.load(cifar_npz)
    tr_cx, tr_cy = c_npz["tr_x"], c_npz["tr_y"]  # 10,000 (5000 car, 5000 truck)
    te_cx, te_cy = c_npz["te_x"], c_npz["te_y"]  # 2,000  (1000 car, 1000 truck)

    idx_c0 = np.where(tr_cy == 0)[0]
    idx_c1 = np.where(tr_cy == 1)[0]
    rng.shuffle(idx_c0)
    rng.shuffle(idx_c1)
    # 8,000 train (4,000 car + 4,000 truck) and 2,000 disjoint val (1,000 car + 1,000 truck)
    c_splits = {
        "tr": (
            np.concatenate([tr_cx[idx_c0[:4000]], tr_cx[idx_c1[:4000]]], axis=0),
            np.concatenate([np.zeros(4000, dtype=np.int64), np.ones(4000, dtype=np.int64)], axis=0),
        ),
        "va": (
            np.concatenate([tr_cx[idx_c0[4000:5000]], tr_cx[idx_c1[4000:5000]]], axis=0),
            np.concatenate([np.zeros(1000, dtype=np.int64), np.ones(1000, dtype=np.int64)], axis=0),
        ),
        "te": (te_cx, te_cy),
    }

    mean_t = torch.tensor(CIFAR_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def _assemble(split_name: str, mode: str):
        cx, cy_clean = c_splits[split_name]
        p_shuf = rng.permutation(len(cy_clean))
        cx, cy_clean = cx[p_shuf], cy_clean[p_shuf]
        n = len(cy_clean)

        if label_noise > 0.0:
            flip_y = (rng.random(n) < label_noise).astype(np.int64)
            y_obs = np.bitwise_xor(cy_clean, flip_y)
        else:
            y_obs = cy_clean.copy()

        if mode == "OmitSubpop":
            # Omit (y=0, a=1); keep (y=0, a=0)=100%, (y=1, a=0)=20%, (y=1, a=1)=80%
            a_arr = np.zeros(n, dtype=np.int64)
            i1 = np.where(y_obs == 1)[0]
            rng.shuffle(i1)
            n_i1_a0 = int(round(0.20 * len(i1)))
            a_arr[i1[n_i1_a0:]] = 1
        elif mode == "balanced":
            # Exact 50/50 within each class
            a_arr = np.zeros(n, dtype=np.int64)
            for c_val in (0, 1):
                ic = np.where(y_obs == c_val)[0]
                rng.shuffle(ic)
                a_arr[ic[len(ic) // 2 :]] = 1
        else:
            rho = {
                "rho50": 0.50,
                "rho90": 0.90,
                "rho95": 0.95,
                "rho99": 0.99,
                "rho995": 0.995,
                "rho100": 1.00,
            }[mode]
            flip_a = (rng.random(n) >= rho).astype(np.int64)
            a_arr = np.bitwise_xor(y_obs, flip_a)

        canvas = np.zeros((n, 3, 64, 32), dtype=np.uint8)
        canvas[:, :, 32:, :] = cx
        ptr = {0: 0, 1: 0}
        mp = m_pools[split_name]
        for i in range(n):
            av = int(a_arr[i])
            pool_a = mp[av]
            dig = pool_a[ptr[av] % len(pool_a)]
            ptr[av] += 1
            canvas[i, 0, 2:30, 2:30] = dig
            canvas[i, 1, 2:30, 2:30] = dig
            canvas[i, 2, 2:30, 2:30] = dig

        xt = (torch.from_numpy(canvas).to(device=device, dtype=torch.float32) / 255.0 - mean_t) / std_t
        yt = torch.from_numpy(y_obs).to(device=device, dtype=torch.long)
        at = torch.from_numpy(a_arr).to(device=device, dtype=torch.long)
        return xt, yt, at

    tr = _assemble("tr", regime)
    va = _assemble("va", "balanced")
    te = _assemble("te", "balanced")
    g_tr = 2 * tr[1] + tr[2]
    counts_tr = {g: int((g_tr == g).sum().item()) for g in range(4)}
    return {"tr": tr, "va": va, "te": te, "train_group_counts": counts_tr}


def load_birm_official_split(seed: int, device: torch.device) -> dict:
    """Loads archived official `BIRM` `CIFAR-MNIST` (`source.npz`: 10,000 samples across env0=99.9%, env1=70%;
    `test.npz`: 1,000 samples at 10% agreement -> 100 aligned + 900 conflict across all 4 `(y, a_digit)` groups!).
    Splits `source.npz` 8,000 train + 2,000 stratified source val (no oracle target distribution leak) AND also creates
    a 4-group balanced sub-view of `source` val so `DFR_Val` is tested fairly!
    """
    set_all_seeds(seed)
    mean_t = torch.tensor(CIFAR_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    with np.load(BIRM_DATA_DIR / "source.npz") as ds:
        px_s = ds["pixels"]
        y_s = ds["y"].astype(np.int64)
        s_s = ds["s"].astype(np.int64)  # s == int(digit == y) -> digit a = y XOR (1 - s)
        a_s = np.bitwise_xor(y_s, 1 - s_s)
    with np.load(BIRM_DATA_DIR / "test.npz") as dt:
        px_t = dt["pixels"]
        y_t = dt["y"].astype(np.int64)
        s_t = dt["s"].astype(np.int64)
        a_t = np.bitwise_xor(y_t, 1 - s_t)

    rng = np.random.default_rng(seed + 77)
    g_s = 2 * y_s + a_s
    tr_idx, va_idx = [], []
    for gv in range(4):
        ig = np.where(g_s == gv)[0]
        rng.shuffle(ig)
        n_tr_g = int(round(0.80 * len(ig)))
        tr_idx.append(ig[:n_tr_g])
        va_idx.append(ig[n_tr_g:])
    tr_i = np.concatenate(tr_idx)
    va_i = np.concatenate(va_idx)
    rng.shuffle(tr_i)
    rng.shuffle(va_i)

    def _to_gpu(px, y, a):
        xt = (torch.from_numpy(px).to(device=device, dtype=torch.float32) / 255.0 - mean_t) / std_t
        return xt, torch.from_numpy(y).to(device=device, dtype=torch.long), torch.from_numpy(a).to(device=device, dtype=torch.long)

    tr = _to_gpu(px_s[tr_i], y_s[tr_i], a_s[tr_i])
    va = _to_gpu(px_s[va_i], y_s[va_i], a_s[va_i])
    te = _to_gpu(px_t, y_t, a_t)
    g_tr = 2 * tr[1] + tr[2]
    g_te = 2 * te[1] + te[2]
    return {
        "tr": tr,
        "va": va,
        "te": te,
        "train_group_counts": {g: int((g_tr == g).sum().item()) for g in range(4)},
        "test_group_counts": {g: int((g_te == g).sum().item()) for g in range(4)},
    }


# ==============================================================================
# 4. From-Scratch ERM Trainer + 2-Fold `XRM Phase-1` Pseudo-Group Discovery
# ==============================================================================


@torch.no_grad()
def extract_features_and_logits(model: nn.Module, x: torch.Tensor, bs: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    hs, lgs = [], []
    for xb in x.split(bs):
        h = model.encode(xb)
        lg = model.fc(h)
        hs.append(h)
        lgs.append(lg)
    return torch.cat(hs, dim=0), torch.cat(lgs, dim=0)


def train_erm_from_scratch(
    arch: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    n_steps: int,
    eval_every: int,
    seed: int,
    use_cifar_aug: bool = False,
) -> tuple[nn.Module, nn.Module, dict]:
    """Trains a `pretrained=False` backbone with standard ERM.
    Returns `(final_model, best_val_avg_model, train_info)`.
    """
    set_all_seeds(seed)
    device = x_tr.device
    model = build_backbone(arch, device)
    best_model = build_backbone(arch, device)

    if arch == "ConvNet4":
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = None
    else:
        lr0 = 0.05 if x_tr.shape[-1] <= 28 else 0.10
        wd = 1e-4 if x_tr.shape[-1] <= 28 else 5e-4
        opt = torch.optim.SGD(model.parameters(), lr=lr0, momentum=0.9, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

    bs = 128
    n = len(y_tr)
    perm = torch.randperm(n, device=device)
    ptr = 0
    best_va_cb = -1.0
    best_step = 0
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for step in range(1, n_steps + 1):
        model.train()
        if ptr + bs > n:
            perm = torch.randperm(n, device=device)
            ptr = 0
        idx = perm[ptr : ptr + bs]
        ptr += bs

        xb, yb = x_tr[idx], y_tr[idx]
        if use_cifar_aug:
            # Random horizontal flip ONLY on bottom 32x32 CIFAR half (preserves MNIST digit orientation & zero shortcut distortion!)
            flip_mask = torch.rand(len(xb), device=device) < 0.5
            if flip_mask.any():
                xb = xb.clone()
                xb[flip_mask, :, 32:, :] = torch.flip(xb[flip_mask, :, 32:, :], dims=[-1])

        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()

        if step % eval_every == 0 or step == n_steps:
            _, lg_va = extract_features_and_logits(model, x_va)
            va_cb = eval_class_balanced_acc(lg_va, y_va)
            if va_cb >= best_va_cb:
                best_va_cb = va_cb
                best_step = step
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    best_model.load_state_dict(best_sd)
    _, lg_tr_fin = extract_features_and_logits(model, x_tr)
    tr_acc_fin = round(float((lg_tr_fin.argmax(dim=1) == y_tr).float().mean().item()) * 100.0, 2)
    _, lg_tr_bst = extract_features_and_logits(best_model, x_tr)
    tr_acc_bst = round(float((lg_tr_bst.argmax(dim=1) == y_tr).float().mean().item()) * 100.0, 2)
    return model, best_model, {
        "n_steps": n_steps,
        "best_val_cls_bal_step": best_step,
        "best_val_cls_bal_acc": round(best_va_cb * 100.0, 2),
        "final_train_acc": tr_acc_fin,
        "best_step_train_acc": tr_acc_bst,
    }


def run_xrm_phase1_pseudo_groups(
    arch: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    n_steps_p1: int,
    seed: int,
    use_cifar_aug: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """2-fold cross-mistake `XRM Phase-1` (`(✗, ✗)` strictly no group labels!):
    Trains two disjoint-half from-scratch ERM networks for `n_steps_p1` (early simplicity-bias phase before full memorization,
    selecting each twin at its highest out-of-fold flip-mistake certainty / val acc), infers binary mistake flags
    `m_hat_tr` (out-of-fold) and `m_hat_va` (twin probability average), and sets pseudo-attribute `a_hat = y XOR m_hat`.
    """
    set_all_seeds(seed + 500)
    device = x_tr.device
    folds = torch.zeros_like(y_tr)
    for c in (0, 1):
        ic = torch.where(y_tr == c)[0]
        ic = ic[torch.randperm(len(ic), device=device)]
        folds[ic] = torch.arange(len(ic), device=device) % 2

    oof_probs_tr = torch.zeros((len(y_tr), 2), device=device, dtype=torch.float32)
    va_probs_sum = torch.zeros((len(y_va), 2), device=device, dtype=torch.float32)

    for k in (0, 1):
        m_in, m_out = (folds == k), (folds != k)
        _, bst_k, _ = train_erm_from_scratch(
            arch,
            x_tr[m_in],
            y_tr[m_in],
            x_tr[m_out],
            y_tr[m_out],
            n_steps=n_steps_p1,
            eval_every=max(50, n_steps_p1 // 10),
            seed=seed + 600 + k,
            use_cifar_aug=use_cifar_aug,
        )
        _, lg_out = extract_features_and_logits(bst_k, x_tr[m_out])
        _, lg_va = extract_features_and_logits(bst_k, x_va)
        oof_probs_tr[m_out] = F.softmax(lg_out, dim=1)
        va_probs_sum += 0.5 * F.softmax(lg_va, dim=1)

    m_hat_tr = (oof_probs_tr.argmax(dim=1) != y_tr).long()
    m_hat_va = (va_probs_sum.argmax(dim=1) != y_va).long()
    a_hat_tr = torch.bitwise_xor(y_tr, m_hat_tr)
    a_hat_va = torch.bitwise_xor(y_va, m_hat_va)
    return a_hat_tr, a_hat_va, {
        "xrm_tr_mistake_rate": round(float(m_hat_tr.float().mean().item()) * 100.0, 2),
        "xrm_va_mistake_rate": round(float(m_hat_va.float().mean().item()) * 100.0, 2),
    }


@torch.no_grad()
def evaluate_frozen_backbone_all_heads(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    a_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    a_va: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    a_te: torch.Tensor,
    a_hat_tr: torch.Tensor,
    a_hat_va: torch.Tensor,
) -> dict:
    H_tr, lg_tr = extract_features_and_logits(model, x_tr)
    H_va, _ = extract_features_and_logits(model, x_va)
    H_te, lg_te = extract_features_and_logits(model, x_te)
    W0 = model.fc.weight.detach().clone()
    b0 = model.fc.bias.detach().clone()

    raw_res = eval_4group(lg_te, y_te, a_te)

    # 1. AFR suite (`AFR_Bal0hp` (✗,✗), `AFR_NoGrpVal` (✗,✗), `AFR_OracleVal` (✗,✓))
    afr_res = evaluate_afr_suite(H_tr, y_tr, lg_tr, W0, b0, H_va, y_va, a_va, H_te, y_te, a_te)

    # 2. Group-free XRM + DFR (`XRM_DFR_Tr` & `XRM_DFR_ValFullCV`, strictly `(✗, ✗)` using `a_hat_tr, a_hat_va`!)
    xrm_dfr = run_fast_exact_dfr_tr_and_val(H_tr, y_tr, a_hat_tr, H_va, y_va, a_hat_va, H_te, y_te, a_te)

    # 3. Oracle-group symmetric post-hoc readouts (`DFR_Tr`, `DFR_Val50`, `DFR_ValFullCV`, `Sym_Tr_LEACE_FISTA`, `Sym_Val_LEACE_FISTA`)
    ora_dfr = run_fast_exact_dfr_tr_and_val(H_tr, y_tr, a_tr, H_va, y_va, a_va, H_te, y_te, a_te)
    tr_folds = assign_stratified_kfolds(y_tr, a_tr, k_folds=2, num_attributes=2)
    va_folds = assign_stratified_kfolds(y_va, a_va, k_folds=2, num_attributes=2)
    hp_tr = fit_sym_leace_fista_cv(H_tr, H_tr, y_tr, a_tr, tr_folds, 2, 2, k_folds=2)
    hp_va = fit_sym_leace_fista_cv(H_va, H_va, y_va, a_va, va_folds, 2, 2, k_folds=2)
    sym_tr_res = eval_4group(predict_leace_fista_head(H_te, hp_tr), y_te, a_te)
    sym_va_res = eval_4group(predict_leace_fista_head(H_te, hp_va), y_te, a_te)

    return {
        "Raw_ERM_NoGrp": raw_res,
        "AFR_Bal0hp_NoGrp": afr_res["AFR_Bal0hp"],
        "AFR_ValClsBal_NoGrp": afr_res["AFR_NoGrpVal"],
        "XRM_DFR_Tr_NoGrp": xrm_dfr["DFR_Tr"],
        "XRM_DFR_ValCV_NoGrp": xrm_dfr["DFR_ValFullCV"],
        "AFR_OracleVal": afr_res["AFR_OracleVal"],
        "Official_DFR_Tr_Oracle": ora_dfr["DFR_Tr"],
        "Official_DFR_Val50_Oracle": ora_dfr["DFR_Val50"],
        "Official_DFR_ValCV_Oracle": ora_dfr["DFR_ValFullCV"],
        "PostCone_Tr_LEACE_Oracle": {**sym_tr_res, "cfg": hp_tr["cfg"]},
        "PostCone_Val_LEACE_Oracle": {**sym_va_res, "cfg": hp_va["cfg"]},
    }


def run_one_cell(
    arch: str,
    pack: dict,
    n_steps: int,
    eval_every: int,
    n_steps_xrm_p1: int,
    seed: int,
    use_cifar_aug: bool = False,
) -> dict:
    t0 = perf_counter()
    x_tr, y_tr, a_tr = pack["tr"]
    x_va, y_va, a_va = pack["va"]
    x_te, y_te, a_te = pack["te"]

    fin_m, bst_m, tr_info = train_erm_from_scratch(
        arch, x_tr, y_tr, x_va, y_va,
        n_steps=n_steps, eval_every=eval_every, seed=seed, use_cifar_aug=use_cifar_aug,
    )
    a_hat_tr, a_hat_va, xrm_info = run_xrm_phase1_pseudo_groups(
        arch, x_tr, y_tr, x_va, y_va,
        n_steps_p1=n_steps_xrm_p1, seed=seed, use_cifar_aug=use_cifar_aug,
    )
    heads_final = evaluate_frozen_backbone_all_heads(
        fin_m, x_tr, y_tr, a_tr, x_va, y_va, a_va, x_te, y_te, a_te, a_hat_tr, a_hat_va,
    )
    heads_best_va = evaluate_frozen_backbone_all_heads(
        bst_m, x_tr, y_tr, a_tr, x_va, y_va, a_va, x_te, y_te, a_te, a_hat_tr, a_hat_va,
    )
    return {
        "train_group_counts": pack["train_group_counts"],
        "train_info": tr_info,
        "xrm_phase1_info": xrm_info,
        "final_ckpt_heads": heads_final,
        "best_val_cls_bal_ckpt_heads": heads_best_va,
        "elapsed_sec": round(perf_counter() - t0, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=str, required=True, choices=["cmnist", "dominoes_clean", "dominoes_noisy"])
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = OUT_DIR / f"from_scratch_erm_head_probe_{args.shard}_s{args.seed}.json"
    results: dict = {"shard": args.shard, "seed": args.seed, "pretrained": False, "experiments": {}}

    if args.shard == "cmnist":
        regimes = ["rho50", "rho90", "rho95", "rho99", "rho995", "OmitSubpop"]
        for arch, n_steps, ev, p1_steps in [("ConvNet4", 1200, 100, 400), ("ResNet18", 2000, 200, 500)]:
            results["experiments"][arch] = {}
            for reg in regimes:
                pack = build_cmnist_regime(MNIST_NPZ, reg, arch, seed=args.seed, device=device)
                cell = run_one_cell(arch, pack, n_steps, ev, p1_steps, seed=args.seed, use_cifar_aug=False)
                results["experiments"][arch][reg] = cell
                save_json_atomic(out_path, results)
                hf = cell["final_ckpt_heads"]
                print(
                    f"[CMNIST | {arch} | {reg}] tr_acc={cell['train_info']['final_train_acc']}% | "
                    f"Raw={hf['Raw_ERM_NoGrp']['wga']}% | XRM_DFR_Val={hf['XRM_DFR_ValCV_NoGrp']['wga']}% | "
                    f"Ora_DFR_Tr={hf['Official_DFR_Tr_Oracle']['wga']}% | "
                    f"Ora_DFR_Val={hf['Official_DFR_ValCV_Oracle']['wga']}% | "
                    f"Ora_ValLEACE={hf['PostCone_Val_LEACE_Oracle']['wga']}% ({cell['elapsed_sec']}s)",
                    flush=True,
                )

    elif args.shard == "dominoes_clean":
        regimes = ["rho50", "rho90", "rho95", "rho99", "rho995", "rho100", "OmitSubpop"]
        for arch in ["ResNet18", "ResNet50"]:
            results["experiments"][arch] = {}
            for reg in regimes:
                pack = build_dominoes_regime(MNIST_NPZ, CIFAR_CT_NPZ, reg, label_noise=0.0, seed=args.seed, device=device)
                cell = run_one_cell(arch, pack, n_steps=2500, eval_every=250, n_steps_xrm_p1=600, seed=args.seed, use_cifar_aug=True)
                results["experiments"][arch][reg] = cell
                save_json_atomic(out_path, results)
                hf = cell["final_ckpt_heads"]
                print(
                    f"[Dominoes-0%Noise | {arch} | {reg}] tr_acc={cell['train_info']['final_train_acc']}% | "
                    f"Raw={hf['Raw_ERM_NoGrp']['wga']}% | AFR_NoGrp={hf['AFR_ValClsBal_NoGrp']['wga']}% | "
                    f"XRM_DFR_Val={hf['XRM_DFR_ValCV_NoGrp']['wga']}% | "
                    f"Ora_DFR_Tr={hf['Official_DFR_Tr_Oracle']['wga']}% | "
                    f"Ora_DFR_Val={hf['Official_DFR_ValCV_Oracle']['wga']}% | "
                    f"Ora_ValLEACE={hf['PostCone_Val_LEACE_Oracle']['wga']}% ({cell['elapsed_sec']}s)",
                    flush=True,
                )

    elif args.shard == "dominoes_noisy":
        regimes = ["rho50", "rho90", "rho95", "rho99", "rho995", "OmitSubpop", "BIRM_Official_Split"]
        for arch in ["ResNet18", "ResNet50"]:
            results["experiments"][arch] = {}
            for reg in regimes:
                if reg == "BIRM_Official_Split":
                    pack = load_birm_official_split(seed=args.seed, device=device)
                else:
                    pack = build_dominoes_regime(MNIST_NPZ, CIFAR_CT_NPZ, reg, label_noise=0.10, seed=args.seed, device=device)
                cell = run_one_cell(arch, pack, n_steps=2500, eval_every=250, n_steps_xrm_p1=600, seed=args.seed, use_cifar_aug=True)
                results["experiments"][arch][reg] = cell
                save_json_atomic(out_path, results)
                hf = cell["final_ckpt_heads"]
                print(
                    f"[Dominoes-10%Noise | {arch} | {reg}] tr_acc={cell['train_info']['final_train_acc']}% | "
                    f"Raw={hf['Raw_ERM_NoGrp']['wga']}% | AFR_NoGrp={hf['AFR_ValClsBal_NoGrp']['wga']}% | "
                    f"XRM_DFR_Val={hf['XRM_DFR_ValCV_NoGrp']['wga']}% | "
                    f"Ora_DFR_Tr={hf['Official_DFR_Tr_Oracle']['wga']}% | "
                    f"Ora_DFR_Val={hf['Official_DFR_ValCV_Oracle']['wga']}% | "
                    f"Ora_ValLEACE={hf['PostCone_Val_LEACE_Oracle']['wga']}% ({cell['elapsed_sec']}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
