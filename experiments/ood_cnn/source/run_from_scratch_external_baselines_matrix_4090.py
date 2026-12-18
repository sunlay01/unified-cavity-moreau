"""Official From-Scratch External Baselines x 11 Classifier-Head Refitting Matrix (`run_from_scratch_external_baselines_matrix_4090.py`).

Line-by-line faithful implementations verified directly against the official authors' PyTorch repositories:
  1. `LfF` (Nam et al., NeurIPS 2020; `kakaoenterprise/Learning-Debiased-Disentangled` & `iwhwang/SelecMix`):
     - Dual from-scratch backbones `(model_d, model_b)`, `Adam(lr=1e-3, wd=1e-4)`, `GeneralizedCELoss(q=0.7)`,
       per-sample `EMA(alpha=0.7)` normalized class-wise by `max_loss(c)`, `w = loss_b / (loss_b + loss_d + 1e-8)`.
  2. `BiasEnsemble` (`LfF+BE`, Lee et al., AAAI 2023; `kakaoenterprise/BiasEnsemble/learner.py:L426-L672`):
     - Pretrains `M=5` independent `GCE(q=0.7)` biased models from scratch (early `20%` iterations, each saved at best val acc),
       flags `pseudo_align` (`mask_index = 1`) where `>= 3/5` models assign `p(y|x) > 0.99` (with fallback threshold `0.90`
       under label noise if `< 32` samples pass `0.99`), then trains `model_b` strictly on `pseudo_align` samples + `LfF` `model_d`.
  3. `DisEnt` (`DFA`, Lee et al., NeurIPS 2021 Oral; `kakaoenterprise/Learning-Debiased-Disentangled/learner.py:L413-L577`):
     - Dual from-scratch encoders `(model_l, model_b)` with `2D`-dim heads `fc_l, fc_b`; stop-grad cross-routing
       `z_conflict = [z_l, z_b.detach()]`, `z_align = [z_l.detach(), z_b]`; after `curr_step = 0.4 * n_steps`,
       latent feature swapping `z_b_swap = z_b[perm], y_swap = y[perm]` (`lambda_swap=1.0`, `lambda_align=5.0` for 1-2% conflict,
       `1.0` for 0.5%/5% conflict, `StepLR(gamma=0.5)` after `curr_step`).
     - Evaluated BOTH on `DisEnt_1xEnc` (`z_l` `1D`-dim, strict dimension parity!) AND `DisEnt_2xConcat` (`[z_l; z_b]` `2D`-dim + official `fc_l` raw head!).
  4. `SelecMix` (`LfF + SelecMix`, Hwang et al., NeurIPS 2022; `iwhwang/SelecMix/learner.py:L298-L435` & `configs/l_ours.cfg`):
     - Auxiliary contrastive network `model_c` (`SupCon` backbone + 2-layer MLP `D -> D -> 128` L2-normalized head) trained with
       `SupConLoss(temp=0.2, q=0.7, GSC=True)`; macro-batch `4 * bs` cosine similarity pairing (`50%` intra-class `argmin sim`,
       `50%` inter-class `argmax sim`); `lam ~ 0.5 * Beta(1, 1)`, `x_mix = lam * x + (1 - lam) * x[mix_idx]`,
       official one-sided label weight `lam_a = 0, lam_b = 1 - lam` on `y[mix_idx]`, `loss = 1.0 * loss_d_lff + loss_b_gce + 0.1 * mix_loss_d`.
  5. `SIFER` (`SiFeR`, Tiwari & Shenoy, ICML 2023; `google-research/sifer/learning/algorithms.py:L199-L320` & `models/networks.py:L206-L287`):
     - `ConvAux` probe attached at `aux_pos = 1` (`layer1` / `conv1`), `aux_depth = 2` `BasicBlock`s of width `256`
       with `apply_skip = False` on block 0; 3 optimizers: `aux_opt` (`SGD momentum=0.9`) every step on `CE(aux(x), y)`,
       `forget_opt` (`SGD momentum=0.0, wd=0.0` on `conv1..layer1`) every `forget_after_iters = 5` steps on uniform soft-target CE `[0.5, 0.5]`,
       and `main_opt` (`SGD momentum=0.9` + cosine lr) on `CE(net(x), y)`.
  6. `XRM_E2E` (Pezeshki et al., ICML 2024; `facebookresearch/XRM/algorithms.py:L69-L139`):
     - Phase-1 Twin from-scratch networks trained with class-balanced CE (`sum_c mean_{y=c} CE`) and cumulative Bernoulli dynamic
       label flips `flip = Bernoulli((p_ho - 0.5) * 2)`, `cross_mistakes = (pred_a != y) | (pred_b != y)` -> `m_hat_tr, m_hat_va`;
       Phase-2 fresh from-scratch `GroupDRO` (`eta = 0.01`, `q_g *= exp(eta * L_g)`) over `(y, m_hat_tr)`, selecting best checkpoint
       strictly by pseudo-group `(y_va, m_hat_va)` `Val WGA` (`(✗, ✗)`!).
  7. `Oracle_GroupDRO_E2E` `(✓, ✓)` (Sagawa et al., ICLR 2020):
     - Fresh from-scratch `GroupDRO` (`eta = 0.01`) using ground-truth oracle groups `(y_tr, a_tr)` and oracle `Val WGA` checkpoint selection.

Every trained backbone is then frozen and evaluated identically across all 11 classifier-head refitting methods (`Raw`, `AFR_Bal0hp`,
`AFR_ValClsBal`, `XRM_DFR_Tr`, `XRM_DFR_ValCV` | `AFR_OracleVal`, `Official_DFR_Tr`, `Official_DFR_Val50`, `Official_DFR_ValCV`,
`PostCone_Tr_LEACE`, `PostCone_Val_LEACE`) under strict 4-Group Worst-Group Accuracy (`wga`).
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


from resnet18_pure import BasicBlock, conv3x3
from run_from_scratch_erm_head_probe_4090 import (
    CIFAR_CT_NPZ,
    MNIST_NPZ,
    OUT_DIR,
    build_backbone,
    build_cmnist_regime,
    build_dominoes_regime,
    eval_4group,
    eval_class_balanced_acc,
    evaluate_afr_suite,
    extract_features_and_logits,
    run_fast_exact_dfr_tr_and_val,
    save_json_atomic,
    set_all_seeds,
)
from symmetric_readout_lib import (
    assign_stratified_kfolds,
    eval_metrics_general,
    fit_sym_leace_fista_cv,
    predict_leace_fista_head,
)


# ==============================================================================
# 0. Shared Generic Feature-Matrix Head-Refitting Evaluator (Supports 1D & 2D DisEnt!)
# ==============================================================================


@torch.no_grad()
def evaluate_feature_pack_all_heads(
    H_tr: torch.Tensor,
    lg_tr_raw: torch.Tensor,
    H_va: torch.Tensor,
    H_te: torch.Tensor,
    lg_te_raw: torch.Tensor,
    W0: torch.Tensor,
    b0: torch.Tensor,
    y_tr: torch.Tensor,
    a_tr: torch.Tensor,
    y_va: torch.Tensor,
    a_va: torch.Tensor,
    y_te: torch.Tensor,
    a_te: torch.Tensor,
    a_hat_tr: torch.Tensor,
    a_hat_va: torch.Tensor,
) -> dict:
    raw_res = eval_4group(lg_te_raw, y_te, a_te)
    afr_res = evaluate_afr_suite(H_tr, y_tr, lg_tr_raw, W0, b0, H_va, y_va, a_va, H_te, y_te, a_te)
    xrm_dfr = run_fast_exact_dfr_tr_and_val(H_tr, y_tr, a_hat_tr, H_va, y_va, a_hat_va, H_te, y_te, a_te)
    ora_dfr = run_fast_exact_dfr_tr_and_val(H_tr, y_tr, a_tr, H_va, y_va, a_va, H_te, y_te, a_te)

    tr_folds = assign_stratified_kfolds(y_tr, a_tr, k_folds=2, num_attributes=2)
    va_folds = assign_stratified_kfolds(y_va, a_va, k_folds=2, num_attributes=2)
    hp_tr = fit_sym_leace_fista_cv(H_tr, H_tr, y_tr, a_tr, tr_folds, 2, 2, k_folds=2)
    hp_va = fit_sym_leace_fista_cv(H_va, H_va, y_va, a_va, va_folds, 2, 2, k_folds=2)
    sym_tr_res = eval_4group(predict_leace_fista_head(H_te, hp_tr), y_te, a_te)
    sym_va_res = eval_4group(predict_leace_fista_head(H_te, hp_va), y_te, a_te)

    return {
        "Raw_E2E_NoGrp": raw_res,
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


@torch.no_grad()
def evaluate_single_backbone_all_heads(
    model: nn.Module,
    pack: dict,
    a_hat_tr: torch.Tensor,
    a_hat_va: torch.Tensor,
) -> dict:
    x_tr, y_tr, a_tr = pack["tr"]
    x_va, y_va, a_va = pack["va"]
    x_te, y_te, a_te = pack["te"]
    H_tr, lg_tr = extract_features_and_logits(model, x_tr)
    H_va, _ = extract_features_and_logits(model, x_va)
    H_te, lg_te = extract_features_and_logits(model, x_te)
    W0 = model.fc.weight.detach().clone()
    b0 = model.fc.bias.detach().clone()
    return evaluate_feature_pack_all_heads(
        H_tr, lg_tr, H_va, H_te, lg_te, W0, b0,
        y_tr, a_tr, y_va, a_va, y_te, a_te, a_hat_tr, a_hat_va,
    )


def augment_dominoes_bottom(xb: torch.Tensor, use_cifar_aug: bool) -> torch.Tensor:
    if not use_cifar_aug:
        return xb
    flip_mask = torch.rand(len(xb), device=xb.device) < 0.5
    if flip_mask.any():
        xb = xb.clone()
        xb[flip_mask, :, 32:, :] = torch.flip(xb[flip_mask, :, 32:, :], dims=[-1])
    return xb


# ==============================================================================
# 1. Official Shared Components for `LfF`, `BiasEnsemble`, `DisEnt`, `SelecMix`
# ==============================================================================


class OfficialEMA:
    """Exact `EMA` from `Learning-Debiased-Disentangled/util.py` & `SelecMix/util.py`."""

    def __init__(self, label: torch.Tensor, num_classes: int = 2, alpha: float = 0.7):
        self.label = label.clone()
        self.alpha = alpha
        self.parameter = torch.zeros(label.size(0), device=label.device, dtype=torch.float32)
        self.updated = torch.zeros(label.size(0), device=label.device, dtype=torch.float32)
        self.num_classes = num_classes

    @torch.no_grad()
    def update(self, data: torch.Tensor, index: torch.Tensor) -> None:
        self.parameter[index] = (
            self.alpha * self.parameter[index] + (1.0 - self.alpha * self.updated[index]) * data.detach()
        )
        self.updated[index] = 1.0

    @torch.no_grad()
    def class_normalized_weights(self, index: torch.Tensor, label_batch: torch.Tensor, other_ema: "OfficialEMA") -> torch.Tensor:
        loss_self = self.parameter[index].clone()
        loss_other = other_ema.parameter[index].clone()
        for c in range(self.num_classes):
            ci = torch.where(label_batch == c)[0]
            if len(ci) > 0:
                m_self = float(self.parameter[self.label == c].max().item()) + 1e-8
                m_other = float(other_ema.parameter[other_ema.label == c].max().item()) + 1e-8
                loss_self[ci] /= m_self
                loss_other[ci] /= m_other
        # other_ema is `ema_b`, self is `ema_d` -> w = loss_b / (loss_b + loss_d + 1e-8)
        return loss_other / (loss_other + loss_self + 1e-8)


def official_gce_loss(logits: torch.Tensor, targets: torch.Tensor, q: float = 0.7) -> torch.Tensor:
    """Exact `GeneralizedCELoss` from `module/loss.py:L56-L73`."""
    p = F.softmax(logits, dim=1)
    yg = torch.gather(p, 1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-7, max=1.0)
    loss_weight = (yg.detach() ** q) * q
    return F.cross_entropy(logits, targets, reduction="none") * loss_weight


def official_gsc_supcon_loss(feat_norm: torch.Tensor, labels: torch.Tensor, temp: float = 0.2, q: float = 0.7) -> torch.Tensor:
    """Exact `SupConLoss(temp=0.2, q=0.7, GSC=True)` from `SelecMix/module/loss.py:L9-L54`."""
    bsz = feat_norm.shape[0]
    idx = labels.unsqueeze(0)
    label_mask = (idx.T == idx).float()
    sim = (feat_norm @ feat_norm.T) / temp
    logits_max, _ = torch.max(sim, dim=1, keepdim=True)
    logits = sim - logits_max.detach()
    logits_mask = 1.0 - torch.eye(bsz, device=feat_norm.device, dtype=feat_norm.dtype)
    mask = label_mask * logits_mask

    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-9)
    py = torch.exp(log_prob.detach()).clamp(min=1e-7, max=1.0)
    loss_weight = (py ** q) * q
    log_prob = loss_weight * log_prob

    sum_mask = mask.sum(dim=1).clamp(min=1.0)
    mean_log_prob_pos = (mask * log_prob).sum(dim=1) / sum_mask
    return -mean_log_prob_pos.mean()


# ==============================================================================
# 2. Baseline 1 (`LfF`) & Baseline 2 (`BiasEnsemble / LfF+BE`)
# ==============================================================================


def train_lff_or_be(
    arch: str,
    pack: dict,
    n_steps: int,
    eval_every: int,
    seed: int,
    use_cifar_aug: bool,
    use_bias_ensemble: bool,
) -> tuple[nn.Module, nn.Module, dict]:
    set_all_seeds(seed)
    x_tr, y_tr, _ = pack["tr"]
    x_va, y_va, _ = pack["va"]
    device = x_tr.device
    n = len(y_tr)
    bs = 128

    pseudo_align_mask = torch.ones(n, dtype=torch.bool, device=device)
    be_info = {}

    if use_bias_ensemble:
        # Official `pretrain_b_ensemble_best` (`BiasEnsemble/learner.py:L426-L560`): 5 GCE models, early 20% steps
        be_iters = max(1, n_steps // 5)
        be_ev = max(1, be_iters // 4)
        gt_probs = []
        for mi in range(5):
            set_all_seeds(seed + 100 + mi)
            mb = build_backbone(arch, device)
            opt_mb = torch.optim.Adam(mb.parameters(), lr=1e-3, weight_decay=1e-4)
            best_va = -1.0
            best_sd = {k: v.detach().clone() for k, v in mb.state_dict().items()}
            perm = torch.randperm(n, device=device)
            ptr = 0
            for st in range(1, be_iters + 1):
                mb.train()
                if ptr + bs > n:
                    perm = torch.randperm(n, device=device)
                    ptr = 0
                idx = perm[ptr : ptr + bs]
                ptr += bs
                xb = augment_dominoes_bottom(x_tr[idx], use_cifar_aug)
                opt_mb.zero_grad(set_to_none=True)
                loss_mb = official_gce_loss(mb(xb), y_tr[idx], q=0.7).mean()
                loss_mb.backward()
                opt_mb.step()
                if st % be_ev == 0 or st == be_iters:
                    _, lg_v = extract_features_and_logits(mb, x_va)
                    va_acc = float((lg_v.argmax(dim=1) == y_va).float().mean().item())
                    if va_acc >= best_va:
                        best_va = va_acc
                        best_sd = {k: v.detach().clone() for k, v in mb.state_dict().items()}
            mb.load_state_dict(best_sd)
            _, lg_tr_m = extract_features_and_logits(mb, x_tr)
            p_tr_m = F.softmax(lg_tr_m, dim=1)[torch.arange(n, device=device), y_tr]
            gt_probs.append(p_tr_m)

        prob_stack = torch.stack(gt_probs, dim=0)  # [5, N]
        agree_99 = (prob_stack > 0.99).long().sum(dim=0) >= 3
        if int(agree_99.sum().item()) >= 32:
            pseudo_align_mask = agree_99
            thr_used = 0.99
        else:
            agree_90 = (prob_stack > 0.90).long().sum(dim=0) >= 3
            if int(agree_90.sum().item()) >= 32:
                pseudo_align_mask = agree_90
                thr_used = 0.90
            else:
                med = float(prob_stack.mean(dim=0).median().item())
                pseudo_align_mask = prob_stack.mean(dim=0) >= med
                thr_used = round(med, 4)
        be_info = {
            "pseudo_align_count": int(pseudo_align_mask.sum().item()),
            "threshold_used": thr_used,
        }

    set_all_seeds(seed)
    model_d = build_backbone(arch, device)
    model_b = build_backbone(arch, device)
    best_model_d = build_backbone(arch, device)
    opt_d = torch.optim.Adam(model_d.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_b = torch.optim.Adam(model_b.parameters(), lr=1e-3, weight_decay=1e-4)

    ema_d = OfficialEMA(y_tr, num_classes=2, alpha=0.7)
    ema_b = OfficialEMA(y_tr, num_classes=2, alpha=0.7)

    perm = torch.randperm(n, device=device)
    ptr = 0
    best_va_cb, best_step = -1.0, 0
    best_sd = {k: v.detach().clone() for k, v in model_d.state_dict().items()}

    for step in range(1, n_steps + 1):
        model_d.train()
        model_b.train()
        if ptr + bs > n:
            perm = torch.randperm(n, device=device)
            ptr = 0
        idx = perm[ptr : ptr + bs]
        ptr += bs
        xb = augment_dominoes_bottom(x_tr[idx], use_cifar_aug)
        yb = y_tr[idx]

        lg_d = model_d(xb)
        lg_b = model_b(xb)
        ld_raw = F.cross_entropy(lg_d, yb, reduction="none")
        lb_raw = F.cross_entropy(lg_b, yb, reduction="none")

        ema_d.update(ld_raw, idx)
        ema_b.update(lb_raw, idx)
        w = ema_d.class_normalized_weights(idx, yb, ema_b)

        loss_d = (ld_raw * w).mean()
        if use_bias_ensemble:
            m_al = pseudo_align_mask[idx]
            loss_b = lb_raw[m_al].mean() if m_al.any() else official_gce_loss(lg_b, yb, q=0.7).mean()
        else:
            loss_b = official_gce_loss(lg_b, yb, q=0.7).mean()

        loss = loss_d + loss_b
        opt_d.zero_grad(set_to_none=True)
        opt_b.zero_grad(set_to_none=True)
        loss.backward()
        opt_d.step()
        opt_b.step()

        if step % eval_every == 0 or step == n_steps:
            _, lg_va = extract_features_and_logits(model_d, x_va)
            va_cb = eval_class_balanced_acc(lg_va, y_va)
            if va_cb >= best_va_cb:
                best_va_cb = va_cb
                best_step = step
                best_sd = {k: v.detach().clone() for k, v in model_d.state_dict().items()}

    best_model_d.load_state_dict(best_sd)
    _, lg_tr_fin = extract_features_and_logits(model_d, x_tr)
    tr_acc = round(float((lg_tr_fin.argmax(dim=1) == y_tr).float().mean().item()) * 100.0, 2)
    return model_d, best_model_d, {"best_val_step": best_step, "final_train_acc": tr_acc, **be_info}


# ==============================================================================
# 3. Baseline 3 (`DisEnt / DFA`, NeurIPS 2021 Oral)
# ==============================================================================


class DisEntDualModel(nn.Module):
    """Exact `DisEnt` dual encoder `(enc_l, enc_b)` + `2D` classifiers `(fc_l, fc_b)`."""

    def __init__(self, arch: str, device: torch.device):
        super().__init__()
        self.enc_l = build_backbone(arch, device)
        self.enc_b = build_backbone(arch, device)
        d_feat = self.enc_l.fc.in_features
        self.d_feat = d_feat
        self.fc_l = nn.Linear(2 * d_feat, 2).to(device)
        self.fc_b = nn.Linear(2 * d_feat, 2).to(device)

    @torch.no_grad()
    def extract_both(self, x: torch.Tensor, bs: int = 512) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.eval()
        zls, zbs, lgs = [], [], []
        for xb in x.split(bs):
            zl = self.enc_l.encode(xb)
            zb = self.enc_b.encode(xb)
            zc = torch.cat([zl, zb], dim=1)
            lg = self.fc_l(zc)
            zls.append(zl)
            zbs.append(zb)
            lgs.append(lg)
        return torch.cat(zls, dim=0), torch.cat(zbs, dim=0), torch.cat(lgs, dim=0)


def train_and_eval_disent(
    arch: str,
    regime: str,
    pack: dict,
    n_steps: int,
    eval_every: int,
    seed: int,
    use_cifar_aug: bool,
    a_hat_tr: torch.Tensor,
    a_hat_va: torch.Tensor,
) -> dict:
    """Exact `train_ours` from `kakaoenterprise/Learning-Debiased-Disentangled/learner.py:L413-L577`."""
    t0 = perf_counter()
    set_all_seeds(seed)
    x_tr, y_tr, a_tr = pack["tr"]
    x_va, y_va, a_va = pack["va"]
    x_te, y_te, a_te = pack["te"]
    device = x_tr.device
    n = len(y_tr)
    bs = 128

    # Official `run_cifar10c_ours.sh`: 1pct/2pct -> lr=1e-3, lambda_align=5.0; 0.5pct -> lr=5e-4, lambda_align=1.0; 5pct -> lr=1e-3, lambda_align=1.0
    lr0 = 5e-4 if regime == "rho995" else 1e-3
    lam_align = 5.0 if regime == "rho99" else 1.0
    lam_swap = 1.0
    curr_step = int(round(0.40 * n_steps))

    dual = DisEntDualModel(arch, device)
    opt_l = torch.optim.Adam(list(dual.enc_l.parameters()) + list(dual.fc_l.parameters()), lr=lr0, weight_decay=1e-4)
    opt_b = torch.optim.Adam(list(dual.enc_b.parameters()) + list(dual.fc_b.parameters()), lr=lr0, weight_decay=1e-4)
    ema_d = OfficialEMA(y_tr, num_classes=2, alpha=0.7)
    ema_b = OfficialEMA(y_tr, num_classes=2, alpha=0.7)

    perm = torch.randperm(n, device=device)
    ptr = 0
    best_va_cb, best_step = -1.0, 0
    best_sd = copy.deepcopy(dual.state_dict())

    for step in range(1, n_steps + 1):
        dual.train()
        if ptr + bs > n:
            perm = torch.randperm(n, device=device)
            ptr = 0
        idx = perm[ptr : ptr + bs]
        ptr += bs
        xb = augment_dominoes_bottom(x_tr[idx], use_cifar_aug)
        yb = y_tr[idx]

        zl = dual.enc_l.encode(xb)
        zb = dual.enc_b.encode(xb)
        z_conflict = torch.cat([zl, zb.detach()], dim=1)
        z_align = torch.cat([zl.detach(), zb], dim=1)
        pred_conflict = dual.fc_l(z_conflict)
        pred_align = dual.fc_b(z_align)

        ld_det = F.cross_entropy(pred_conflict, yb, reduction="none").detach()
        lb_det = F.cross_entropy(pred_align, yb, reduction="none").detach()
        ema_d.update(ld_det, idx)
        ema_b.update(lb_det, idx)
        w = ema_d.class_normalized_weights(idx, yb, ema_b)

        loss_dis_c = (F.cross_entropy(pred_conflict, yb, reduction="none") * w).mean()
        loss_dis_a = official_gce_loss(pred_align, yb, q=0.7).mean()
        loss_dis = loss_dis_c + lam_align * loss_dis_a

        if step > curr_step:
            p_sw = torch.randperm(len(yb), device=device)
            zb_sw = zb[p_sw]
            y_sw = yb[p_sw]
            pred_mix_c = dual.fc_l(torch.cat([zl, zb_sw.detach()], dim=1))
            pred_mix_a = dual.fc_b(torch.cat([zl.detach(), zb_sw], dim=1))
            loss_sw_c = (F.cross_entropy(pred_mix_c, yb, reduction="none") * w).mean()
            loss_sw_a = official_gce_loss(pred_mix_a, y_sw, q=0.7).mean()
            loss = loss_dis + lam_swap * (loss_sw_c + lam_align * loss_sw_a)
        else:
            loss = loss_dis

        opt_l.zero_grad(set_to_none=True)
        opt_b.zero_grad(set_to_none=True)
        loss.backward()
        opt_l.step()
        opt_b.step()

        if step == curr_step:
            for g in opt_l.param_groups:
                g["lr"] *= 0.5
            for g in opt_b.param_groups:
                g["lr"] *= 0.5

        if step % eval_every == 0 or step == n_steps:
            _, _, lg_va = dual.extract_both(x_va)
            va_cb = eval_class_balanced_acc(lg_va, y_va)
            if va_cb >= best_va_cb:
                best_va_cb = va_cb
                best_step = step
                best_sd = {k: v.detach().clone() for k, v in dual.state_dict().items()}

    def _eval_dual(m_dual: DisEntDualModel) -> tuple[dict, dict, float]:
        zl_tr, zb_tr, lg_tr_2d = m_dual.extract_both(x_tr)
        zl_va, zb_va, _ = m_dual.extract_both(x_va)
        zl_te, zb_te, lg_te_2d = m_dual.extract_both(x_te)
        tr_acc = round(float((lg_tr_2d.argmax(dim=1) == y_tr).float().mean().item()) * 100.0, 2)

        W_2d = m_dual.fc_l.weight.detach().clone()
        b_2d = m_dual.fc_l.bias.detach().clone()
        D = m_dual.d_feat
        # 1D intrinsic encoder slice (`z_l` only, `fc_l[:, :D]` raw slice -> exact 1x dimension parity!)
        W_1d = W_2d[:, :D].contiguous()
        lg_tr_1d = zl_tr @ W_1d.T + b_2d
        lg_te_1d = zl_te @ W_1d.T + b_2d
        heads_1d = evaluate_feature_pack_all_heads(
            zl_tr, lg_tr_1d, zl_va, zl_te, lg_te_1d, W_1d, b_2d,
            y_tr, a_tr, y_va, a_va, y_te, a_te, a_hat_tr, a_hat_va,
        )
        # Override `Raw_E2E_NoGrp` on 1D report? No — keep `Raw_E2E_NoGrp` on 2D official `[z_l; z_b]` AND report both!
        heads_2d = evaluate_feature_pack_all_heads(
            torch.cat([zl_tr, zb_tr], dim=1), lg_tr_2d,
            torch.cat([zl_va, zb_va], dim=1),
            torch.cat([zl_te, zb_te], dim=1), lg_te_2d,
            W_2d, b_2d,
            y_tr, a_tr, y_va, a_va, y_te, a_te, a_hat_tr, a_hat_va,
        )
        # Give `DisEnt_1xIntrinsic` the official DisEnt `Raw_E2E_NoGrp` (`fc_l([z_l; z_b])`) so its Col-1 Raw isn't artificially zeroed!
        heads_1d["Raw_E2E_NoGrp"] = heads_2d["Raw_E2E_NoGrp"]
        return heads_1d, heads_2d, tr_acc

    h1_fin, h2_fin, tr_acc_fin = _eval_dual(dual)
    best_dual = DisEntDualModel(arch, device)
    best_dual.load_state_dict(best_sd)
    h1_bst, h2_bst, _ = _eval_dual(best_dual)
    el = round(perf_counter() - t0, 2)
    return {
        "DisEnt_1xEnc": {
            "train_info": {"best_val_step": best_step, "final_train_acc": tr_acc_fin},
            "final_ckpt_heads": h1_fin,
            "best_val_ckpt_heads": h1_bst,
            "elapsed_sec": el,
        },
        "DisEnt_2xConcat": {
            "train_info": {"best_val_step": best_step, "final_train_acc": tr_acc_fin},
            "final_ckpt_heads": h2_fin,
            "best_val_ckpt_heads": h2_bst,
            "elapsed_sec": el,
        },
    }


# ==============================================================================
# 4. Baseline 4 (`SelecMix`: `LfF + SelecMix`, NeurIPS 2022)
# ==============================================================================


class SupConAuxWrapper(nn.Module):
    """Exact `SupConResNet` (`SelecMix/module/resnet_big.py:L164-L191`) wrapping our exact backbone architecture."""

    def __init__(self, arch: str, device: torch.device, feat_dim: int = 128):
        super().__init__()
        self.enc = build_backbone(arch, device)
        dim_in = self.enc.fc.in_features
        self.head = nn.Sequential(
            nn.Linear(dim_in, dim_in),
            nn.ReLU(inplace=True),
            nn.Linear(dim_in, feat_dim),
        ).to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.enc.encode(x)), dim=1)


def train_selecmix(
    arch: str,
    pack: dict,
    n_steps: int,
    eval_every: int,
    seed: int,
    use_cifar_aug: bool,
) -> tuple[nn.Module, nn.Module, dict]:
    """Exact `train_lff` with `configs/l_ours.cfg` (`a=0.1, b=1.0, rand=True, tau=0.2, gsc=True, gsc_q=0.7`)
    from `iwhwang/SelecMix/learner.py:L307-L454` & `util.py:L53-L100`.
    Note: `n_steps` counts actual optimizer steps on mini-batch `bs=128` (1.0x identical step budget!),
    grouping every 4 mini-batches into a `512`-sample macro-batch for similarity pairing just like `1024/256 = 4` in `SelecMix`.
    """
    set_all_seeds(seed)
    x_tr, y_tr, _ = pack["tr"]
    x_va, y_va, _ = pack["va"]
    device = x_tr.device
    n = len(y_tr)
    mini_bs = 128
    macro_bs = 512  # 4 * mini_bs (exact 4:1 macro-to-mini ratio of official SelecMix!)

    model_d = build_backbone(arch, device)
    model_b = build_backbone(arch, device)
    model_c = SupConAuxWrapper(arch, device, feat_dim=128)
    best_model_d = build_backbone(arch, device)

    opt_d = torch.optim.Adam(model_d.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_b = torch.optim.Adam(model_b.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_c = torch.optim.Adam(model_c.parameters(), lr=1e-3, weight_decay=1e-4)

    ema_d = OfficialEMA(y_tr, num_classes=2, alpha=0.7)
    ema_b = OfficialEMA(y_tr, num_classes=2, alpha=0.7)
    beta_dist = torch.distributions.beta.Beta(1.0, 1.0)

    perm = torch.randperm(n, device=device)
    ptr = 0
    step = 0
    best_va_cb, best_step = -1.0, 0
    best_sd = {k: v.detach().clone() for k, v in model_d.state_dict().items()}

    eff_macro = min(macro_bs, n)
    while step < n_steps:
        if ptr + eff_macro > n:
            perm = torch.randperm(n, device=device)
            ptr = 0
        m_idx = perm[ptr : ptr + eff_macro]
        ptr += eff_macro

        bx = augment_dominoes_bottom(x_tr[m_idx], use_cifar_aug)
        by = y_tr[m_idx]
        cur_m = len(by)

        # Compute similarity matrix & contradicting pairs on macro-batch (`learner.py:L356-L367`, `util.py:L53-L100`)
        with torch.no_grad():
            model_c.eval()
            z_macro = model_c(bx)
            sim = z_macro @ z_macro.T
            lbl_row = by.unsqueeze(0)
            if float(torch.rand(1).item()) > 0.5:
                # Intra-class minimum similarity (`same y, argmin sim`)
                same_m = (lbl_row.T == lbl_row).float()
                masked_sim = sim * same_m + (1.0 - same_m) * 10.0
                mix_partner = torch.argmin(masked_sim, dim=1)
            else:
                # Inter-class maximum similarity (`diff y, argmax sim`)
                diff_m = (lbl_row.T != lbl_row).float()
                masked_sim = sim * diff_m - (1.0 - diff_m) * 10.0
                mix_partner = torch.argmax(masked_sim, dim=1)

            lam = 0.5 * beta_dist.sample([cur_m]).to(device=device, dtype=torch.float32)
            lam_exp = lam.view(-1, 1, 1, 1)
            mixed_bx = lam_exp * bx + (1.0 - lam_exp) * bx[mix_partner]
            mixed_by = by[mix_partner]
            lam_b_weight = 1.0 - lam  # Official `lam_a = 0, lam_b = 1 - lam` (`util.py:L98-L99`)!

        sub_perm = torch.randperm(cur_m, device=device)
        for ch in sub_perm.split(mini_bs):
            if step >= n_steps:
                break
            step += 1
            model_d.train()
            model_b.train()
            model_c.train()

            data = bx[ch]
            label = by[ch]
            g_index = m_idx[ch]

            lg_d = model_d(data)
            lg_b = model_b(data)
            ld_raw = F.cross_entropy(lg_d, label, reduction="none")
            lb_raw = F.cross_entropy(lg_b, label, reduction="none")

            ema_d.update(ld_raw, g_index)
            ema_b.update(lb_raw, g_index)
            w = ema_d.class_normalized_weights(g_index, label, ema_b)

            loss_d_upd = (ld_raw * w).mean()
            loss_b_upd = official_gce_loss(lg_b, label, q=0.7).mean()

            mix_lg_d = model_d(mixed_bx[ch])
            mix_loss_d = (lam_b_weight[ch] * F.cross_entropy(mix_lg_d, mixed_by[ch], reduction="none")).mean()

            loss = 1.0 * loss_d_upd + loss_b_upd + 0.1 * mix_loss_d
            opt_d.zero_grad(set_to_none=True)
            opt_b.zero_grad(set_to_none=True)
            loss.backward()
            opt_d.step()
            opt_b.step()

            zc = model_c(data)
            proj_loss = official_gsc_supcon_loss(zc, label, temp=0.2, q=0.7)
            opt_c.zero_grad(set_to_none=True)
            proj_loss.backward()
            opt_c.step()

            if step % eval_every == 0 or step == n_steps:
                _, lg_va = extract_features_and_logits(model_d, x_va)
                va_cb = eval_class_balanced_acc(lg_va, y_va)
                if va_cb >= best_va_cb:
                    best_va_cb = va_cb
                    best_step = step
                    best_sd = {k: v.detach().clone() for k, v in model_d.state_dict().items()}

    best_model_d.load_state_dict(best_sd)
    _, lg_tr_fin = extract_features_and_logits(model_d, x_tr)
    tr_acc = round(float((lg_tr_fin.argmax(dim=1) == y_tr).float().mean().item()) * 100.0, 2)
    return model_d, best_model_d, {"best_val_step": best_step, "final_train_acc": tr_acc}


def train_selecmix_vanilla(
    arch: str,
    pack: dict,
    n_steps: int,
    eval_every: int,
    seed: int,
    use_cifar_aug: bool,
    lr_main: float = 1e-3,
) -> tuple[nn.Module, nn.Module, dict]:
    """Exact `train_vanilla` with `configs/v_ours.cfg` (`a=1.0, b=0.0, mix=True, ours=True, rand=True, tau=0.2, gsc=True, gsc_q=0.7`,
    `weight_decay=0.0`) from `iwhwang/SelecMix/run_script.sh` & `learner.py:L455-L554` (NO LfF reweighting -> tests whether
    pure contradicting-pair SelecMix avoids K=2 LfF shortcut inversion!).
    """
    set_all_seeds(seed)
    x_tr, y_tr, _ = pack["tr"]
    x_va, y_va, _ = pack["va"]
    device = x_tr.device
    n = len(y_tr)
    mini_bs = 128
    eff_macro = min(512, n)

    model_d = build_backbone(arch, device)
    model_c = SupConAuxWrapper(arch, device, feat_dim=128)
    best_model_d = build_backbone(arch, device)

    opt_d = torch.optim.Adam(model_d.parameters(), lr=lr_main, weight_decay=0.0)
    opt_c = torch.optim.Adam(model_c.parameters(), lr=1e-3, weight_decay=1e-4)
    beta_dist = torch.distributions.beta.Beta(1.0, 1.0)

    perm = torch.randperm(n, device=device)
    ptr = 0
    step = 0
    best_va_cb, best_step = -1.0, 0
    best_sd = {k: v.detach().clone() for k, v in model_d.state_dict().items()}

    while step < n_steps:
        if ptr + eff_macro > n:
            perm = torch.randperm(n, device=device)
            ptr = 0
        m_idx = perm[ptr : ptr + eff_macro]
        ptr += eff_macro
        bx = augment_dominoes_bottom(x_tr[m_idx], use_cifar_aug)
        by = y_tr[m_idx]
        cur_m = len(by)

        with torch.no_grad():
            model_c.eval()
            z_macro = model_c(bx)
            sim = z_macro @ z_macro.T
            lbl_row = by.unsqueeze(0)
            if float(torch.rand(1).item()) > 0.5:
                same_m = (lbl_row.T == lbl_row).float()
                masked_sim = sim * same_m + (1.0 - same_m) * 10.0
                mix_partner = torch.argmin(masked_sim, dim=1)
            else:
                diff_m = (lbl_row.T != lbl_row).float()
                masked_sim = sim * diff_m - (1.0 - diff_m) * 10.0
                mix_partner = torch.argmax(masked_sim, dim=1)
            lam = 0.5 * beta_dist.sample([cur_m]).to(device=device, dtype=torch.float32)
            lam_exp = lam.view(-1, 1, 1, 1)
            mixed_bx = lam_exp * bx + (1.0 - lam_exp) * bx[mix_partner]
            mixed_by = by[mix_partner]
            lam_b_weight = 1.0 - lam

        for ch in torch.randperm(cur_m, device=device).split(mini_bs):
            if step >= n_steps:
                break
            step += 1
            model_d.train()
            model_c.train()
            data = bx[ch]
            label = by[ch]
            # Official `v_ours.cfg`: `a=1.0, b=0.0` (also test `a=1.0, b=1.0` via `b_ce` option if needed; here exact `v_ours.cfg`!)
            mix_lg_d = model_d(mixed_bx[ch])
            loss = (lam_b_weight[ch] * F.cross_entropy(mix_lg_d, mixed_by[ch], reduction="none")).mean()
            opt_d.zero_grad(set_to_none=True)
            loss.backward()
            opt_d.step()

            zc = model_c(data)
            proj_loss = official_gsc_supcon_loss(zc, label, temp=0.2, q=0.7)
            opt_c.zero_grad(set_to_none=True)
            proj_loss.backward()
            opt_c.step()

            if step % eval_every == 0 or step == n_steps:
                _, lg_va = extract_features_and_logits(model_d, x_va)
                va_cb = eval_class_balanced_acc(lg_va, y_va)
                if va_cb >= best_va_cb:
                    best_va_cb = va_cb
                    best_step = step
                    best_sd = {k: v.detach().clone() for k, v in model_d.state_dict().items()}

    best_model_d.load_state_dict(best_sd)
    _, lg_tr_fin = extract_features_and_logits(model_d, x_tr)
    tr_acc = round(float((lg_tr_fin.argmax(dim=1) == y_tr).float().mean().item()) * 100.0, 2)
    return model_d, best_model_d, {"best_val_step": best_step, "final_train_acc": tr_acc}


def train_lff_bffhq_recipe(
    arch: str,
    pack: dict,
    n_steps: int,
    eval_every: int,
    seed: int,
    use_cifar_aug: bool,
) -> tuple[nn.Module, nn.Module, dict]:
    """Exact `BFFHQ` (`K=2`) official hyperparameters (`lr=1e-4, weight_decay=0.0`) for `LfF`."""
    set_all_seeds(seed)
    x_tr, y_tr, _ = pack["tr"]
    x_va, y_va, _ = pack["va"]
    device = x_tr.device
    n = len(y_tr)
    bs = 128

    model_d = build_backbone(arch, device)
    model_b = build_backbone(arch, device)
    best_model_d = build_backbone(arch, device)
    opt_d = torch.optim.Adam(model_d.parameters(), lr=1e-4, weight_decay=0.0)
    opt_b = torch.optim.Adam(model_b.parameters(), lr=1e-4, weight_decay=0.0)
    ema_d = OfficialEMA(y_tr, num_classes=2, alpha=0.7)
    ema_b = OfficialEMA(y_tr, num_classes=2, alpha=0.7)

    perm = torch.randperm(n, device=device)
    ptr = 0
    best_va_cb, best_step = -1.0, 0
    best_sd = {k: v.detach().clone() for k, v in model_d.state_dict().items()}

    for step in range(1, n_steps + 1):
        model_d.train()
        model_b.train()
        if ptr + bs > n:
            perm = torch.randperm(n, device=device)
            ptr = 0
        idx = perm[ptr : ptr + bs]
        ptr += bs
        xb = augment_dominoes_bottom(x_tr[idx], use_cifar_aug)
        yb = y_tr[idx]
        lg_d = model_d(xb)
        lg_b = model_b(xb)
        ld_raw = F.cross_entropy(lg_d, yb, reduction="none")
        lb_raw = F.cross_entropy(lg_b, yb, reduction="none")
        ema_d.update(ld_raw, idx)
        ema_b.update(lb_raw, idx)
        w = ema_d.class_normalized_weights(idx, yb, ema_b)
        loss = (ld_raw * w).mean() + official_gce_loss(lg_b, yb, q=0.7).mean()
        opt_d.zero_grad(set_to_none=True)
        opt_b.zero_grad(set_to_none=True)
        loss.backward()
        opt_d.step()
        opt_b.step()
        if step % eval_every == 0 or step == n_steps:
            _, lg_va = extract_features_and_logits(model_d, x_va)
            va_cb = eval_class_balanced_acc(lg_va, y_va)
            if va_cb >= best_va_cb:
                best_va_cb = va_cb
                best_step = step
                best_sd = {k: v.detach().clone() for k, v in model_d.state_dict().items()}

    best_model_d.load_state_dict(best_sd)
    _, lg_tr_fin = extract_features_and_logits(model_d, x_tr)
    tr_acc = round(float((lg_tr_fin.argmax(dim=1) == y_tr).float().mean().item()) * 100.0, 2)
    return model_d, best_model_d, {"best_val_step": best_step, "final_train_acc": tr_acc}


# ==============================================================================
# 5. Baseline 5 (`SIFER / SiFeR`, Google Research ICML 2023)
# ==============================================================================


class SiferBasicBlockNoSkipOpt(nn.Module):
    """Exact `BasicBlock(..., apply_skip=...)` from `sifer/models/networks.py:L49-L90`."""

    def __init__(self, inplanes: int, planes: int, apply_skip: bool = True):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride=1)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes, stride=1)
        self.bn2 = nn.BatchNorm2d(planes)
        self.apply_skip = apply_skip
        self.downsample = None
        if apply_skip and inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, kernel_size=1, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.apply_skip:
            if self.downsample is not None:
                identity = self.downsample(x)
            out = out + identity
        return self.relu(out)


class SiferConvAux(nn.Module):
    """Exact `ConvAux` (`aux_depth=2, aux_width=256`, block 0 `apply_skip=False`) from `sifer/models/networks.py:L206-L247`."""

    def __init__(self, in_channels: int, num_classes: int = 2, width: int = 256, depth: int = 2):
        super().__init__()
        blocks = [SiferBasicBlockNoSkipOpt(in_channels, width, apply_skip=False)]
        for _ in range(1, depth):
            blocks.append(SiferBasicBlockNoSkipOpt(width, width, apply_skip=True))
        self.layers = nn.Sequential(*blocks)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(width, num_classes)

    def forward(self, feat_pos1: torch.Tensor) -> torch.Tensor:
        h = self.avgpool(self.layers(feat_pos1)).flatten(1)
        return self.fc(h)


def _forward_pos1(model: nn.Module, arch: str, x: torch.Tensor) -> torch.Tensor:
    if arch == "ConvNet4":
        return model.bn0(F.relu(model.conv1(x)))
    s = model.backbone.maxpool(model.backbone.relu(model.backbone.bn1(model.backbone.conv1(x))))
    return model.backbone.layer1(s)


def _get_sifer_forget_params(model: nn.Module, arch: str) -> list[nn.Parameter]:
    if arch == "ConvNet4":
        return list(model.conv1.parameters()) + list(model.bn0.parameters())
    b = model.backbone
    return list(b.conv1.parameters()) + list(b.bn1.parameters()) + list(b.layer1.parameters())


def train_sifer(
    arch: str,
    pack: dict,
    n_steps: int,
    eval_every: int,
    seed: int,
    use_cifar_aug: bool,
) -> tuple[nn.Module, nn.Module, dict]:
    """Exact `SiFeR.update` from `sifer/learning/algorithms.py:L280-L315`."""
    set_all_seeds(seed)
    x_tr, y_tr, _ = pack["tr"]
    x_va, y_va, _ = pack["va"]
    device = x_tr.device
    n = len(y_tr)
    bs = 128

    model = build_backbone(arch, device)
    best_model = build_backbone(arch, device)
    c_pos1 = 64 if arch in ("ConvNet4", "ResNet18") else 256
    aux_head = SiferConvAux(in_channels=c_pos1, num_classes=2, width=256, depth=2).to(device)

    lr_main = 0.02 if arch == "ConvNet4" else (0.05 if x_tr.shape[-1] <= 28 else 0.05)
    wd = 1e-4 if x_tr.shape[-1] <= 28 else 5e-4
    main_opt = torch.optim.SGD(model.parameters(), lr=lr_main, momentum=0.9, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(main_opt, T_max=n_steps, eta_min=1e-4)
    aux_opt = torch.optim.SGD(aux_head.parameters(), lr=0.02, momentum=0.9, weight_decay=1e-4)
    # Official `algorithms.py:L259-L261`: `torch.optim.SGD(forget_params_list, forget_lr, 0.0)` (ZERO momentum, ZERO wd!)
    forget_opt = torch.optim.SGD(_get_sifer_forget_params(model, arch), lr=0.02, momentum=0.0, weight_decay=0.0)
    forget_after_iters = 5

    perm = torch.randperm(n, device=device)
    ptr = 0
    best_va_cb, best_step = -1.0, 0
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for step in range(1, n_steps + 1):
        model.train()
        aux_head.train()
        if ptr + bs > n:
            perm = torch.randperm(n, device=device)
            ptr = 0
        idx = perm[ptr : ptr + bs]
        ptr += bs
        xb = augment_dominoes_bottom(x_tr[idx], use_cifar_aug)
        yb = y_tr[idx]

        # Step 1: Update `aux_head` ONLY on `CE(aux_predict(x), y)`
        with torch.no_grad():
            f1_det = _forward_pos1(model, arch, xb)
        aux_loss = F.cross_entropy(aux_head(f1_det), yb)
        aux_opt.zero_grad(set_to_none=True)
        aux_loss.backward()
        aux_opt.step()

        # Step 2: Every `forget_after_iters=5`, update early layers (`conv1..layer1`) toward uniform `[0.5, 0.5]`
        if step % forget_after_iters == 0:
            aux_lg = aux_head(_forward_pos1(model, arch, xb))
            unif_targets = torch.full_like(aux_lg, 0.5)
            forget_loss = F.cross_entropy(aux_lg, unif_targets)
            forget_opt.zero_grad(set_to_none=True)
            forget_loss.backward()
            forget_opt.step()

        # Step 3: Main CE update on full primary network
        main_loss = F.cross_entropy(model(xb), yb)
        main_opt.zero_grad(set_to_none=True)
        main_loss.backward()
        main_opt.step()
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
    tr_acc = round(float((lg_tr_fin.argmax(dim=1) == y_tr).float().mean().item()) * 100.0, 2)
    return model, best_model, {"best_val_step": best_step, "final_train_acc": tr_acc}


# ==============================================================================
# 6. Baseline 6 (`XRM_E2E` Official Phase-1 + Phase-2) & Row 7 (`Oracle_GroupDRO_E2E`)
# ==============================================================================


def run_official_xrm_phase1_twin_flips(
    arch: str,
    pack: dict,
    n_steps_p1: int,
    seed: int,
    use_cifar_aug: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Exact `XRM` class from `facebookresearch/XRM/algorithms.py:L87-L139`:
      - Random Bernoulli(0.5) twin assignment `assigns`.
      - Class-balanced CE (`sum([losses[y == yi].mean() for yi in y.unique()])`).
      - Dynamic cumulative Bernoulli label flip `flip = bernoulli((p_ho - 1/K) * K / (K - 1))`.
      - `cross_mistakes`: `logical_or(pred_a.argmax(1) != y_true, pred_b.argmax(1) != y_true)`.
    """
    set_all_seeds(seed + 700)
    x_tr, y_tr, a_tr = pack["tr"]
    x_va, y_va, _ = pack["va"]
    device = x_tr.device
    n = len(y_tr)
    bs = 128

    net_a = build_backbone(arch, device)
    net_b = build_backbone(arch, device)
    # Official XRM `networks.py`: zero-init linear classifier heads at step 0 for symmetric twin echo-chamber!
    nn.init.zeros_(net_a.fc.weight)
    nn.init.zeros_(net_a.fc.bias)
    nn.init.zeros_(net_b.fc.weight)
    nn.init.zeros_(net_b.fc.bias)

    params = list(net_a.parameters()) + list(net_b.parameters())
    if arch == "ConvNet4":
        opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-4)
    else:
        opt = torch.optim.SGD(params, lr=0.02, momentum=0.9, weight_decay=1e-4)

    assigns = torch.bernoulli(torch.full((n, 1), 0.5, device=device))
    y_dyn = y_tr.clone()

    perm = torch.randperm(n, device=device)
    ptr = 0
    for _ in range(1, n_steps_p1 + 1):
        net_a.train()
        net_b.train()
        if ptr + bs > n:
            perm = torch.randperm(n, device=device)
            ptr = 0
        idx = perm[ptr : ptr + bs]
        ptr += bs

        xb = augment_dominoes_bottom(x_tr[idx], use_cifar_aug)
        yb_dyn = y_dyn[idx]
        asg = assigns[idx]

        pa = net_a(xb)
        pb = net_b(xb)
        pred_hi = pa * asg + pb * (1.0 - asg)
        pred_ho = pa * (1.0 - asg) + pb * asg

        losses = F.cross_entropy(pred_hi, yb_dyn, reduction="none")
        loss = sum(losses[yb_dyn == yi].mean() for yi in torch.unique(yb_dyn))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        with torch.no_grad():
            p_ho, y_ho = pred_ho.softmax(dim=1).max(dim=1)
            flip_prob = ((p_ho - 0.5) * 2.0).clamp(0.0, 1.0)
            flip = torch.bernoulli(flip_prob).long()
            y_dyn[idx] = flip * y_ho + (1 - flip) * y_dyn[idx]

    with torch.no_grad():
        _, lga_tr = extract_features_and_logits(net_a, x_tr)
        _, lgb_tr = extract_features_and_logits(net_b, x_tr)
        m_hat_tr = ((lga_tr.argmax(dim=1) != y_tr) | (lgb_tr.argmax(dim=1) != y_tr)).long()

        _, lga_va = extract_features_and_logits(net_a, x_va)
        _, lgb_va = extract_features_and_logits(net_b, x_va)
        m_hat_va = ((lga_va.argmax(dim=1) != y_va) | (lgb_va.argmax(dim=1) != y_va)).long()

        a_hat_tr = torch.bitwise_xor(y_tr, m_hat_tr)
        a_hat_va = torch.bitwise_xor(y_va, m_hat_va)

        true_min = (y_tr != a_tr)
        tp = int(((m_hat_tr == 1) & true_min).sum().item())
        fp = int(((m_hat_tr == 1) & (~true_min)).sum().item())
        fn = int(((m_hat_tr == 0) & true_min).sum().item())
        f1 = round((2.0 * tp) / max(2.0 * tp + fp + fn, 1.0), 4)

    return a_hat_tr, a_hat_va, {
        "tr_mistake_rate_pct": round(float(m_hat_tr.float().mean().item()) * 100.0, 2),
        "va_mistake_rate_pct": round(float(m_hat_va.float().mean().item()) * 100.0, 2),
        "tr_flip_rate_pct": round(float((y_dyn != y_tr).float().mean().item()) * 100.0, 2),
        "minority_f1": f1,
    }


def train_groupdro_e2e_from_scratch(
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
    """Exact End-to-End From-Scratch `GroupDRO` (`XRM/algorithms.py:L69-L85`):
      - For `XRM_E2E (✗, ✗)`: `a_group_tr = a_hat_tr`, `a_group_va = a_hat_va` (checkpoint selected by pseudo-group `Val WGA`!).
      - For `Oracle_GroupDRO_E2E (✓, ✓)`: `a_group_tr = a_tr`, `a_group_va = a_va` (checkpoint selected by oracle `Val WGA`!).
    """
    set_all_seeds(seed)
    x_tr, y_tr, _ = pack["tr"]
    x_va, y_va, _ = pack["va"]
    device = x_tr.device
    n = len(y_tr)
    bs = 128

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

    q = torch.ones(4, device=device, dtype=torch.float32) / 4.0
    perm = torch.randperm(n, device=device)
    ptr = 0
    best_va_sc = (-1.0, -1.0)
    best_step = 0
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for step in range(1, n_steps + 1):
        model.train()
        if ptr + bs > n:
            perm = torch.randperm(n, device=device)
            ptr = 0
        idx = perm[ptr : ptr + bs]
        ptr += bs

        xb = augment_dominoes_bottom(x_tr[idx], use_cifar_aug)
        yb = y_tr[idx]
        ab = a_group_tr[idx]
        g = 2 * yb + ab

        losses = F.cross_entropy(model(xb), yb, reduction="none")
        grp_losses = torch.zeros(4, device=device, dtype=torch.float32)
        for gi in torch.unique(g):
            ii = int(gi.item())
            grp_losses[ii] = losses[g == gi].mean()
            q[ii] = q[ii] * math.exp(min(10.0, eta_dro * float(grp_losses[ii].detach().item())))
        q = q / q.sum()
        loss = (q * grp_losses).sum()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()

        if step % eval_every == 0 or step == n_steps:
            _, lg_va = extract_features_and_logits(model, x_va)
            mv = eval_metrics_general(lg_va, y_va, a_group_va, num_attributes=2)
            sc = (mv["wga_raw"], mv["avg_raw"])
            if sc >= best_va_sc:
                best_va_sc = sc
                best_step = step
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    best_model.load_state_dict(best_sd)
    _, lg_tr_fin = extract_features_and_logits(model, x_tr)
    tr_acc = round(float((lg_tr_fin.argmax(dim=1) == y_tr).float().mean().item()) * 100.0, 2)
    return model, best_model, {
        "best_val_step": best_step,
        "best_val_pseudo_or_ora_wga": round(best_va_sc[0] * 100.0, 2),
        "final_train_acc": tr_acc,
    }


# ==============================================================================
# 7. Master Cell Runner Across All 7 External Baselines
# ==============================================================================


def run_all_baselines_for_regime(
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
) -> None:
    cell_out = results_dict["experiments"].setdefault(f"{dataset_tag}__{arch}", {}).setdefault(regime, {})
    cell_out["train_group_counts"] = pack["train_group_counts"]

    # Step 0: Official `XRM Phase-1` Twin Dynamic-Flip Discovery (`(✗, ✗)` shared fairly across XRM_E2E & XRM_DFR head refits!)
    a_hat_tr, a_hat_va, xrm_p1_info = run_official_xrm_phase1_twin_flips(
        arch, pack, n_steps_p1=n_steps_xrm_p1, seed=seed, use_cifar_aug=use_cifar_aug,
    )
    cell_out["xrm_phase1_official"] = xrm_p1_info
    methods_out = cell_out.setdefault("methods", {})

    def _log_and_save(mname: str, entry: dict):
        methods_out[mname] = entry
        save_json_atomic(out_path, results_dict)
        hf = entry["final_ckpt_heads"]
        hb = entry["best_val_ckpt_heads"]
        print(
            f"[{dataset_tag} | {arch} | {regime} | {mname:19s}] "
            f"Raw={hf['Raw_E2E_NoGrp']['wga']:5.2f}(bst:{hb['Raw_E2E_NoGrp']['wga']:5.2f}) | "
            f"XRM_Va={hf['XRM_DFR_ValCV_NoGrp']['wga']:5.2f} | "
            f"DFR_Tr={hf['Official_DFR_Tr_Oracle']['wga']:5.2f} | "
            f"DFR_Va={hf['Official_DFR_ValCV_Oracle']['wga']:5.2f}(bst:{hb['Official_DFR_ValCV_Oracle']['wga']:5.2f}) | "
            f"LC_Va={hf['PostCone_Val_LEACE_Oracle']['wga']:5.2f} ({entry['elapsed_sec']}s)",
            flush=True,
        )

    # 1. LfF
    t0 = perf_counter()
    m_fin, m_bst, info = train_lff_or_be(arch, pack, n_steps, eval_every, seed, use_cifar_aug, use_bias_ensemble=False)
    _log_and_save("LfF", {
        "train_info": info,
        "final_ckpt_heads": evaluate_single_backbone_all_heads(m_fin, pack, a_hat_tr, a_hat_va),
        "best_val_ckpt_heads": evaluate_single_backbone_all_heads(m_bst, pack, a_hat_tr, a_hat_va),
        "elapsed_sec": round(perf_counter() - t0, 2),
    })

    # 2. BiasEnsemble (LfF+BE)
    t0 = perf_counter()
    m_fin, m_bst, info = train_lff_or_be(arch, pack, n_steps, eval_every, seed, use_cifar_aug, use_bias_ensemble=True)
    _log_and_save("BiasEnsemble", {
        "train_info": info,
        "final_ckpt_heads": evaluate_single_backbone_all_heads(m_fin, pack, a_hat_tr, a_hat_va),
        "best_val_ckpt_heads": evaluate_single_backbone_all_heads(m_bst, pack, a_hat_tr, a_hat_va),
        "elapsed_sec": round(perf_counter() - t0, 2),
    })

    # 3. DisEnt (`DisEnt_1xEnc` & `DisEnt_2xConcat`)
    dis_res = train_and_eval_disent(arch, regime, pack, n_steps, eval_every, seed, use_cifar_aug, a_hat_tr, a_hat_va)
    _log_and_save("DisEnt_1xEnc", dis_res["DisEnt_1xEnc"])
    _log_and_save("DisEnt_2xConcat", dis_res["DisEnt_2xConcat"])

    # 4. SelecMix (`LfF + SelecMix`)
    t0 = perf_counter()
    m_fin, m_bst, info = train_selecmix(arch, pack, n_steps, eval_every, seed, use_cifar_aug)
    _log_and_save("SelecMix", {
        "train_info": info,
        "final_ckpt_heads": evaluate_single_backbone_all_heads(m_fin, pack, a_hat_tr, a_hat_va),
        "best_val_ckpt_heads": evaluate_single_backbone_all_heads(m_bst, pack, a_hat_tr, a_hat_va),
        "elapsed_sec": round(perf_counter() - t0, 2),
    })

    # 5. SIFER (`SiFeR`)
    t0 = perf_counter()
    m_fin, m_bst, info = train_sifer(arch, pack, n_steps, eval_every, seed, use_cifar_aug)
    _log_and_save("SIFER", {
        "train_info": info,
        "final_ckpt_heads": evaluate_single_backbone_all_heads(m_fin, pack, a_hat_tr, a_hat_va),
        "best_val_ckpt_heads": evaluate_single_backbone_all_heads(m_bst, pack, a_hat_tr, a_hat_va),
        "elapsed_sec": round(perf_counter() - t0, 2),
    })

    # 6. XRM_E2E (`(✗, ✗)` Official Phase-1 + End-to-End From-Scratch Phase-2 GroupDRO)
    t0 = perf_counter()
    m_fin, m_bst, info = train_groupdro_e2e_from_scratch(
        arch, pack, a_hat_tr, a_hat_va, n_steps, eval_every, seed, use_cifar_aug, eta_dro=0.01,
    )
    _log_and_save("XRM_E2E", {
        "train_info": info,
        "final_ckpt_heads": evaluate_single_backbone_all_heads(m_fin, pack, a_hat_tr, a_hat_va),
        "best_val_ckpt_heads": evaluate_single_backbone_all_heads(m_bst, pack, a_hat_tr, a_hat_va),
        "elapsed_sec": round(perf_counter() - t0, 2),
    })

    # 7. Oracle_GroupDRO_E2E (`(✓, ✓)` End-to-End From-Scratch Reference Upper Bound)
    t0 = perf_counter()
    m_fin, m_bst, info = train_groupdro_e2e_from_scratch(
        arch, pack, pack["tr"][2], pack["va"][2], n_steps, eval_every, seed, use_cifar_aug, eta_dro=0.01,
    )
    _log_and_save("Oracle_GroupDRO_E2E", {
        "train_info": info,
        "final_ckpt_heads": evaluate_single_backbone_all_heads(m_fin, pack, a_hat_tr, a_hat_va),
        "best_val_ckpt_heads": evaluate_single_backbone_all_heads(m_bst, pack, a_hat_tr, a_hat_va),
        "elapsed_sec": round(perf_counter() - t0, 2),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shard",
        type=str,
        required=True,
        choices=[
            "s1_cmnist_and_noisy_r50",
            "s2_clean_r18",
            "s3_noisy_r18",
            "s4_clean_r50",
            "s5_vselecmix_bffhqlr_r18",
            "s6_noisy_r50_tail",
        ],
    )
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = OUT_DIR / f"from_scratch_baselines_matrix_{args.shard}_s{args.seed}.json"
    results = {"shard": args.shard, "seed": args.seed, "pretrained": False, "experiments": {}}

    if args.shard == "s1_cmnist_and_noisy_r50":
        for reg in ["rho95", "rho99", "rho995", "OmitSubpop"]:
            pack = build_cmnist_regime(MNIST_NPZ, reg, "ConvNet4", seed=args.seed, device=device)
            run_all_baselines_for_regime(
                "CMNIST_25Noise", "ConvNet4", reg, pack,
                n_steps=1200, eval_every=120, n_steps_xrm_p1=400, seed=args.seed, use_cifar_aug=False,
                out_path=out_path, results_dict=results,
            )
        for reg in ["rho95", "rho99", "rho995"]:
            pack = build_dominoes_regime(MNIST_NPZ, CIFAR_CT_NPZ, reg, label_noise=0.10, seed=args.seed, device=device)
            run_all_baselines_for_regime(
                "Dominoes_10Noise", "ResNet50", reg, pack,
                n_steps=2500, eval_every=250, n_steps_xrm_p1=600, seed=args.seed, use_cifar_aug=True,
                out_path=out_path, results_dict=results,
            )

    elif args.shard == "s2_clean_r18":
        for reg in ["rho95", "rho99", "rho995"]:
            pack = build_dominoes_regime(MNIST_NPZ, CIFAR_CT_NPZ, reg, label_noise=0.0, seed=args.seed, device=device)
            run_all_baselines_for_regime(
                "Dominoes_0Noise", "ResNet18", reg, pack,
                n_steps=2500, eval_every=250, n_steps_xrm_p1=600, seed=args.seed, use_cifar_aug=True,
                out_path=out_path, results_dict=results,
            )

    elif args.shard == "s3_noisy_r18":
        for reg in ["rho95", "rho99", "rho995"]:
            pack = build_dominoes_regime(MNIST_NPZ, CIFAR_CT_NPZ, reg, label_noise=0.10, seed=args.seed, device=device)
            run_all_baselines_for_regime(
                "Dominoes_10Noise", "ResNet18", reg, pack,
                n_steps=2500, eval_every=250, n_steps_xrm_p1=600, seed=args.seed, use_cifar_aug=True,
                out_path=out_path, results_dict=results,
            )

    elif args.shard == "s4_clean_r50":
        for reg in ["rho95", "rho99", "rho995"]:
            pack = build_dominoes_regime(MNIST_NPZ, CIFAR_CT_NPZ, reg, label_noise=0.0, seed=args.seed, device=device)
            run_all_baselines_for_regime(
                "Dominoes_0Noise", "ResNet50", reg, pack,
                n_steps=2500, eval_every=250, n_steps_xrm_p1=600, seed=args.seed, use_cifar_aug=True,
                out_path=out_path, results_dict=results,
            )

    elif args.shard == "s5_vselecmix_bffhqlr_r18":
        for dtag, noise in [("Dominoes_0Noise", 0.0), ("Dominoes_10Noise", 0.10)]:
            for reg in ["rho95", "rho99", "rho995"]:
                pack = build_dominoes_regime(MNIST_NPZ, CIFAR_CT_NPZ, reg, label_noise=noise, seed=args.seed, device=device)
                a_hat_tr, a_hat_va, xrm_p1_info = run_official_xrm_phase1_twin_flips(
                    "ResNet18", pack, n_steps_p1=600, seed=args.seed, use_cifar_aug=True,
                )
                cell_out = results["experiments"].setdefault(f"{dtag}__ResNet18", {}).setdefault(reg, {})
                cell_out["xrm_phase1_official"] = xrm_p1_info
                m_out = cell_out.setdefault("methods", {})

                for mname, fn in [
                    ("SelecMix_Vanilla_vours", lambda: train_selecmix_vanilla("ResNet18", pack, 2500, 250, args.seed, True, lr_main=1e-3)),
                    ("LfF_BFFHQ_lr1e4_wd0", lambda: train_lff_bffhq_recipe("ResNet18", pack, 2500, 250, args.seed, True)),
                ]:
                    t0 = perf_counter()
                    m_fin, m_bst, info = fn()
                    entry = {
                        "train_info": info,
                        "final_ckpt_heads": evaluate_single_backbone_all_heads(m_fin, pack, a_hat_tr, a_hat_va),
                        "best_val_ckpt_heads": evaluate_single_backbone_all_heads(m_bst, pack, a_hat_tr, a_hat_va),
                        "elapsed_sec": round(perf_counter() - t0, 2),
                    }
                    m_out[mname] = entry
                    save_json_atomic(out_path, results)
                    hf, hb = entry["final_ckpt_heads"], entry["best_val_ckpt_heads"]
                    print(
                        f"[{dtag} | ResNet18 | {reg} | {mname:22s}] "
                        f"Raw={hf['Raw_E2E_NoGrp']['wga']:5.2f}(bst:{hb['Raw_E2E_NoGrp']['wga']:5.2f}) | "
                        f"XRM_Va={hf['XRM_DFR_ValCV_NoGrp']['wga']:5.2f} | "
                        f"DFR_Va={hf['Official_DFR_ValCV_Oracle']['wga']:5.2f}(bst:{hb['Official_DFR_ValCV_Oracle']['wga']:5.2f}) ({entry['elapsed_sec']}s)",
                        flush=True,
                    )

    elif args.shard == "s6_noisy_r50_tail":
        for reg in ["rho99", "rho995"]:
            pack = build_dominoes_regime(MNIST_NPZ, CIFAR_CT_NPZ, reg, label_noise=0.10, seed=args.seed, device=device)
            run_all_baselines_for_regime(
                "Dominoes_10Noise", "ResNet50", reg, pack,
                n_steps=2500, eval_every=250, n_steps_xrm_p1=600, seed=args.seed, use_cifar_aug=True,
                out_path=out_path, results_dict=results,
            )


if __name__ == "__main__":
    main()
