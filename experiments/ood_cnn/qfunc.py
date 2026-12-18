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
    *, held: bool,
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

    audit_init(nets,folds)
    for step in range(1, n_steps + 1):
        b_idx = [fold_samplers[0].next_idx(), fold_samplers[1].next_idx()]
        xb_clean = [x_tr[b_idx[0]], x_tr[b_idx[1]]]
        xb_aug = [
            augment_dominoes_bottom(xb_clean[0], use_cifar_aug),
            augment_dominoes_bottom(xb_clean[1], use_cifar_aug),
        ]
        yb_f = [y_tr[b_idx[0]], y_tr[b_idx[1]]]
        ab_f = [a_group_tr[b_idx[0]], a_group_tr[b_idx[1]]]

        held_stats = []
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
                held_stats.append((present_c, mean_ls_c))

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
            with torch.no_grad():
                train_stats = (cnt_f > 0.5, (ce_in.detach().unsqueeze(1) * gf_oh).sum(dim=0) / cnt_f.clamp(min=1.0))
                present_c, mean_ls_c = held_stats[k] if held else train_stats
                upd = torch.where(present_c, torch.clamp(eta_dro * mean_ls_c, max=10.0).exp(), torch.ones_like(mean_ls_c))
                q_dros[k] = q_dros[k] * upd
                q_dros[k] = q_dros[k] / q_dros[k].sum()
                audit_step(step,k,b_idx,xb_aug,opts[k],held_stats[k],train_stats,q_dros[k])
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
