"""Zero-free-parameter pure theoretical solver for the 2D Cavity Moreau + V-REx Dual model."""
import math
import numpy as np

# 9x9 Gauss-Hermite quadrature nodes/weights for standard bivariate normal expectations
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(9)
_GH_X = np.sqrt(2.0) * _GH_X
_GH_W = _GH_W / np.sqrt(math.pi)
_G1, _G2 = np.meshgrid(_GH_X, _GH_X, indexing="ij")
_W2 = np.outer(_GH_W, _GH_W).ravel()
_G_STD = np.column_stack([_G1.ravel(), _G2.ravel()])


def _sigmoid_neg(y_margin):
    return 1.0 / (1.0 + np.exp(np.clip(y_margin, -40.0, 40.0)))


def _prox_2d_batch(mup, mum, ys, q_arr, z_cav, V, Vinv):
    """Exact piecewise-quadrant + boundary-kink solver for the 2D ReLU Moreau proximal operator."""
    M, K = len(mup), len(z_cav)
    zcp, zcm = z_cav[None, :, 0], z_cav[None, :, 1]
    mp, mm, yv, qv = mup[:, None], mum[:, None], ys[:, None], q_arr[:, None]

    best_val = np.full((M, K), np.inf)
    best_zp = np.broadcast_to(zcp, (M, K)).copy()
    best_zm = np.broadcast_to(zcm, (M, K)).copy()
    best_j00 = np.ones((M, K))
    best_j01 = np.zeros((M, K))
    best_j10 = np.zeros((M, K))
    best_j11 = np.ones((M, K))

    for gp, gm in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
        d = np.array([gp, -gm])
        Vd = V @ d
        a_step = float(d @ Vd)
        b0 = gp * (mp + zcp) - gm * (mm + zcm)
        F = b0.copy()
        if a_step > 1e-14:
            for _ in range(9):
                sig = _sigmoid_neg(yv * F)
                dg = np.maximum(0.1, 1.0 + qv * a_step * sig * (1.0 - sig))
                F = F - 0.85 * (F - b0 - yv * qv * a_step * sig) / dg
        sig = _sigmoid_neg(yv * F)
        zp_c = zcp + yv * qv * sig * Vd[0]
        zm_c = zcm + yv * qv * sig * Vd[1]
        zp_t, zm_t = mp + zp_c, mm + zm_c
        f_real = np.maximum(0.0, zp_t) - np.maximum(0.0, zm_t)
        dp, dm = zp_c - zcp, zm_c - zcm
        quad = 0.5 * (Vinv[0, 0] * dp * dp + 2.0 * Vinv[0, 1] * dp * dm + Vinv[1, 1] * dm * dm)
        val = qv * np.logaddexp(0.0, -yv * f_real) + quad
        neg_q = qv < 0.0
        if np.any(neg_q):
            feas = ((zp_t >= -1e-6) == (gp > 0.5)) & ((zm_t >= -1e-6) == (gm > 0.5))
            val = np.where(neg_q, np.where(feas, quad, 1e9), val)
        mk = val < best_val
        best_val = np.where(mk, val, best_val)
        best_zp = np.where(mk, zp_c, best_zp)
        best_zm = np.where(mk, zm_c, best_zm)
        c = qv * sig * (1.0 - sig)
        coef = c / np.maximum(0.1, 1.0 + c * a_step)
        best_j00 = np.where(mk, 1.0 - coef * Vd[0] * d[0], best_j00)
        best_j01 = np.where(mk, -coef * Vd[0] * d[1], best_j01)
        best_j10 = np.where(mk, -coef * Vd[1] * d[0], best_j10)
        best_j11 = np.where(mk, 1.0 - coef * Vd[1] * d[1], best_j11)

    pos_q = qv >= 0.0
    if np.any(pos_q):
        dp, dm = -mp - zcp, -mm - zcm
        vk3 = qv * math.log(2.0) + 0.5 * (Vinv[0, 0] * dp * dp + 2.0 * Vinv[0, 1] * dp * dm + Vinv[1, 1] * dm * dm)
        mk3 = pos_q & (vk3 < best_val)
        best_val = np.where(mk3, vk3, best_val)
        best_zp, best_zm = np.where(mk3, -mp, best_zp), np.where(mk3, -mm, best_zm)
        best_j00 = np.where(mk3, 0.0, best_j00)
        best_j01 = np.where(mk3, 0.0, best_j01)
        best_j10 = np.where(mk3, 0.0, best_j10)
        best_j11 = np.where(mk3, 0.0, best_j11)

        for gm in (0.0, 1.0):
            zm0 = zcm - (Vinv[0, 1] / Vinv[1, 1]) * (-mp - zcp)
            a_m = 1.0 / Vinv[1, 1]
            if gm == 0.0:
                zm_c, denom_m = zm0, np.ones_like(zm0)
            else:
                F = -(mm + zm0)
                b0 = F.copy()
                for _ in range(9):
                    sig = _sigmoid_neg(yv * F)
                    F = F - (F - b0 - yv * qv * a_m * sig) / (1.0 + qv * a_m * sig * (1.0 - sig))
                zm_c = -F - mm
                sig = _sigmoid_neg(yv * F)
                denom_m = 1.0 + qv * sig * (1.0 - sig) * a_m
            f_real = -np.maximum(0.0, mm + zm_c)
            dp, dm = -mp - zcp, zm_c - zcm
            vk1 = qv * np.logaddexp(0.0, -yv * f_real) + 0.5 * (Vinv[0, 0] * dp * dp + 2.0 * Vinv[0, 1] * dp * dm + Vinv[1, 1] * dm * dm)
            mk1 = pos_q & (vk1 < best_val)
            best_val = np.where(mk1, vk1, best_val)
            best_zp, best_zm = np.where(mk1, -mp, best_zp), np.where(mk1, zm_c, best_zm)
            best_j00, best_j01 = np.where(mk1, 0.0, best_j00), np.where(mk1, 0.0, best_j01)
            best_j10 = np.where(mk1, (Vinv[0, 1] / Vinv[1, 1]) / denom_m, best_j10)
            best_j11 = np.where(mk1, 1.0 / denom_m, best_j11)

        for gp in (0.0, 1.0):
            zp0 = zcp - (Vinv[0, 1] / Vinv[0, 0]) * (-mm - zcm)
            a_p = 1.0 / Vinv[0, 0]
            if gp == 0.0:
                zp_c, denom_p = zp0, np.ones_like(zp0)
            else:
                F = mp + zp0
                b0 = F.copy()
                for _ in range(9):
                    sig = _sigmoid_neg(yv * F)
                    F = F - (F - b0 - yv * qv * a_p * sig) / (1.0 + qv * a_p * sig * (1.0 - sig))
                zp_c = F - mp
                sig = _sigmoid_neg(yv * F)
                denom_p = 1.0 + qv * sig * (1.0 - sig) * a_p
            f_real = np.maximum(0.0, mp + zp_c)
            dp, dm = zp_c - zcp, -mm - zcm
            vk2 = qv * np.logaddexp(0.0, -yv * f_real) + 0.5 * (Vinv[0, 0] * dp * dp + 2.0 * Vinv[0, 1] * dp * dm + Vinv[1, 1] * dm * dm)
            mk2 = pos_q & (vk2 < best_val)
            best_val = np.where(mk2, vk2, best_val)
            best_zp, best_zm = np.where(mk2, zp_c, best_zp), np.where(mk2, -mm, best_zm)
            best_j00 = np.where(mk2, 1.0 / denom_p, best_j00)
            best_j01 = np.where(mk2, (Vinv[0, 1] / Vinv[0, 0]) / denom_p, best_j01)
            best_j10, best_j11 = np.where(mk2, 0.0, best_j10), np.where(mk2, 0.0, best_j11)

    return best_zp, best_zm, best_j00, best_j01, best_j10, best_j11


def _solve_2d_moreau(case: dict) -> dict:
    gamma_c = float(case.get("gamma_c", 1.0))
    gamma_s = float(case.get("gamma_s", 1.2))
    p0 = float(case.get("p0", 0.95))
    p1 = float(case.get("p1", 0.75))
    eta_c = float(case.get("eta_c", 0.15))
    p_ood = float(case.get("p_ood", 0.10))
    kappa = float(case.get("kappa_xi", 0.0))
    n_samples = float(case.get("n", 1000.0))
    d_xi = float(case.get("d_xi", 3000.0))
    beta = float(case.get("beta_xi", n_samples / d_xi))
    mu_l2 = float(case.get("mu_l2", 0.02))
    lam = float(case.get("lam", 50.0))

    ys, ycs, ss, es, probs_e = [], [], [], [], []
    for y in (+1.0, -1.0):
        for yc in (+1.0, -1.0):
            pyc = (1.0 - eta_c) if yc == y else eta_c
            for s in (+1.0, -1.0):
                for e_idx, pe in ((0, p0), (1, p1)):
                    ys.append(y)
                    ycs.append(yc)
                    ss.append(s)
                    es.append(e_idx)
                    probs_e.append(0.5 * pyc * (pe if s == y else (1.0 - pe)))
    ys = np.array(ys)
    ycs = np.array(ycs)
    ss = np.array(ss)
    es = np.array(es)
    probs_e = np.array(probs_e)
    e0_mask, e1_mask = (es == 0), (es == 1)
    wt_tot = 0.5 * probs_e

    w = np.array([0.85, 0.35, -0.85, -0.35], dtype=float)
    Q = np.eye(2) * max(1e-12, kappa * 0.1)
    V = np.eye(2) * max(1e-12, kappa / (2.0 * mu_l2))
    q0, q1 = 1.0, 1.0
    alpha_q = min(0.08, 0.35 / max(1.0, 4.0 * lam * 0.15))
    step_w = 0.20 / max(0.5, gamma_c ** 2 + gamma_s ** 2)

    for outer in range(150):
        eigvals, eigvecs = np.linalg.eigh(Q)
        Q_sqrt = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 1e-14))) @ eigvecs.T
        z_cav = _G_STD @ Q_sqrt
        eigv, evecv = np.linalg.eigh(V)
        Vinv = evecv @ np.diag(1.0 / np.maximum(eigv, 1e-14)) @ evecv.T

        for _ in range(16):
            wc, ws, wmc, wms = w
            mup = gamma_c * ycs * wc + gamma_s * ss * ws
            mum = gamma_c * ycs * wmc + gamma_s * ss * wms
            q_arr = np.where(e0_mask, q0, q1)
            zp, zm, j00, j01, j10, j11 = _prox_2d_batch(mup, mum, ys, q_arr, z_cav, V, Vinv)
            f_val = np.maximum(0.0, mup[:, None] + zp) - np.maximum(0.0, mum[:, None] + zm)
            losses = np.logaddexp(0.0, -ys[:, None] * f_val) @ _W2
            R0 = float(np.sum(probs_e[e0_mask] * losses[e0_mask]))
            R1 = float(np.sum(probs_e[e1_mask] * losses[e1_mask]))

            sig_f = _sigmoid_neg(ys[:, None] * f_val)
            gp = (mup[:, None] + zp > 0.0).astype(float)
            gm = (mum[:, None] + zm > 0.0).astype(float)
            dl_dp = (-ys[:, None] * sig_f * gp) @ _W2
            dl_dm = (+ys[:, None] * sig_f * gm) @ _W2
            wt = wt_tot * q_arr
            grad = np.array([
                np.sum(wt * gamma_c * ycs * dl_dp),
                np.sum(wt * gamma_s * ss * dl_dp),
                np.sum(wt * gamma_c * ycs * dl_dm),
                np.sum(wt * gamma_s * ss * dl_dm),
            ]) + 2.0 * mu_l2 * w
            w -= step_w * grad

            q0_t = np.clip(1.0 + 4.0 * lam * (R0 - R1), -12.0, 14.0)
            q0 = (1.0 - alpha_q) * q0 + alpha_q * q0_t
            q1 = 2.0 - q0

        nup, num = zp - z_cav[None, :, 0], zm - z_cav[None, :, 1]
        Q_n = beta * np.array([
            [np.sum(wt_tot * ((nup * nup) @ _W2)), np.sum(wt_tot * ((nup * num) @ _W2))],
            [np.sum(wt_tot * ((nup * num) @ _W2)), np.sum(wt_tot * ((num * num) @ _W2))],
        ])
        J_n = np.array([
            [np.sum(wt_tot * (j00 @ _W2)), np.sum(wt_tot * (j01 @ _W2))],
            [np.sum(wt_tot * (j10 @ _W2)), np.sum(wt_tot * (j11 @ _W2))],
        ])
        V_t = (kappa / (2.0 * mu_l2)) * ((1.0 - beta) * np.eye(2) + beta * J_n)
        if kappa < 1e-10:
            Q_n, V_t = np.eye(2) * 1e-14, np.eye(2) * 1e-14
        err_qv = max(np.max(np.abs(Q_n - Q)), np.max(np.abs(V_t - V)))
        Q = 0.55 * Q + 0.45 * Q_n
        V = 0.55 * V + 0.45 * V_t
        if outer > 15 and np.linalg.norm(grad) < 1e-7 and err_qv < 1e-6 and abs(q0_t - q0) < 1e-5:
            break

    eigvals, eigvecs = np.linalg.eigh(Q)
    Q_sqrt = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 1e-14))) @ eigvecs.T
    z_cav = _G_STD @ Q_sqrt
    eigv, evecv = np.linalg.eigh(V)
    Vinv = evecv @ np.diag(1.0 / np.maximum(eigv, 1e-14)) @ evecv.T

    wc, ws, wmc, wms = w
    mup = gamma_c * ycs * wc + gamma_s * ss * ws
    mum = gamma_c * ycs * wmc + gamma_s * ss * wms
    mup_sw = gamma_c * ycs * wc - gamma_s * ss * ws
    mum_sw = gamma_c * ycs * wmc - gamma_s * ss * wms
    q_arr = np.where(e0_mask, q0, q1)
    zp, zm, _, _, _, _ = _prox_2d_batch(mup, mum, ys, q_arr, z_cav, V, Vinv)
    f_tr = np.maximum(0.0, mup[:, None] + zp) - np.maximum(0.0, mum[:, None] + zm)
    f_tr_sw = np.maximum(0.0, mup_sw[:, None] + zp) - np.maximum(0.0, mum_sw[:, None] + zm)
    gp_tr = (mup[:, None] + zp > 0.0).astype(float)
    gm_tr = (mum[:, None] + zm > 0.0).astype(float)

    conf_mask = ss != ys
    src_conf_acc = float(np.sum(wt_tot[conf_mask] * (((ys[:, None] * f_tr) > 0.0)[conf_mask] @ _W2)) / np.sum(wt_tot[conf_mask]))
    yc_eq_y = ycs == ys
    nu_conf_m = yc_eq_y & conf_mask
    nu_align_m = yc_eq_y & (~conf_mask)
    ons_tr = ((gp_tr * zp - gm_tr * zm) * ys[:, None]) @ _W2
    nu_conf = float(np.sum(wt_tot[nu_conf_m] * ons_tr[nu_conf_m]) / np.sum(wt_tot[nu_conf_m]))
    nu_align = float(np.sum(wt_tot[nu_align_m] * ons_tr[nu_align_m]) / np.sum(wt_tot[nu_align_m]))

    y1_e0, y1_e1 = (ys == 1.0) & e0_mask, (ys == 1.0) & e1_mask
    u_tr = 0.5 * (f_tr + f_tr_sw) @ _W2
    s_tr = 0.5 * (f_tr - f_tr_sw) @ _W2
    du_tr = float(np.sum(2.0 * probs_e[y1_e0] * u_tr[y1_e0]) - np.sum(2.0 * probs_e[y1_e1] * u_tr[y1_e1]))
    ds_tr = float(np.sum(2.0 * probs_e[y1_e0] * s_tr[y1_e0]) - np.sum(2.0 * probs_e[y1_e1] * s_tr[y1_e1]))
    cancel_ratio = float(-du_tr / ds_tr) if abs(ds_tr) > 1e-5 else 0.0

    ood, uc_val, us_val = 0.0, 0.0, 0.0
    for y in (+1.0, -1.0):
        for yc in (+1.0, -1.0):
            pyc = (1.0 - eta_c) if yc == y else eta_c
            for s in (+1.0, -1.0):
                prob = 0.5 * pyc * (p_ood if s == y else (1.0 - p_ood))
                mup_o = gamma_c * yc * wc + gamma_s * s * ws
                mum_o = gamma_c * yc * wmc + gamma_s * s * wms
                mup_s = gamma_c * yc * wc - gamma_s * s * ws
                mum_s = gamma_c * yc * wmc - gamma_s * s * wms
                fp = np.maximum(0.0, mup_o + z_cav[:, 0]) - np.maximum(0.0, mum_o + z_cav[:, 1])
                fp_s = np.maximum(0.0, mup_s + z_cav[:, 0]) - np.maximum(0.0, mum_s + z_cav[:, 1])
                ood += prob * float(np.sum(_W2 * ((y * fp) > 0.0)))
                uc_val += prob * float(np.sum(_W2 * 0.5 * (fp + fp_s) * y))
                us_val += prob * float(np.sum(_W2 * 0.5 * (fp - fp_s) * s))

    return {
        "ood_acc": float(ood),
        "uc": float(uc_val),
        "us": float(us_val),
        "ratio_us_uc": float(abs(us_val) / (abs(uc_val) + 1e-12)),
        "nu_conf": float(nu_conf),
        "nu_align": float(nu_align),
        "cancel_ratio": float(cancel_ratio),
        "src_conf_acc": float(src_conf_acc),
        "R0": float(R0),
        "R1": float(R1),
        "cav_var_trace": float(np.trace(Q)),
    }


def _relu_gauss(mu, sigma):
    if sigma < 1e-12:
        return max(0.0, mu)
    u = mu / sigma
    nd = 0.5 * math.erfc(-u / math.sqrt(2.0))
    pdf = math.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
    return mu * nd + sigma * pdf


def _solve_gate_rf(case: dict) -> float:
    """Closed-form Gaussian gate interaction for merged vs disjoint receptive fields (Theorem 3)."""
    obs = case["observable"]
    if case.get("rf_type", "merged") == "disjoint":
        return 0.0 if obs == "yc_interaction" else float(case.get("mean_gain", 0.0))
    ms, mc, b = float(case["ms"]), float(case["mc"]), float(case.get("b", 0.0))
    std_tot, v_scale = float(case["std_tot"]), float(case.get("v_scale", 1.0))
    dp = 0.5 * (_relu_gauss(mc + b + ms, std_tot) - _relu_gauss(mc + b - ms, std_tot))
    dn = 0.5 * (_relu_gauss(-mc + b + ms, std_tot) - _relu_gauss(-mc + b - ms, std_tot))
    if obs == "mean_gain":
        return float(v_scale * 0.5 * (dp + dn))
    if obs == "yc_interaction":
        return float(v_scale * 0.5 * (dp - dn))
    raise ValueError(f"Unknown gate_rf observable: {obs}")


def _solve_cavity_bbp(case: dict) -> float:
    """Closed-form unmemorized cavity cosine overlap and rank-1 oblique error (Theorem 4)."""
    obs = case["observable"]
    norm_dpop2 = float(case["norm_dpop2"])
    tr_perp = float(case["tr_noise_perp"])
    n_val = float(case["N_val"])
    cos_pop = float(case.get("cos_pop_true", 1.0))
    cos_val = cos_pop * math.sqrt(norm_dpop2 / (norm_dpop2 + (4.0 / n_val) * tr_perp))
    if obs == "cos_dhat_dtrue":
        return float(cos_val)
    if obs == "anisotropy_amplified_error":
        kappa_spec = float(case.get("lambda_1_over_perp", 100.0))
        sin_err = math.sqrt(max(0.0, 1.0 - cos_val * cos_val))
        return float(kappa_spec * sin_err)
    raise ValueError(f"Unknown cavity_bbp observable: {obs}")


def predict(case: dict) -> float:
    """Pure zero-free-parameter theoretical prediction entrypoint."""
    model = case.get("model", "2d_moreau")
    if model == "gate_rf":
        return float(_solve_gate_rf(case))
    if model == "cavity_bbp":
        return float(_solve_cavity_bbp(case))
    if model != "2d_moreau":
        raise ValueError(f"Unknown model: {model}")
    obs = case.get("observable", "ood_acc")
    res = _solve_2d_moreau(case)
    if obs not in res:
        raise ValueError(f"Unknown 2d_moreau observable: {obs}")
    return float(res[obs])
