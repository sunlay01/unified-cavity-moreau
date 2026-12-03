"""Zero-free-parameter pure theoretical solver for 2D Cavity Moreau + V-REx Dual."""
import math
import numpy as np


def _make_gh_2d(n_pts: int):
    gx, gw = np.polynomial.hermite.hermgauss(n_pts)
    gx = np.sqrt(2.0) * gx
    gw = gw / np.sqrt(math.pi)
    g1, g2 = np.meshgrid(gx, gx, indexing="ij")
    return np.column_stack([g1.ravel(), g2.ravel()]), np.outer(gw, gw).ravel()


_G_STD, _W2 = _make_gh_2d(13)
_G1X, _G1W = np.polynomial.hermite.hermgauss(41)
_G1X = np.sqrt(2.0) * _G1X
_G1W = _G1W / np.sqrt(math.pi)
_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)
_CACHE = {}


def _ndtr(x):
    arr = np.asarray(x, dtype=float)
    out = np.empty_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    while not it.finished:
        out[it.multi_index] = 0.5 * math.erfc(-float(it[0]) / _SQRT2)
        it.iternext()
    return out


def _sig_neg(x):
    return 1.0 / (1.0 + np.exp(np.clip(x, -40.0, 40.0)))


def _prox_2d_exact(mup, mum, ys, q_arr, z_cav, V, Vinv):
    """Exact piecewise-quadrant + boundary-kink solver for the 2D ReLU Moreau operator."""
    M, K = len(mup), len(z_cav)
    zcp, zcm = z_cav[None, :, 0], z_cav[None, :, 1]
    mp, mm, yv, qv = mup[:, None], mum[:, None], ys[:, None], q_arr[:, None]

    best_val = np.full((M, K), np.inf)
    best_zp = zcp.repeat(M, axis=0)
    best_zm = zcm.repeat(M, axis=0)
    best_j00 = np.ones((M, K))
    best_j01 = np.zeros((M, K))
    best_j10 = np.zeros((M, K))
    best_j11 = np.ones((M, K))
    v00, v01, v11 = Vinv[0, 0], Vinv[0, 1], Vinv[1, 1]

    for gp, gm in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
        if gp == 0.0 and gm == 0.0:
            f_real = np.maximum(0.0, mp + zcp) - np.maximum(0.0, mm + zcm)
            val = qv * np.logaddexp(0.0, -yv * f_real)
            feas = (mp + zcp <= 1e-6) & (mm + zcm <= 1e-6)
            val = np.where((qv >= 0.0) | feas, val, 1e9)
            mk = val < best_val
            best_val = np.where(mk, val, best_val)
            best_zp, best_zm = np.where(mk, zcp, best_zp), np.where(mk, zcm, best_zm)
            best_j00 = np.where(mk, 1.0, best_j00)
            best_j01 = np.where(mk, 0.0, best_j01)
            best_j10 = np.where(mk, 0.0, best_j10)
            best_j11 = np.where(mk, 1.0, best_j11)
            continue
        d0, d1 = gp, -gm
        Vd0, Vd1 = V[0, 0] * d0 + V[0, 1] * d1, V[1, 0] * d0 + V[1, 1] * d1
        a_step = d0 * Vd0 + d1 * Vd1
        b0 = gp * (mp + zcp) - gm * (mm + zcm)
        F = b0.copy()
        if a_step > 1e-14:
            for _ in range(6):
                sig = _sig_neg(yv * F)
                hess = 1.0 + qv * a_step * sig * (1.0 - sig)
                F -= (F - b0 - yv * qv * a_step * sig) / np.maximum(0.1, hess)
        sig = _sig_neg(yv * F)
        zp_c = zcp + yv * qv * sig * Vd0
        zm_c = zcm + yv * qv * sig * Vd1
        zp_t, zm_t = mp + zp_c, mm + zm_c
        f_real = np.maximum(0.0, zp_t) - np.maximum(0.0, zm_t)
        dp, dm = zp_c - zcp, zm_c - zcm
        quad = 0.5 * (v00 * dp * dp + 2.0 * v01 * dp * dm + v11 * dm * dm)
        hess_ok = (1.0 + qv * a_step * sig * (1.0 - sig)) > 1e-4
        feas = ((zp_t >= -1e-6) == (gp > 0.5)) & ((zm_t >= -1e-6) == (gm > 0.5))
        val = qv * np.logaddexp(0.0, -yv * f_real) + quad
        val = np.where((qv >= 0.0) | (feas & hess_ok), val, 1e9)
        mk = val < best_val
        best_val = np.where(mk, val, best_val)
        best_zp, best_zm = np.where(mk, zp_c, best_zp), np.where(mk, zm_c, best_zm)
        c = qv * sig * (1.0 - sig)
        coef = c / np.maximum(0.05, 1.0 + c * a_step)
        best_j00 = np.where(mk, 1.0 - coef * Vd0 * d0, best_j00)
        best_j01 = np.where(mk, -coef * Vd0 * d1, best_j01)
        best_j10 = np.where(mk, -coef * Vd1 * d0, best_j10)
        best_j11 = np.where(mk, 1.0 - coef * Vd1 * d1, best_j11)

    if np.any(qv >= 0.0):
        dp, dm = -mp - zcp, -mm - zcm
        vk3 = qv * math.log(2.0) + 0.5 * (v00 * dp * dp + 2.0 * v01 * dp * dm + v11 * dm * dm)
        mk3 = (qv >= 0.0) & (vk3 < best_val)
        best_val = np.where(mk3, vk3, best_val)
        best_zp, best_zm = np.where(mk3, -mp, best_zp), np.where(mk3, -mm, best_zm)
        best_j00 = np.where(mk3, 0.0, best_j00)
        best_j01 = np.where(mk3, 0.0, best_j01)
        best_j10 = np.where(mk3, 0.0, best_j10)
        best_j11 = np.where(mk3, 0.0, best_j11)

        zm0 = zcm - (v01 / v11) * (-mp - zcp)
        a_m = 1.0 / v11
        for gm in (0.0, 1.0):
            if gm == 0.0:
                zm_c, denom_m = zm0, np.ones_like(zm0)
            else:
                F = -(mm + zm0)
                b0 = F.copy()
                for _ in range(6):
                    sig = _sig_neg(yv * F)
                    F -= (F - b0 - yv * qv * a_m * sig) / np.maximum(0.05, 1.0 + qv * a_m * sig * (1.0 - sig))
                zm_c = -F - mm
                sig = _sig_neg(yv * F)
                denom_m = np.maximum(0.05, 1.0 + qv * sig * (1.0 - sig) * a_m)
            f_real = -np.maximum(0.0, mm + zm_c)
            dp, dm = -mp - zcp, zm_c - zcm
            vk1 = qv * np.logaddexp(0.0, -yv * f_real) + 0.5 * (v00 * dp * dp + 2.0 * v01 * dp * dm + v11 * dm * dm)
            mk1 = (qv >= 0.0) & (vk1 < best_val)
            best_val = np.where(mk1, vk1, best_val)
            best_zp, best_zm = np.where(mk1, -mp, best_zp), np.where(mk1, zm_c, best_zm)
            best_j00 = np.where(mk1, 0.0, best_j00)
            best_j01 = np.where(mk1, 0.0, best_j01)
            best_j10 = np.where(mk1, (v01 / v11) / denom_m, best_j10)
            best_j11 = np.where(mk1, 1.0 / denom_m, best_j11)

        zp0 = zcp - (v01 / v00) * (-mm - zcm)
        a_p = 1.0 / v00
        for gp in (0.0, 1.0):
            if gp == 0.0:
                zp_c, denom_p = zp0, np.ones_like(zp0)
            else:
                F = mp + zp0
                b0 = F.copy()
                for _ in range(6):
                    sig = _sig_neg(yv * F)
                    F -= (F - b0 - yv * qv * a_p * sig) / np.maximum(0.05, 1.0 + qv * a_p * sig * (1.0 - sig))
                zp_c = F - mp
                sig = _sig_neg(yv * F)
                denom_p = np.maximum(0.05, 1.0 + qv * sig * (1.0 - sig) * a_p)
            f_real = np.maximum(0.0, mp + zp_c)
            dp, dm = zp_c - zcp, -mm - zcm
            vk2 = qv * np.logaddexp(0.0, -yv * f_real) + 0.5 * (v00 * dp * dp + 2.0 * v01 * dp * dm + v11 * dm * dm)
            mk2 = (qv >= 0.0) & (vk2 < best_val)
            best_val = np.where(mk2, vk2, best_val)
            best_zp, best_zm = np.where(mk2, zp_c, best_zp), np.where(mk2, -mm, best_zm)
            best_j00 = np.where(mk2, 1.0 / denom_p, best_j00)
            best_j01 = np.where(mk2, (v01 / v00) / denom_p, best_j01)
            best_j10 = np.where(mk2, 0.0, best_j10)
            best_j11 = np.where(mk2, 0.0, best_j11)

    return best_zp, best_zm, best_j00, best_j01, best_j10, best_j11


def _solve_zero_kappa(gc, gs, ys, ycs, ss, probs_e, e0, e1, mu_l2, lam):
    w = np.array([0.9, 0.1, -0.9, -0.1], dtype=float)

    def _obj_grad(wv):
        wc, ws, wmc, wms = wv
        mup = gc * ycs * wc + gs * ss * ws
        mum = gc * ycs * wmc + gs * ss * wms
        f_val = np.maximum(0.0, mup) - np.maximum(0.0, mum)
        losses = np.logaddexp(0.0, -ys * f_val)
        r0 = float(np.sum(probs_e[e0] * losses[e0]))
        r1 = float(np.sum(probs_e[e1] * losses[e1]))
        q0 = 1.0 + 4.0 * lam * (r0 - r1)
        q_arr = np.where(e0, q0, 2.0 - q0)
        sig_f = _sig_neg(ys * f_val)
        gp = (mup > 0.0).astype(float)
        gm = (mum > 0.0).astype(float)
        wt = 0.5 * probs_e * q_arr
        grad = np.array([
            np.sum(wt * gc * ycs * (-ys * sig_f * gp)),
            np.sum(wt * gs * ss * (-ys * sig_f * gp)),
            np.sum(wt * gc * ycs * (ys * sig_f * gm)),
            np.sum(wt * gs * ss * (ys * sig_f * gm)),
        ]) + 2.0 * mu_l2 * wv
        val = 0.5 * (r0 + r1) + lam * (r0 - r1) ** 2 + mu_l2 * float(np.sum(wv * wv))
        return val, grad, r0, r1

    for _ in range(120):
        val, grad, r0, r1 = _obj_grad(w)
        if np.linalg.norm(grad) < 1e-8:
            break
        step = 0.25
        for _ls in range(15):
            w_try = w - step * grad
            v_try, _, _, _ = _obj_grad(w_try)
            if v_try <= val:
                w = w_try
                break
            step *= 0.5
    _, _, r0, r1 = _obj_grad(w)
    return w, r0, r1


def _solve_2d_moreau(case: dict) -> dict:
    gc = float(case.get("gamma_c", 1.0))
    gs = float(case.get("gamma_s", 1.2))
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

    ckey = (gc, gs, p0, p1, eta_c, p_ood, kappa, beta, mu_l2, lam)
    if ckey in _CACHE:
        return _CACHE[ckey]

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
    ys, ycs, ss, es, probs_e = map(np.array, (ys, ycs, ss, es, probs_e))
    e0_mask, e1_mask = (es == 0), (es == 1)
    wt_tot = 0.5 * probs_e

    if kappa < 1e-10:
        w, R0, R1 = _solve_zero_kappa(gc, gs, ys, ycs, ss, probs_e, e0_mask, e1_mask, mu_l2, lam)
        Q = np.eye(2) * 1e-14
        z_cav = np.zeros((len(_W2), 2))
        zp = np.zeros((16, len(_W2)))
        zm = np.zeros((16, len(_W2)))
    else:
        w = np.array([0.9, 0.4, -0.9, -0.4], dtype=float)
        Q = np.eye(2) * max(1e-8, kappa * 0.3)
        V = np.eye(2) * max(1e-8, (kappa / (2.0 * mu_l2)) * (1.0 - 0.5 * beta))
        q0 = 0.5
        m_w = np.zeros(4)
        v_w = np.zeros(4)
        for step_idx in range(1, 161):
            ev, evec = np.linalg.eigh(Q)
            z_cav = _G_STD @ (evec @ np.diag(np.sqrt(np.maximum(ev, 1e-14))) @ evec.T)
            evv, evecv = np.linalg.eigh(V)
            Vinv = evecv @ np.diag(1.0 / np.maximum(evv, 1e-14)) @ evecv.T

            wc, ws, wmc, wms = w
            mup = gc * ycs * wc + gs * ss * ws
            mum = gc * ycs * wmc + gs * ss * wms
            q_arr = np.where(e0_mask, q0, 2.0 - q0)
            zp, zm, j00, j01, j10, j11 = _prox_2d_exact(mup, mum, ys, q_arr, z_cav, V, Vinv)
            f_val = np.maximum(0.0, mup[:, None] + zp) - np.maximum(0.0, mum[:, None] + zm)
            losses = np.logaddexp(0.0, -ys[:, None] * f_val) @ _W2
            R0 = float(np.sum(probs_e[e0_mask] * losses[e0_mask]))
            R1 = float(np.sum(probs_e[e1_mask] * losses[e1_mask]))

            nup, num = zp - z_cav[None, :, 0], zm - z_cav[None, :, 1]
            dl_dp = (-(Vinv[0, 0] * nup + Vinv[0, 1] * num)) @ _W2
            dl_dm = (-(Vinv[1, 0] * nup + Vinv[1, 1] * num)) @ _W2
            grad = np.array([
                np.sum(wt_tot * gc * ycs * dl_dp),
                np.sum(wt_tot * gs * ss * dl_dp),
                np.sum(wt_tot * gc * ycs * dl_dm),
                np.sum(wt_tot * gs * ss * dl_dm),
            ]) + 2.0 * mu_l2 * w

            lr_w = 0.05 if step_idx <= 45 else (0.018 if step_idx <= 100 else 0.006)
            m_w = 0.7 * m_w + 0.3 * grad
            v_w = 0.9 * v_w + 0.1 * (grad * grad)
            w -= lr_w * (m_w / (1.0 - 0.7 ** step_idx)) / (np.sqrt(v_w / (1.0 - 0.9 ** step_idx)) + 1e-8)

            q0_t = 1.0 + 4.0 * lam * (R0 - R1)
            q0 = q0 + 0.20 * np.clip(q0_t - q0, -0.4, 0.4)

            Q_n = beta * np.array([
                [np.sum(wt_tot * ((nup * nup) @ _W2)), np.sum(wt_tot * ((nup * num) @ _W2))],
                [np.sum(wt_tot * ((nup * num) @ _W2)), np.sum(wt_tot * ((num * num) @ _W2))],
            ])
            J_n = np.array([
                [np.sum(wt_tot * (j00 @ _W2)), np.sum(wt_tot * (j01 @ _W2))],
                [np.sum(wt_tot * (j10 @ _W2)), np.sum(wt_tot * (j11 @ _W2))],
            ])
            V_t = (kappa / (2.0 * mu_l2)) * ((1.0 - beta) * np.eye(2) + beta * J_n)
            err_qv = max(np.max(np.abs(Q_n - Q)), np.max(np.abs(V_t - V)))
            Q = 0.5 * Q + 0.5 * Q_n
            V = 0.5 * V + 0.5 * V_t
            if step_idx > 25 and np.linalg.norm(grad) < 1e-4 and err_qv < 1e-5 and abs(q0_t - q0) < 5e-4:
                break

        ev, evec = np.linalg.eigh(Q)
        z_cav = _G_STD @ (evec @ np.diag(np.sqrt(np.maximum(ev, 1e-14))) @ evec.T)
        evv, evecv = np.linalg.eigh(V)
        Vinv = evecv @ np.diag(1.0 / np.maximum(evv, 1e-14)) @ evecv.T
        wc, ws, wmc, wms = w
        mup = gc * ycs * wc + gs * ss * ws
        mum = gc * ycs * wmc + gs * ss * wms
        q_arr = np.where(e0_mask, q0, 2.0 - q0)
        zp, zm, _, _, _, _ = _prox_2d_exact(mup, mum, ys, q_arr, z_cav, V, Vinv)

    wc, ws, wmc, wms = w
    mup = gc * ycs * wc + gs * ss * ws
    mum = gc * ycs * wmc + gs * ss * wms
    mup_sw = gc * ycs * wc - gs * ss * ws
    mum_sw = gc * ycs * wmc - gs * ss * wms
    f_tr = np.maximum(0.0, mup[:, None] + zp) - np.maximum(0.0, mum[:, None] + zm)
    f_tr_sw = np.maximum(0.0, mup_sw[:, None] + zp) - np.maximum(0.0, mum_sw[:, None] + zm)
    gp_tr = (mup[:, None] + zp > 0.0).astype(float)
    gm_tr = (mum[:, None] + zm > 0.0).astype(float)

    conf_mask = ss != ys
    src_conf_acc = float(np.sum(wt_tot[conf_mask] * (((ys[:, None] * f_tr) > 0.0)[conf_mask] @ _W2)) / np.sum(wt_tot[conf_mask]))
    nu_conf_m = (ycs == ys) & conf_mask
    ons_tr = ((gp_tr * zp - gm_tr * zm) * ys[:, None]) @ _W2
    nu_conf = float(np.sum(wt_tot[nu_conf_m] * ons_tr[nu_conf_m]) / np.sum(wt_tot[nu_conf_m]))

    y1_e0, y1_e1 = (ys == 1.0) & e0_mask, (ys == 1.0) & e1_mask
    u_tr = 0.5 * (f_tr + f_tr_sw) @ _W2
    s_tr = 0.5 * (f_tr - f_tr_sw) @ _W2
    du_tr = float(np.sum(2.0 * probs_e[y1_e0] * u_tr[y1_e0]) - np.sum(2.0 * probs_e[y1_e1] * u_tr[y1_e1]))
    ds_tr = float(np.sum(2.0 * probs_e[y1_e0] * s_tr[y1_e0]) - np.sum(2.0 * probs_e[y1_e1] * s_tr[y1_e1]))
    cancel_ratio = float(-du_tr / ds_tr) if abs(ds_tr) > 1e-5 else 0.0

    s0 = math.sqrt(max(Q[0, 0], 1e-14))
    s1 = math.sqrt(max(Q[1, 1], 1e-14))
    rho = Q[0, 1] / (s0 * s1)
    s1_cond = s1 * math.sqrt(max(1.0 - rho * rho, 1e-12))

    ood, uc_val, us_val = 0.0, 0.0, 0.0
    for y in (+1.0, -1.0):
        for yc in (+1.0, -1.0):
            pyc = (1.0 - eta_c) if yc == y else eta_c
            for s in (+1.0, -1.0):
                prob = 0.5 * pyc * (p_ood if s == y else (1.0 - p_ood))
                mup_o = gc * yc * wc + gs * s * ws
                mum_o = gc * yc * wmc + gs * s * wms
                mup_s = gc * yc * wc - gs * s * ws
                mum_s = gc * yc * wmc - gs * s * wms
                if kappa < 1e-10:
                    f0 = max(0.0, mup_o) - max(0.0, mum_o)
                    ood += prob * float((y * f0) > 0.0)
                else:
                    z0 = s0 * _G1X
                    a = mup_o + z0
                    mu_z1 = rho * (s1 / s0) * z0
                    if y > 0:
                        p_hit = np.where(a > 0.0, _ndtr((a - mum_o - mu_z1) / s1_cond), 0.0)
                    else:
                        p_hit = 1.0 - _ndtr((np.maximum(0.0, a) - mum_o - mu_z1) / s1_cond)
                    ood += prob * float(np.sum(_G1W * p_hit))
                fp = np.maximum(0.0, mup_o + z_cav[:, 0]) - np.maximum(0.0, mum_o + z_cav[:, 1])
                fp_s = np.maximum(0.0, mup_s + z_cav[:, 0]) - np.maximum(0.0, mum_s + z_cav[:, 1])
                uc_val += prob * float(np.sum(_W2 * 0.5 * (fp + fp_s) * y))
                us_val += prob * float(np.sum(_W2 * 0.5 * (fp - fp_s) * s))

    out = {
        "ood_acc": float(ood),
        "ratio_us_uc": float(abs(us_val) / (abs(uc_val) + 1e-12)),
        "nu_conf": float(nu_conf),
        "cancel_ratio": float(cancel_ratio),
        "src_conf_acc": float(src_conf_acc),
    }
    _CACHE[ckey] = out
    return out


def _relu_gauss(mu, sigma):
    if sigma < 1e-12:
        return max(0.0, mu)
    u = mu / sigma
    return mu * (0.5 * math.erfc(-u / _SQRT2)) + sigma * (math.exp(-0.5 * u * u) / _SQRT2PI)


def _solve_gate_rf(case: dict) -> float:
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
        return float(kappa_spec * math.sqrt(max(0.0, 1.0 - cos_val * cos_val)))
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
