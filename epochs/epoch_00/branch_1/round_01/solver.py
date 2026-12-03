"""Vectorized zero-free-parameter solver for Refined Hypothesis B:
Multi-Neuron Half-Space Trapping + 2D Cavity Moreau + Loss-Feature Projected LEACE + Transverse BBP."""
import math
import numpy as np

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)
_LOG2 = math.log(2.0)
_CACHE = {}


def _hermgauss_prob(n: int):
    gx, gw = np.polynomial.hermite.hermgauss(n)
    return gx * _SQRT2, gw / math.sqrt(math.pi)


def _make_gh2(n: int):
    gx, gw = _hermgauss_prob(n)
    x1, x2 = np.meshgrid(gx, gx, indexing="ij")
    w1, w2 = np.meshgrid(gw, gw, indexing="ij")
    return np.stack([x1.ravel(), x2.ravel()], axis=0), (w1 * w2).ravel()


_G_WARM, _W_WARM = _make_gh2(5)
_G_MID, _W_MID = _make_gh2(9)
_G_LOOP, _W_LOOP = _make_gh2(11)
_G_FIN, _W_FIN = _make_gh2(21)
_G1X, _G1W = _hermgauss_prob(41)
_LAG_X, _LAG_W = np.polynomial.laguerre.laggauss(24)
_RES_CACHE = {}


def _ndtr_scalar(x: float) -> float:
    return 0.5 * math.erfc(-x / _SQRT2)


def _ndtr_np(x: np.ndarray) -> np.ndarray:
    z = np.abs(x) / _SQRT2
    t = 1.0 / (1.0 + 0.5 * z)
    r = t * np.exp(
        -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (
            -0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (
                -0.82215223 + t * 0.17087277))))))))
    )
    return np.where(x >= 0.0, 1.0 - 0.5 * r, 0.5 * r)


def _sig_neg_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(x, -40.0, 40.0)))


def _log1p_exp_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -35.0, 35.0)
    return np.where(x > 35.0, x, np.where(x < -35.0, np.exp(xc), np.log1p(np.exp(xc))))


def _relu_gauss_np(mu: np.ndarray, sig: float) -> np.ndarray:
    if sig <= 1e-12:
        return np.maximum(0.0, mu)
    u = mu / sig
    return mu * _ndtr_np(u) + sig * (np.exp(-0.5 * np.clip(u * u, 0.0, 80.0)) / _SQRT2PI)


def _relu_gauss_var_np(mu: np.ndarray, sig: float) -> np.ndarray:
    if sig <= 1e-12:
        return np.zeros_like(mu)
    u = mu / sig
    phi = np.exp(-0.5 * np.clip(u * u, 0.0, 80.0)) / _SQRT2PI
    cdf = _ndtr_np(u)
    mean_v = mu * cdf + sig * phi
    e2 = (mu * mu + sig * sig) * cdf + mu * sig * phi
    return np.maximum(0.0, e2 - mean_v * mean_v)


def _sym2_sqrt_inv(d: float, o: float):
    """Exact closed-form square root and inverse of symmetric 2x2 [[d, o], [o, d]]."""
    l1, l2 = max(d + o, 1e-14), max(d - o, 1e-14)
    s1, s2 = math.sqrt(l1), math.sqrt(l2)
    hd, ho = 0.5 * (s1 + s2), 0.5 * (s1 - s2)
    i1, i2 = 1.0 / l1, 1.0 / l2
    id_, io_ = 0.5 * (i1 + i2), 0.5 * (i1 - i2)
    return np.array([[hd, ho], [ho, hd]]), np.array([[id_, io_], [io_, id_]])


def _halley_bisect_vec(lo: np.ndarray, hi: np.ndarray, b0: np.ndarray, qa: np.ndarray, n_iter: int = 12):
    """Safeguarded Newton-bisection solver for u - b0 - qa*sig_neg(u) = 0."""
    flo = lo - b0 - qa * _sig_neg_np(lo)
    fhi = hi - b0 - qa * _sig_neg_np(hi)
    valid = (flo <= 1e-11) & (fhi >= -1e-11)
    x_lin = np.where((lo < -2.0) & (hi > 2.0), 0.0, (b0 + 0.5 * qa) / np.where(qa > -1.5, 1.0 + 0.25 * qa, 1.0))
    x = np.where((qa > -1.5) & (x_lin > lo) & (x_lin < hi), x_lin, 0.5 * (lo + hi))
    lo_w, hi_w = lo.copy(), hi.copy()
    for _ in range(n_iter):
        s = _sig_neg_np(x)
        fx = x - b0 - qa * s
        lo_w = np.where(fx < 0.0, x, lo_w)
        hi_w = np.where(fx >= 0.0, x, hi_w)
        df = 1.0 + qa * s * (1.0 - s)
        xn = x - fx / np.maximum(df, 1e-12)
        x = np.where((df > 1e-6) & (xn > lo_w) & (xn < hi_w), xn, 0.5 * (lo_w + hi_w))
    return np.where(np.abs(flo) < 1e-11, lo, np.where(np.abs(fhi) < 1e-11, hi, x)), valid


def _solve_1d_vec(u0: np.ndarray, q: np.ndarray, a: np.ndarray):
    qa = q * a
    t1 = u0 + qa
    lo_b, hi_b = np.minimum(u0, t1) - 1e-9, np.maximum(u0, t1) + 1e-9
    deg = a <= 1e-14
    conv = qa > -4.0 + 1e-9
    if np.all(conv | deg):
        r, v = _halley_bisect_vec(lo_b, hi_b, u0, qa, 12)
        return ((np.where(deg, u0, r), v | deg),)
    sc = np.maximum(1e-12, 0.5 - np.sqrt(np.maximum(0.0, 0.25 + 1.0 / np.where(~conv, qa, -5.0))))
    fc = np.log((1.0 - sc) / sc)
    r1, v1 = _halley_bisect_vec(lo_b, np.where(conv, hi_b, -fc), u0, qa, 18)
    v1 = np.where(conv, v1 | deg, v1 & (lo_b <= -fc) & ((-fc - u0 - qa * _sig_neg_np(-fc)) >= -1e-10))
    r2, v2 = _halley_bisect_vec(np.where(conv, hi_b, fc), hi_b, u0, qa, 18)
    v2 = (~conv) & (~deg) & v2 & (hi_b >= fc) & ((fc - u0 - qa * _sig_neg_np(fc)) <= 1e-10)
    return ((np.where(deg, u0, r1), v1), (r2, v2))


def _prox_2d_unified(mup: np.ndarray, mum: np.ndarray, y: np.ndarray, q: np.ndarray,
                     zcp: np.ndarray, zcm: np.ndarray, V: np.ndarray, Vinv: np.ndarray,
                     chi_m: float, v_perp: float):
    """Exact 2D Moreau solver + isotropic-init half-subgroup trapping in one stacked pass."""
    v00, v01, v11 = Vinv[0, 0], Vinv[0, 1], Vinv[1, 1]
    V00, V01, V11 = V[0, 0], V[0, 1], V[1, 1]
    shape = mup.shape
    bp, bm = mup + zcp, mum + zcm
    dp_c, dm_c = -bp, -bm

    best_val = np.where((bp <= 1e-9) & (bm <= 1e-9), q * _LOG2, np.inf)
    best_zp, best_zm = zcp.copy(), zcm.copy()
    best_j00, best_j01 = np.ones(shape), np.zeros(shape)
    best_j10, best_j11 = np.zeros(shape), np.ones(shape)
    best_kc = np.zeros(shape, dtype=np.int8)

    def upd(cond, val, zp, zm, j00, j01, j10, j11, kc):
        nonlocal best_val, best_zp, best_zm, best_j00, best_j01, best_j10, best_j11, best_kc
        imp = cond & (val < best_val)
        best_val = np.where(imp, val, best_val)
        best_zp, best_zm = np.where(imp, zp, best_zp), np.where(imp, zm, best_zm)
        best_j00, best_j01 = np.where(imp, j00, best_j00), np.where(imp, j01, best_j01)
        best_j10, best_j11 = np.where(imp, j10, best_j10), np.where(imp, j11, best_j11)
        best_kc = np.where(imp, kc, best_kc)

    z0, o1 = np.zeros(shape), np.ones(shape)
    upd(np.ones(shape, dtype=bool), q * _LOG2 + 0.5 * (v00 * dp_c * dp_c + 2.0 * v01 * dp_c * dm_c + v11 * dm_c * dm_c),
        -mup, -mum, z0, z0, z0, z0, 3)

    zm0 = zcm - (v01 / v11) * dp_c
    dm1_0 = zm0 - zcm
    upd(mum + zm0 <= 1e-7, q * _LOG2 + 0.5 * (v00 * dp_c * dp_c + 2.0 * v01 * dp_c * dm1_0 + v11 * dm1_0 * dm1_0),
        -mup, zm0, z0, z0, np.full(shape, v01 / v11), o1, 1)

    zp0 = zcp - (v01 / v00) * dm_c
    dp2_0 = zp0 - zcp
    upd(mup + zp0 <= 1e-7, q * _LOG2 + 0.5 * (v00 * dp2_0 * dp2_0 + 2.0 * v01 * dp2_0 * dm_c + v11 * dm_c * dm_c),
        zp0, -mum, o1, np.full(shape, v01 / v00), z0, z0, 2)

    d0s, d1s = np.array([1.0, 0.0, 1.0]), np.array([0.0, -1.0, -1.0])
    Vd0s, Vd1s = V00 * d0s + V01 * d1s, V01 * d0s + V11 * d1s
    use_ht = (chi_m > 1e-9) and (v_perp > 1e-12)
    nb = 9 if use_ht else 5
    a_all = np.empty((nb,) + shape)
    a_all[0], a_all[1], a_all[2] = d0s[0] * Vd0s[0], d1s[1] * Vd1s[1], d0s[2] * Vd0s[2] + d1s[2] * Vd1s[2]
    a_all[3], a_all[4] = 1.0 / v11, 1.0 / v00
    u0_list = [y * bp, -y * bm, y * (bp - bm), -y * (mum + zm0), y * (mup + zp0)]

    if use_ht:
        vp_self = (2.0 * V00 * chi_m * v_perp) / max(V00 + chi_m * v_perp, 1e-12)
        vm_self = (2.0 * V11 * chi_m * v_perp) / max(V11 + chi_m * v_perp, 1e-12)
        v00_c, v11_c = 1.0 / v00, 1.0 / v11
        vp_c = (2.0 * v00_c * chi_m * v_perp) / max(v00_c + chi_m * v_perp, 1e-12)
        vm_c = (2.0 * v11_c * chi_m * v_perp) / max(v11_c + chi_m * v_perp, 1e-12)
        bp_adj = bp + (V01 / V11) * (-bm)
        bm_adj = bm + (V01 / V00) * (-bp)
        a_all[5], a_all[6] = 0.5 * vp_self, 0.5 * vp_c
        a_all[7], a_all[8] = 0.5 * vm_self, 0.5 * vm_c
        u0_list.extend([0.5 * y * bp, 0.5 * y * bp_adj, -0.5 * y * bm, -0.5 * y * bm_adj])

    u0_all = np.stack(u0_list, axis=0)
    q_all = np.broadcast_to(q[None, ...], (nb,) + shape)
    roots_list = _solve_1d_vec(u0_all, q_all, a_all)

    for u_root, vmask in roots_list:
        F_all = y[None, ...] * u_root
        s_all = _sig_neg_np(u_root)
        for bi, (gp, gm) in enumerate(((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))):
            Vd0, Vd1, ast = Vd0s[bi], Vd1s[bi], a_all[bi]
            s = s_all[bi]
            zp, zm = zcp + y * q * s * Vd0, zcm + y * q * s * Vd1
            ok_g = ((mup + zp >= -1e-7) == (gp > 0.5)) & ((mum + zm >= -1e-7) == (gm > 0.5))
            c = q * s * (1.0 - s)
            denom = 1.0 + c * ast
            fr = np.maximum(0.0, mup + zp) - np.maximum(0.0, mum + zm)
            dp, dm = zp - zcp, zm - zcm
            val = q * _log1p_exp_np(-y * fr) + 0.5 * (v00 * dp * dp + 2.0 * v01 * dp * dm + v11 * dm * dm)
            coef = c / np.maximum(denom, 1e-12)
            d0, d1 = d0s[bi], d1s[bi]
            upd(vmask[bi] & ok_g & (denom > 1e-6), val, zp, zm,
                1.0 - coef * Vd0 * d0, -coef * Vd0 * d1, -coef * Vd1 * d0, 1.0 - coef * Vd1 * d1, 0)

        zm = -F_all[3] - mum
        s3 = s_all[3]
        den3 = 1.0 + q * s3 * (1.0 - s3) * a_all[3]
        dm1 = zm - zcm
        val3 = q * _log1p_exp_np(y * np.maximum(0.0, mum + zm)) + 0.5 * (v00 * dp_c * dp_c + 2.0 * v01 * dp_c * dm1 + v11 * dm1 * dm1)
        inv3 = 1.0 / np.maximum(den3, 1e-12)
        upd(vmask[3] & (mum + zm >= -1e-7) & (den3 > 1e-6), val3, -mup, zm, z0, z0, (v01 / v11) * inv3, inv3, 1)

        zp = F_all[4] - mup
        s4 = s_all[4]
        den4 = 1.0 + q * s4 * (1.0 - s4) * a_all[4]
        dp2 = zp - zcp
        val4 = q * _log1p_exp_np(-y * np.maximum(0.0, mup + zp)) + 0.5 * (v00 * dp2 * dp2 + 2.0 * v01 * dp2 * dm_c + v11 * dm_c * dm_c)
        inv4 = 1.0 / np.maximum(den4, 1e-12)
        upd(vmask[4] & (mup + zp >= -1e-7) & (den4 > 1e-6), val4, zp, -mum, inv4, (v01 / v00) * inv4, z0, z0, 2)

    hp_out = np.maximum(0.0, mup + best_zp)
    hm_out = np.maximum(0.0, mum + best_zm)
    nup_o, num_o = best_zp - zcp, best_zm - zcm
    dlp_o = -(v00 * nup_o + v01 * num_o)
    dlm_o = -(v01 * nup_o + v11 * num_o)
    dn2p_o, dn2m_o = np.zeros(shape), np.zeros(shape)

    if use_ht:
        # On half-trap branches (indices 5..8), active direction always has q_eff > 0 (convex, unique root in roots_list[0])
        u_ht, vm_ht = roots_list[0][0][5:], roots_list[0][1][5:]
        s_ht = _sig_neg_np(u_ht)

        yqs5 = y * q * s_ht[0]
        u_on5 = bp + vp_self * yqs5
        bnum5 = 0.5 * V01 * yqs5
        tr5 = (y * q > 1e-9) & (bp <= 0.0) & (hp_out <= 1e-9) & vm_ht[0] & (u_on5 > 1e-7) & (bm + bnum5 <= 1e-7)

        yqs6 = y * q * s_ht[1]
        u_on6 = bp_adj + vp_c * yqs6
        bnup6 = 0.5 * vp_c * yqs6 + 0.5 * (V01 / V11) * (-bm)
        tr6 = (y * q > 1e-9) & (bp <= 0.0) & (hp_out <= 1e-9) & (~tr5) & vm_ht[1] & (u_on6 > 1e-7) & (bm > 0.0) & (bm - (V11 - 0.5 * V01) * yqs6 <= 1e-7)

        for tr, u_on, bnup, bnum, yqs, vps in ((tr5, u_on5, 0.5 * vp_self * yqs5, bnum5, yqs5, vp_self),
                                                (tr6, u_on6, bnup6, -bm, yqs6, vp_c)):
            best_zp = np.where(tr, zcp + bnup, best_zp)
            best_zm = np.where(tr, zcm + bnum, best_zm)
            hp_out = np.where(tr, 0.5 * u_on, hp_out)
            hm_out = np.where(tr, 0.0, hm_out)
            dlp_o = np.where(tr, -0.5 * yqs, dlp_o)
            dlm_o = np.where(tr, -(v01 * bnup + v11 * bnum), dlm_o)
            dn2p_o = np.where(tr, (0.5 * vps * yqs) ** 2, dn2p_o)
            best_kc = np.where(tr, 0, best_kc)

        nyqs7 = -y * q * s_ht[2]
        u_on7 = bm + vm_self * nyqs7
        bnup7 = 0.5 * V01 * nyqs7
        tr7 = (-y * q > 1e-9) & (bm <= 0.0) & (hm_out <= 1e-9) & vm_ht[2] & (u_on7 > 1e-7) & (bp + bnup7 <= 1e-7)

        nyqs8 = -y * q * s_ht[3]
        u_on8 = bm_adj + vm_c * nyqs8
        bnum8 = 0.5 * vm_c * nyqs8 + 0.5 * (V01 / V00) * (-bp)
        tr8 = (-y * q > 1e-9) & (bm <= 0.0) & (hm_out <= 1e-9) & (~tr7) & vm_ht[3] & (u_on8 > 1e-7) & (bp > 0.0) & (bp - (V00 - 0.5 * V01) * nyqs8 <= 1e-7)

        for tr, u_on, bnup, bnum, nyqs, vms in ((tr7, u_on7, bnup7, 0.5 * vm_self * nyqs7, nyqs7, vm_self),
                                                 (tr8, u_on8, -bp, bnum8, nyqs8, vm_c)):
            best_zp = np.where(tr, zcp + bnup, best_zp)
            best_zm = np.where(tr, zcm + bnum, best_zm)
            hp_out = np.where(tr, 0.0, hp_out)
            hm_out = np.where(tr, 0.5 * u_on, hm_out)
            dlp_o = np.where(tr, -(v00 * bnup + v01 * bnum), dlp_o)
            dlm_o = np.where(tr, -0.5 * nyqs, dlm_o)
            dn2m_o = np.where(tr, (0.5 * vms * nyqs) ** 2, dn2m_o)
            best_kc = np.where(tr, 0, best_kc)

    return best_zp, best_zm, best_j00, best_j01, best_j10, best_j11, best_kc, hp_out, hm_out, dlp_o, dlm_o, dn2p_o, dn2m_o


def _solve_zero_kappa_sym(gc: float, gs: float, ycs8: np.ndarray, ss8: np.ndarray,
                          pr8: np.ndarray, es8: np.ndarray, mu_l2: float, lam: float) -> np.ndarray:
    w2 = np.array([0.9, 0.1])
    mw, vw = np.zeros(2), np.zeros(2)
    for st in range(1, 281):
        fv = gc * ycs8 * w2[0] + gs * ss8 * w2[1]
        lv = _log1p_exp_np(-fv)
        r0, r1 = float(pr8[es8 == 0] @ lv[es8 == 0]), float(pr8[es8 == 1] @ lv[es8 == 1])
        q0 = 1.0 + 4.0 * lam * (r0 - r1)
        qa = np.where(es8 == 0, q0, 2.0 - q0)
        sg = _sig_neg_np(fv)
        g2 = 2.0 * mu_l2 * w2 - 0.25 * np.array([
            float(np.sum(pr8 * qa * sg * gc * ycs8)),
            float(np.sum(pr8 * qa * sg * gs * ss8)),
        ])
        if float(np.linalg.norm(g2)) < 1e-10:
            break
        lr = 0.08 if st <= 90 else (0.02 if st <= 190 else 0.004)
        b1p, b2p = 1.0 - 0.8 ** st, 1.0 - 0.95 ** st
        mw = 0.8 * mw + 0.2 * g2
        vw = 0.95 * vw + 0.05 * g2 * g2
        w2 -= lr * (mw / b1p) / (np.sqrt(vw / b2p) + 1e-9)
    return np.array([w2[0], w2[1], -w2[0], -w2[1]])


def _expected_aniso_norm(mu_vec: np.ndarray, var_vec: np.ndarray, extra_perp_var: float = 0.0) -> float:
    idx = np.argsort(var_vec)[::-1]
    v_hi0, v_hi1 = float(var_vec[idx[0]]), float(var_vec[idx[1]])
    m_hi0, m_hi1 = float(mu_vec[idx[0]]), float(mu_vec[idx[1]])
    rem_sq = float(mu_vec[idx[2]] ** 2 + mu_vec[idx[3]] ** 2) + float(var_vec[idx[2]] + var_vec[idx[3]]) + max(0.0, extra_perp_var)
    t0 = m_hi0 + math.sqrt(max(0.0, v_hi0)) * _G_FIN[0]
    t1 = m_hi1 + math.sqrt(max(0.0, v_hi1)) * _G_FIN[1]
    return float(np.sqrt(t0 * t0 + t1 * t1 + rem_sq) @ _W_FIN)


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
    m_width = float(case.get("width", 128.0))
    n_cav = float(case.get("n_cav", 4000.0))
    mp = max(1.0, 0.5 * m_width)
    chi_m = (1.0 - 1.0 / mp) if (mp > 1.0 and d_xi > 0.5 * n_samples) else 0.0
    v0 = kappa / (2.0 * mu_l2)
    v_perp = v0 * max(0.0, 1.0 - beta)

    saddle_key = (gc, gs, p0, p1, eta_c, kappa, beta, mu_l2, lam, chi_m)
    res_key = (saddle_key, p_ood, n_samples, m_width, n_cav)
    if res_key in _RES_CACHE:
        return _RES_CACHE[res_key]
    if saddle_key in _CACHE:
        sad = _CACHE[saddle_key]
    else:
        cells8, cells16 = [], []
        for y in (1.0, -1.0):
            for yc in (1.0, -1.0):
                pyc = (1.0 - eta_c) if yc == y else eta_c
                for s in (1.0, -1.0):
                    for e_idx, pe in ((0, p0), (1, p1)):
                        pr = 0.5 * pyc * (pe if s == y else (1.0 - pe))
                        cells16.append((y, yc, s, e_idx, pr, 0.5 * pr))
                        if y > 0.0:
                            cells8.append((yc, s, e_idx, 2.0 * pr, pr))
        a8, a16 = np.array(cells8), np.array(cells16)
        ycs8, ss8, es8, pr8, wt8 = a8[:, 0], a8[:, 1], a8[:, 2].astype(int), a8[:, 3], a8[:, 4]
        ys, ycs, ss, es, probs_e, wt_tot = a16[:, 0], a16[:, 1], a16[:, 2], a16[:, 3].astype(int), a16[:, 4], a16[:, 5]

        if kappa < 1e-10:
            w = _solve_zero_kappa_sym(gc, gs, ycs8, ss8, pr8, es8, mu_l2, lam)
            Q, V, Vinv = np.eye(2) * 1e-14, np.eye(2) * 1e-14, np.eye(2) * 1e14
            mup0 = gc * ycs * w[0] + gs * ss * w[1]
            lv0 = _log1p_exp_np(-ys * mup0)
            r0_0, r1_0 = float(probs_e[es == 0] @ lv0[es == 0]), float(probs_e[es == 1] @ lv0[es == 1])
            q0 = 1.0 + 4.0 * lam * (r0_0 - r1_0)
            zc_f = np.zeros((2, len(_W_FIN)))
            zp_f = zm_f = np.zeros((16, len(_W_FIN)))
            kcode_f = np.zeros((16, len(_W_FIN)), dtype=np.int8)
            hp_f = np.maximum(0.0, mup0[:, None] + zp_f)
            hm_f = np.maximum(0.0, (gc * ycs * w[2] + gs * ss * w[3])[:, None] + zm_f)
            dn2p_f = dn2m_f = np.zeros_like(zp_f)
        else:
            w2 = np.array([0.9, 0.4])
            q0 = 1.0 if lam == 0.0 else 0.5
            q_diag, q_off = max(1e-8, kappa * 0.3), 0.0
            v_diag, v_off = max(1e-8, v0 * (1.0 - 0.5 * beta)), 0.0
            mw, vw = np.zeros(2), np.zeros(2)

            max_st = 166 if v0 < 0.1 else 122
            for st in range(1, max_st):
                G_cur, W_cur = ((_G_LOOP, _W_LOOP) if v0 < 0.1 else (_G_WARM, _W_WARM)) if st <= 65 else ((_G_MID, _W_MID) if (st <= 104 and v0 >= 0.1) else (_G_LOOP, _W_LOOP))
                ng = len(W_cur)
                Qhalf, _ = _sym2_sqrt_inv(q_diag, q_off)
                _, Vinv = _sym2_sqrt_inv(v_diag, v_off)
                V = np.array([[v_diag, v_off], [v_off, v_diag]])

                zc = Qhalf @ G_cur
                mup = (gc * ycs8 * w2[0] + gs * ss8 * w2[1])[:, None]
                qa = np.where(es8 == 0, q0, 2.0 - q0)[:, None]
                zp, zm, j00, j01, j10, j11, _, hp, hm, dlp_m, dlm_m, _, _ = _prox_2d_unified(
                    np.broadcast_to(mup, (8, ng)),
                    np.broadcast_to(-mup, (8, ng)),
                    np.ones((8, ng)),
                    np.broadcast_to(qa, (8, ng)),
                    np.broadcast_to(zc[0][None, :], (8, ng)),
                    np.broadcast_to(zc[1][None, :], (8, ng)),
                    V, Vinv, chi_m if st > 104 else 0.0, v_perp,
                )
                fv = hp - hm
                loss_i = _log1p_exp_np(-fv) @ W_cur
                r0, r1 = float(pr8[es8 == 0] @ loss_i[es8 == 0]), float(pr8[es8 == 1] @ loss_i[es8 == 1])

                nup, num = zp - zc[0][None, :], zm - zc[1][None, :]
                dlp, dlm = dlp_m @ W_cur, dlm_m @ W_cur
                g2 = 2.0 * mu_l2 * w2 + 0.5 * np.array([
                    float(np.sum(wt8 * gc * ycs8 * (dlp - dlm))),
                    float(np.sum(wt8 * gs * ss8 * (dlp - dlm))),
                ])
                qn_diag = 0.5 * beta * float(wt8 @ (((nup * nup) + (num * num)) @ W_cur))
                qn_pm = beta * float(wt8 @ ((nup * num) @ W_cur))
                jn_diag = 0.5 * float(wt8 @ ((j00 + j11) @ W_cur))
                jn_off = 0.5 * float(wt8 @ ((j01 + j10) @ W_cur))

                lr_w = 0.05 if st <= 50 else (0.018 if st <= 98 else 0.005)
                b1p, b2p = 1.0 - 0.7 ** st, 1.0 - 0.9 ** st
                mw = 0.7 * mw + 0.3 * g2
                vw = 0.9 * vw + 0.1 * g2 * g2
                w2 -= lr_w * (mw / b1p) / (np.sqrt(vw / b2p) + 1e-8)

                q0_t = 1.0 + 4.0 * lam * (r0 - r1)
                if lam > 0.0:
                    q0 += 0.06 * float(np.clip(q0_t - q0, -1.5, 1.5))
                vt_diag, vt_off = v0 * ((1.0 - beta) + beta * jn_diag), v0 * beta * jn_off
                err_qv = max(abs(qn_diag - q_diag), abs(qn_pm - q_off), abs(vt_diag - v_diag), abs(vt_off - v_off))
                q_diag, q_off = 0.5 * (q_diag + qn_diag), 0.5 * (q_off + qn_pm)
                v_diag, v_off = 0.5 * (v_diag + vt_diag), 0.5 * (v_off + vt_off)
                if st > 90 and float(np.linalg.norm(g2)) < 2e-4 and err_qv < 1e-5 and (lam == 0.0 or abs(q0_t - q0) < 1e-3):
                    break

            w = np.array([w2[0], w2[1], -w2[0], -w2[1]])
            Q = np.array([[q_diag, q_off], [q_off, q_diag]])
            V = np.array([[v_diag, v_off], [v_off, v_diag]])
            Qhalf, _ = _sym2_sqrt_inv(q_diag, q_off)
            _, Vinv = _sym2_sqrt_inv(v_diag, v_off)
            zc_f = Qhalf @ _G_FIN
            ngf = len(_W_FIN)
            mup16 = (gc * ycs * w[0] + gs * ss * w[1])[:, None]
            mum16 = (gc * ycs * w[2] + gs * ss * w[3])[:, None]
            qa16 = np.where(es == 0, q0, 2.0 - q0)[:, None]
            zp_f, zm_f, _, _, _, _, kcode_f, hp_f, hm_f, _, _, dn2p_f, dn2m_f = _prox_2d_unified(
                np.broadcast_to(mup16, (16, ngf)),
                np.broadcast_to(mum16, (16, ngf)),
                np.broadcast_to(ys[:, None], (16, ngf)),
                np.broadcast_to(qa16, (16, ngf)),
                np.broadcast_to(zc_f[0][None, :], (16, ngf)),
                np.broadcast_to(zc_f[1][None, :], (16, ngf)),
                V, Vinv, chi_m, v_perp,
            )

        sad = (w, Q, V, Vinv, q0, ys, ycs, ss, es, probs_e, wt_tot, zc_f, zp_f, zm_f, kcode_f, hp_f, hm_f, dn2p_f, dn2m_f)
        _CACHE[saddle_key] = sad

    w, Q, V, Vinv, q0, ys, ycs, ss, es, probs_e, wt_tot, zc_f, zp_f, zm_f, kcode_f, hp_f, hm_f, dn2p_f, dn2m_f = sad
    wc, ws, wmc, wms = float(w[0]), float(w[1]), float(w[2]), float(w[3])
    mup = (gc * ycs * wc + gs * ss * ws)[:, None]
    mum = (gc * ycs * wmc + gs * ss * wms)[:, None]
    mup_sw = (gc * ycs * wc - gs * ss * ws)[:, None]
    mum_sw = (gc * ycs * wmc - gs * ss * wms)[:, None]
    yi = ys[:, None]
    qa = np.where(es == 0, q0, 2.0 - q0)[:, None]

    ap, am = mup + zp_f, mum + zm_f
    ftr = hp_f - hm_f
    ftr_sw = np.maximum(0.0, mup_sw + zp_f) - np.maximum(0.0, mum_sw + zm_f)
    s_loss = _sig_neg_np(yi * ftr)
    losses_mat = _log1p_exp_np(-yi * ftr)

    if kappa < 1e-10:
        var_disp_p = var_disp_m = 0.0
        pr_pos = 1.0
        kink_boost_p = kink_boost_m = np.zeros_like(hp_f)
        active_p, active_m = (ap > 0.0).astype(float), (am > 0.0).astype(float)
    else:
        nup, num = zp_f - zc_f[0][None, :], zm_f - zc_f[1][None, :]
        f_rest_p = Vinv[0, 0] * nup + Vinv[0, 1] * num
        f_rest_m = Vinv[1, 0] * nup + Vinv[1, 1] * num
        denom_qs = yi * qa * s_loss
        safe_den = np.where(np.abs(denom_qs) > 1e-12, denom_qs, 1.0)
        gbar_p = np.where(dn2p_f > 0.0, 0.5, np.where((kcode_f == 1) | (kcode_f == 3), np.clip(f_rest_p / safe_den, 0.0, 1.0), (ap > 0.0).astype(float)))
        gbar_m = np.where(dn2m_f > 0.0, 0.5, np.where((kcode_f == 2) | (kcode_f == 3), np.clip(-f_rest_m / safe_den, 0.0, 1.0), (am > 0.0).astype(float)))
        var_disp_p = beta * float(wt_tot @ ((dn2p_f + (v0 ** 2) * (dn2p_f == 0.0) * (qa * s_loss) ** 2 * gbar_p * (1.0 - gbar_p)) @ _W_FIN)) * (1.0 - 1.0 / max(2.0, mp))
        var_disp_m = beta * float(wt_tot @ ((dn2m_f + (v0 ** 2) * (dn2m_f == 0.0) * (qa * s_loss) ** 2 * gbar_m * (1.0 - gbar_m)) @ _W_FIN)) * (1.0 - 1.0 / max(2.0, mp))
        norm_wp2 = wc * wc + ws * ws + (beta / kappa) * float(Q[0, 0])
        edisp_p = (beta / kappa) * var_disp_p
        pr_pos = ((norm_wp2 + edisp_p) ** 2) / (norm_wp2 ** 2 + (edisp_p ** 2) / max(1.0, mp - 1.0))
        kink_boost_p = np.where(((kcode_f == 1) | (kcode_f == 3)) & (dn2p_f == 0.0), gbar_p * (1.0 - gbar_p) * v0 * np.abs(qa) * s_loss, 0.0)
        kink_boost_m = np.where(((kcode_f == 2) | (kcode_f == 3)) & (dn2m_f == 0.0), gbar_m * (1.0 - gbar_m) * v0 * np.abs(qa) * s_loss, 0.0)
        active_p, active_m = gbar_p, gbar_m

    sig_dp, sig_dm = math.sqrt(max(0.0, var_disp_p)), math.sqrt(max(0.0, var_disp_m))
    hp_tr, hm_tr = hp_f + kink_boost_p, hm_f + kink_boost_m
    hp_cv = _relu_gauss_np(mup + zc_f[0][None, :], sig_dp)
    hm_cv = _relu_gauss_np(mum + zc_f[1][None, :], sig_dm)

    acc_i = (((hp_tr - hm_tr) * yi) > 0.0).astype(float) @ _W_FIN
    ons_i = (((ap > 0.0) * zp_f - (am > 0.0) * zm_f) * yi) @ _W_FIN
    u_i = (0.5 * (ftr + ftr_sw)) @ _W_FIN
    s_i = (0.5 * (ftr - ftr_sw)) @ _W_FIN

    conf_m = ss != ys
    src_conf_acc = float((wt_tot[conf_m] @ acc_i[conf_m]) / np.sum(wt_tot[conf_m]))
    clean_conf_m = conf_m & (ycs == ys)
    nu_conf = float((wt_tot[clean_conf_m] @ ons_i[clean_conf_m]) / np.sum(wt_tot[clean_conf_m]))

    m_y1 = ys == 1.0
    sgn_e = np.where(es == 0, 1.0, -1.0)
    du_tr = float(np.sum((sgn_e * 2.0 * probs_e * u_i)[m_y1]))
    ds_tr = float(np.sum((sgn_e * 2.0 * probs_e * s_i)[m_y1]))

    # Exact chain-rule V-REx stiffness & finite-n shortcut risk-gap fluctuation (A2)
    e0_m, e1_m = es == 0, es == 1
    r0_mean = float(probs_e[e0_m] @ (losses_mat[e0_m] @ _W_FIN))
    r1_mean = float(probs_e[e1_m] @ (losses_mat[e1_m] @ _W_FIN))
    var_l0 = max(0.0, float(probs_e[e0_m] @ ((losses_mat[e0_m] ** 2) @ _W_FIN)) - r0_mean * r0_mean)
    var_l1 = max(0.0, float(probs_e[e1_m] @ ((losses_mat[e1_m] ** 2) @ _W_FIN)) - r1_mean * r1_mean)
    sig_dR = math.sqrt(2.0 * (var_l0 + var_l1) / n_samples)

    act_tot = 0.5 * (active_p + active_m)
    dg_e0 = float(probs_e[e0_m] @ ((-yi[e0_m] * gs * ss[e0_m, None] * s_loss[e0_m] * act_tot[e0_m]) @ _W_FIN))
    dg_e1 = float(probs_e[e1_m] @ ((-yi[e1_m] * gs * ss[e1_m, None] * s_loss[e1_m] * act_tot[e1_m]) @ _W_FIN))
    delta_gs = dg_e0 - dg_e1
    h_ss_bar = float(wt_tot @ (((gs ** 2) * s_loss * (1.0 - s_loss) * act_tot) @ _W_FIN))
    denom_stiff = h_ss_bar + 2.0 * mu_l2 + 4.0 * lam * (delta_gs ** 2)
    kappa_clamp = (h_ss_bar + 2.0 * mu_l2) / max(denom_stiff, 1e-12)
    sig_us_n = gs * (2.0 * lam * abs(delta_gs) * sig_dR) / max(denom_stiff, 1e-12) if lam > 0.0 else 0.0

    # Train-vs-Cavity LEACE contrast ratio with exact Cauchy-Schwarz loss-feature correlation (A6)
    hpt1, hmt1 = hp_tr @ _W_FIN, hm_tr @ _W_FIN
    hpt2, hmt2 = (hp_tr ** 2) @ _W_FIN, (hm_tr ** 2) @ _W_FIN
    hpc1, hmc1 = hp_cv @ _W_FIN, hm_cv @ _W_FIN
    hpc2, hmc2 = (hp_cv ** 2) @ _W_FIN, (hm_cv ** 2) @ _W_FIN
    actp_bar, actm_bar = active_p @ _W_FIN, active_m @ _W_FIN

    mu_tr_c, var_tr_c, mu_cv_c, var_cv_c = np.zeros((4, 2)), np.zeros((4, 2)), np.zeros((4, 2)), np.zeros((4, 2))
    perp_tr_acc = 0.0
    for y_idx, yv in enumerate((1.0, -1.0)):
        for e_val in (0, 1):
            cid = 2 * y_idx + e_val
            cm = (ys == yv) & (es == e_val)
            cp = float(np.sum(probs_e[cm]))
            mu_tr_c[cid, 0] = float(probs_e[cm] @ hpt1[cm]) / cp
            mu_tr_c[cid, 1] = float(probs_e[cm] @ hmt1[cm]) / cp
            var_tr_c[cid, 0] = max(0.0, float(probs_e[cm] @ hpt2[cm]) / cp - mu_tr_c[cid, 0] ** 2)
            var_tr_c[cid, 1] = max(0.0, float(probs_e[cm] @ hmt2[cm]) / cp - mu_tr_c[cid, 1] ** 2)
            mu_cv_c[cid, 0] = float(probs_e[cm] @ hpc1[cm]) / cp
            mu_cv_c[cid, 1] = float(probs_e[cm] @ hmc1[cm]) / cp
            var_cv_c[cid, 0] = max(0.0, float(probs_e[cm] @ hpc2[cm]) / cp - mu_cv_c[cid, 0] ** 2)
            var_cv_c[cid, 1] = max(0.0, float(probs_e[cm] @ hmc2[cm]) / cp - mu_cv_c[cid, 1] ** 2)
            perp_tr_acc += (4.0 / n_samples) * (
                var_disp_p * float(probs_e[cm] @ actp_bar[cm]) / cp
                + var_disp_m * float(probs_e[cm] @ actm_bar[cm]) / cp
            )

    u_tr_vec = np.array([
        mu_tr_c[0, 0] - mu_tr_c[1, 0],
        mu_tr_c[2, 1] - mu_tr_c[3, 1],
        mu_tr_c[0, 1] - mu_tr_c[1, 1],
        mu_tr_c[2, 0] - mu_tr_c[3, 0],
    ])
    v_avg_act = 0.5 * (4.0 / n_samples) * (var_tr_c[0, 0] + var_tr_c[1, 0] + var_tr_c[2, 1] + var_tr_c[3, 1])
    h_act_mat = np.where(yi > 0.0, hp_tr, hm_tr)
    cov_hl = float(wt_tot @ (((h_act_mat * losses_mat) @ _W_FIN) - (h_act_mat @ _W_FIN) * (losses_mat @ _W_FIN)))
    var_h_tot = max(1e-12, float(wt_tot @ (((h_act_mat ** 2) @ _W_FIN) - (h_act_mat @ _W_FIN) ** 2)))
    var_l_tot = max(1e-12, 0.5 * (var_l0 + var_l1))
    rho_lh2 = min(1.0, (cov_hl ** 2) / (var_h_tot * var_l_tot))
    eff_clamp2 = (1.0 - rho_lh2) + rho_lh2 * (kappa_clamp ** 2)

    u_sym_modes = np.array([
        (u_tr_vec[0] + u_tr_vec[1]) / _SQRT2,
        (u_tr_vec[0] - u_tr_vec[1]) / _SQRT2,
        u_tr_vec[2],
        u_tr_vec[3],
    ])
    v_sym_modes = np.array([
        eff_clamp2 * v_avg_act,
        v_avg_act,
        (4.0 / n_samples) * (var_tr_c[0, 1] + var_tr_c[1, 1]),
        (4.0 / n_samples) * (var_tr_c[2, 0] + var_tr_c[3, 0]),
    ])
    u_tr_exp = _expected_aniso_norm(u_sym_modes, v_sym_modes, perp_tr_acc)

    u_cv_vec = np.array([
        mu_cv_c[0, 0] - mu_cv_c[1, 0],
        mu_cv_c[2, 1] - mu_cv_c[3, 1],
        mu_cv_c[0, 1] - mu_cv_c[1, 1],
        mu_cv_c[2, 0] - mu_cv_c[3, 0],
    ])
    v_cv_modes = (4.0 / n_cav) * np.array([
        var_cv_c[0, 0] + var_cv_c[1, 0],
        var_cv_c[2, 1] + var_cv_c[3, 1],
        var_cv_c[0, 1] + var_cv_c[1, 1],
        var_cv_c[2, 0] + var_cv_c[3, 0],
    ])
    u_cv_exp = _expected_aniso_norm(u_cv_vec, v_cv_modes, 0.0)

    # OOD evaluation
    s0_v = math.sqrt(max(float(Q[0, 0]), 1e-14))
    s1_v = math.sqrt(max(float(Q[1, 1]), 1e-14))
    rho = float(np.clip(Q[0, 1] / (s0_v * s1_v), -0.999999, 0.999999))
    s1_cond = s1_v * math.sqrt(max(1.0 - rho * rho, 1e-12))

    ood = uc_val = us_val = 0.0
    for y in (1.0, -1.0):
        for yc in (1.0, -1.0):
            pyc = (1.0 - eta_c) if yc == y else eta_c
            for s in (1.0, -1.0):
                prob = 0.5 * pyc * (p_ood if s == y else (1.0 - p_ood))
                mup_o, mum_o = gc * yc * wc + gs * s * ws, gc * yc * wmc + gs * s * wms
                mup_s, mum_s = gc * yc * wc - gs * s * ws, gc * yc * wmc - gs * s * wms
                if kappa < 1e-10:
                    f0 = max(0.0, mup_o) - max(0.0, mum_o)
                    ood += prob * (1.0 if (f0 * y) > 0.0 else 0.0)
                    fs0 = max(0.0, mup_s) - max(0.0, mum_s)
                    uc_val += prob * 0.5 * (f0 + fs0) * y
                    us_val += prob * 0.5 * (f0 - fs0) * s
                else:
                    u_p = mup_o + zc_f[0]
                    u_m = mum_o + zc_f[1]
                    if sig_dp > 1e-8 or sig_dm > 1e-8:
                        f_mean = _relu_gauss_np(u_p, sig_dp) - _relu_gauss_np(u_m, sig_dm)
                        f_var = (_relu_gauss_var_np(u_p, sig_dp) + _relu_gauss_var_np(u_m, sig_dm)) / max(1.0, mp)
                        f_std = np.sqrt(np.maximum(f_var, 1e-16))
                        p_hit = float(_ndtr_np(y * f_mean / f_std) @ _W_FIN)
                    else:
                        z0_1d = s0_v * _G1X
                        a_1d = mup_o + z0_1d
                        mu_z1 = rho * (s1_v / s0_v) * z0_1d
                        if y > 0.0:
                            hit_1d = np.where(a_1d > 0.0, _ndtr_np((a_1d - mum_o - mu_z1) / s1_cond), 0.0)
                        else:
                            hit_1d = np.where(a_1d <= 0.0, 1.0, 1.0 - _ndtr_np((a_1d - mum_o - mu_z1) / s1_cond))
                        p_hit = float(hit_1d @ _G1W)
                    ood += prob * p_hit

                    fp = _relu_gauss_np(u_p, sig_dp) - _relu_gauss_np(u_m, sig_dm)
                    fps = _relu_gauss_np(mup_s + zc_f[0], sig_dp) - _relu_gauss_np(mum_s + zc_f[1], sig_dm)
                    uc_val += prob * float((0.5 * (fp + fps) * y) @ _W_FIN)
                    us_val += prob * float((0.5 * (fp - fps) * s) @ _W_FIN)

    us_abs_mean = abs(us_val)
    if sig_us_n > 1e-12:
        u_rat = us_abs_mean / sig_us_n
        us_folded = us_abs_mean * (2.0 * _ndtr_scalar(u_rat) - 1.0) + 2.0 * sig_us_n * (math.exp(-0.5 * min(u_rat * u_rat, 80.0)) / _SQRT2PI)
    else:
        us_folded = us_abs_mean

    out = {
        "ood_acc": ood,
        "ratio_us_uc": us_folded / (abs(uc_val) + 1e-12),
        "nu_conf": nu_conf,
        "du_tr": du_tr,
        "ds_tr": ds_tr,
        "src_conf_acc": src_conf_acc,
        "leace_u_ratio": u_tr_exp / (u_cv_exp + 1e-12),
        "tr_q": float(Q[0, 0] + Q[1, 1]) + var_disp_p + var_disp_m,
        "pr_pos": pr_pos,
        "w": w,
        "Q": Q,
    }
    _RES_CACHE[res_key] = out
    return out


def _relu_gauss_scalar(mu: float, sigma: float) -> float:
    if sigma < 1e-12:
        return mu if mu > 0.0 else 0.0
    u = mu / sigma
    return mu * _ndtr_scalar(u) + sigma * (math.exp(-0.5 * min(u * u, 80.0)) / _SQRT2PI)


def _solve_disjoint_gain(case: dict) -> float:
    gc, gs = float(case.get("gamma_c", 1.2)), float(case.get("gamma_s", 1.5))
    eta_c, p_al = float(case.get("eta_c", 0.15)), float(case.get("p_align", 0.85))
    mu_l2 = float(case.get("mu_l2", 0.02))
    sig_xi, d_p = float(case.get("sigma_xi", 1.0)), float(case.get("d_p", 64.0))
    cells = [
        (y, yc, s, 0.5 * ((1.0 - eta_c) if yc == y else eta_c) * (p_al if s == y else (1.0 - p_al)))
        for y in (1.0, -1.0) for yc in (1.0, -1.0) for s in (1.0, -1.0)
    ]
    wp, wm = 1.0, -1.0
    mw, vw = [0.0, 0.0], [0.0, 0.0]
    std_p = sig_xi / math.sqrt(max(1.0, d_p))
    for st in range(1, 221):
        sig_p, sig_m = 0.5 * std_p * abs(wp), 0.5 * std_p * abs(wm)
        gp, gm = 2.0 * mu_l2 * wp, 2.0 * mu_l2 * wm
        for y, yc, s, pr in cells:
            ms_p, mc_p = 0.5 * gs * s * wp, 0.5 * gc * yc * wp
            ms_m, mc_m = 0.5 * gs * s * wm, 0.5 * gc * yc * wm
            fv = (_relu_gauss_scalar(ms_p, sig_p) + _relu_gauss_scalar(mc_p, sig_p)
                  - _relu_gauss_scalar(ms_m, sig_m) - _relu_gauss_scalar(mc_m, sig_m))
            e = math.exp(-abs(y * fv))
            sg = (e / (1.0 + e)) if (y * fv) >= 0.0 else (1.0 / (1.0 + e))
            wt = pr * (-y * sg) * 0.5
            gp += wt * (gs * s * _ndtr_scalar(ms_p / max(sig_p, 1e-9)) + gc * yc * _ndtr_scalar(mc_p / max(sig_p, 1e-9)))
            gm -= wt * (gs * s * _ndtr_scalar(ms_m / max(sig_m, 1e-9)) + gc * yc * _ndtr_scalar(mc_m / max(sig_m, 1e-9)))
        if math.hypot(gp, gm) < 1e-9:
            break
        lr = 0.06 if st <= 110 else 0.012
        b1p, b2p = 1.0 - 0.8 ** st, 1.0 - 0.95 ** st
        for k, gk in enumerate((gp, gm)):
            mw[k] = 0.8 * mw[k] + 0.2 * gk
            vw[k] = 0.95 * vw[k] + 0.05 * gk * gk
            upd = lr * (mw[k] / b1p) / (math.sqrt(vw[k] / b2p) + 1e-9)
            if k == 0:
                wp -= upd
            else:
                wm -= upd
    return float(0.25 * gs * (wp - wm))


def _solve_gate_rf(case: dict) -> float:
    obs = case["observable"]
    if case.get("rf_type", "merged") == "disjoint":
        if obs == "yc_interaction":
            return 0.0
        if obs == "gain_yc_ratio":
            return 1.0
        if obs == "mean_gain":
            return float(case["mean_gain"]) if "ms" in case else _solve_disjoint_gain(case)
        raise ValueError(f"Unknown gate_rf observable: {obs}")
    if "ms" in case:
        ms, mc, b = float(case["ms"]), float(case["mc"]), float(case.get("b", 0.0))
        std_tot, v_scale = float(case["std_tot"]), float(case.get("v_scale", 1.0))
        dp = 0.5 * (_relu_gauss_scalar(mc + b + ms, std_tot) - _relu_gauss_scalar(mc + b - ms, std_tot))
        dn = 0.5 * (_relu_gauss_scalar(-mc + b + ms, std_tot) - _relu_gauss_scalar(-mc + b - ms, std_tot))
    else:
        n_tr, d_p = float(case.get("n", 2000.0)), float(case.get("d_p", 64.0))
        sig_xi, p_al = float(case.get("sigma_xi", 1.0)), float(case.get("p_align", 0.85))
        b_bias = float(case.get("b_bias", 0.0))
        gc, gs = float(case.get("gamma_c", 1.2)), float(case.get("gamma_s", 1.5))
        res = _solve_2d_moreau({
            "gamma_c": gc, "gamma_s": gs, "p0": p_al, "p1": p_al,
            "eta_c": float(case.get("eta_c", 0.15)), "p_ood": p_al,
            "n": n_tr, "d_xi": 2.0 * d_p, "kappa_xi": 2.0 * sig_xi * sig_xi / n_tr,
            "mu_l2": float(case.get("mu_l2", 0.02)), "lam": 0.0,
            "width": float(case.get("width", 128.0)),
        })
        w, Q = res["w"], res["Q"]
        s0_v, s1_v = math.sqrt(max(float(Q[0, 0]), 1e-14)), math.sqrt(max(float(Q[1, 1]), 1e-14))
        v_scale = 1.0
        dp = 0.5 * ((_relu_gauss_scalar(gc * float(w[0]) + b_bias + gs * float(w[1]), s0_v)
                     - _relu_gauss_scalar(gc * float(w[0]) + b_bias - gs * float(w[1]), s0_v))
                    - (_relu_gauss_scalar(gc * float(w[2]) + b_bias + gs * float(w[3]), s1_v)
                       - _relu_gauss_scalar(gc * float(w[2]) + b_bias - gs * float(w[3]), s1_v)))
        dn = 0.5 * ((_relu_gauss_scalar(-gc * float(w[0]) + b_bias + gs * float(w[1]), s0_v)
                     - _relu_gauss_scalar(-gc * float(w[0]) + b_bias - gs * float(w[1]), s0_v))
                    - (_relu_gauss_scalar(-gc * float(w[2]) + b_bias + gs * float(w[3]), s1_v)
                       - _relu_gauss_scalar(-gc * float(w[2]) + b_bias - gs * float(w[3]), s1_v)))
    if obs == "mean_gain":
        return float(v_scale * 0.5 * (dp + dn))
    if obs == "yc_interaction":
        return float(v_scale * 0.5 * (dp - dn))
    if obs == "gain_yc_ratio":
        return float(dp / (dn + 1e-12))
    raise ValueError(f"Unknown gate_rf observable: {obs}")


def _solve_cavity_bbp(case: dict) -> float:
    obs = case["observable"]
    norm_dpop2 = float(case["norm_dpop2"])
    tr_perp = float(case["tr_noise_perp"])
    var_par = float(case.get("var_noise_par", 0.0))
    n_val = float(case["N_val"])
    cos_pop = float(case.get("cos_pop_true", 1.0))
    pr_perp = case.get("pr_noise_perp", None)

    t_perp2 = (4.0 / n_val) * tr_perp / max(norm_dpop2, 1e-18)
    s_par = math.sqrt((4.0 / n_val) * var_par / max(norm_dpop2, 1e-18)) if var_par > 1e-16 else 0.0
    par_term = np.abs(1.0 + s_par * _G1X) if s_par > 0.0 else np.array([1.0])
    par_w = _G1W if s_par > 0.0 else np.array([1.0])

    if pr_perp is not None and float(pr_perp) > 0.0:
        # Exact finite-rank Gamma(k = nu_perp/2, scale = t_perp2/k) integration via Gauss-Laguerre
        k_shape = 0.5 * float(pr_perp)
        log_w = (k_shape - 1.0) * np.log(np.maximum(_LAG_X, 1e-30)) - math.lgamma(k_shape)
        w_gam = _LAG_W * np.exp(log_w)
        w_gam /= float(np.sum(w_gam))
        t2_grid = (t_perp2 / k_shape) * _LAG_X  # shape (L,)
        p2 = par_term[:, None] ** 2  # shape (G, 1)
        cos2_mat = (cos_pop * cos_pop) * p2 / (p2 + t2_grid[None, :])
        if obs == "cos_dhat_dtrue":
            return float(par_w @ (np.sqrt(cos2_mat) @ w_gam))
        if obs == "anisotropy_amplified_error":
            lam_rat = float(case.get("lambda_1_over_perp", 100.0))
            return float(lam_rat * (par_w @ (np.sqrt(np.maximum(0.0, 1.0 - cos2_mat)) @ w_gam)))
    else:
        cos2_vec = (cos_pop * cos_pop) * (par_term * par_term) / (par_term * par_term + t_perp2)
        if obs == "cos_dhat_dtrue":
            return float(np.sqrt(cos2_vec) @ par_w)
        if obs == "anisotropy_amplified_error":
            lam_rat = float(case.get("lambda_1_over_perp", 100.0))
            return float(lam_rat * (np.sqrt(np.maximum(0.0, 1.0 - cos2_vec)) @ par_w))
    raise ValueError(f"Unknown cavity_bbp observable: {obs}")


def predict(case: dict) -> float:
    """Pure zero-free-parameter theoretical prediction entrypoint."""
    model = case.get("model", "2d_moreau")
    if model == "gate_rf":
        return float(_solve_gate_rf(case))
    if model in ("cavity_bbp", "resnet18_cavity_bbp"):
        return float(_solve_cavity_bbp(case))
    if model != "2d_moreau":
        raise ValueError(f"Unknown model: {model}")
    obs = case.get("observable", "ood_acc")
    res = _solve_2d_moreau(case)
    if obs not in res:
        raise ValueError(f"Unknown 2d_moreau observable: {obs}")
    return float(res[obs])
