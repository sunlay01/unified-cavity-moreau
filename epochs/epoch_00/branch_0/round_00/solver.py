"""Zero-free-parameter NumPy-vectorized theoretical solver for 2D Cavity Moreau, Gate-RF, and ResNet-18 Cavity-BBP."""
import math
import numpy as np

_SQRT2 = math.sqrt(2.0)
_SQRTPI = math.sqrt(math.pi)
_SQRT2PI = math.sqrt(2.0 * math.pi)
_LOG2 = math.log(2.0)
_CACHE = {}


def _make_gh1(n: int):
    x, w = np.polynomial.hermite.hermgauss(n)
    return x * _SQRT2, w / _SQRTPI


def _make_gh2(n: int):
    gx, gw = _make_gh1(n)
    x1, x2 = np.meshgrid(gx, gx, indexing="ij")
    w1, w2 = np.meshgrid(gw, gw, indexing="ij")
    return np.stack([x1.ravel(), x2.ravel()], axis=0), (w1 * w2).ravel()


_G_WARM, _W_WARM = _make_gh2(11)
_G_LOOP, _W_LOOP = _make_gh2(17)
_G_FIN, _W_FIN = _make_gh2(21)
_G41_X, _G41_W = _make_gh1(41)
_G7_X, _G7_W = _make_gh1(7)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(40)
_THETA_GL = 0.25 * math.pi * (_GL_X + 1.0)
_U_GL = np.tan(_THETA_GL)
_DU_GL = _GL_W * (0.25 * math.pi) / (np.cos(_THETA_GL) ** 2)

_STATES_8 = [(y, yc, s) for y in (1.0, -1.0) for yc in (1.0, -1.0) for s in (1.0, -1.0)]
_Y8 = np.array([st[0] for st in _STATES_8], dtype=np.float64)
_YC8 = np.array([st[1] for st in _STATES_8], dtype=np.float64)
_S8 = np.array([st[2] for st in _STATES_8], dtype=np.float64)


def _ndtr_scalar(x: float) -> float:
    return 0.5 * math.erfc(-x / _SQRT2)


def _ndtr_np(x: np.ndarray) -> np.ndarray:
    z = np.abs(x) / _SQRT2
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erfc_z = poly * np.exp(-np.minimum(z * z, 100.0))
    return np.where(x >= 0.0, 1.0 - 0.5 * erfc_z, 0.5 * erfc_z)


def _sig_neg_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(x, -60.0, 60.0)))


def _expected_l2_gaussian(mu_vec: np.ndarray, cov_mat: np.ndarray) -> float:
    """Exact E[||X||_2] for X ~ N(mu_vec, cov_mat) via Gurland 1D Laplace-Gauss integral."""
    evals, evecs = np.linalg.eigh(cov_mat)
    evals = np.maximum(evals, 0.0)
    if float(np.max(evals)) < 1e-16:
        return float(np.linalg.norm(mu_vec))
    mu_t2 = (evecs.T @ mu_vec) ** 2
    u2 = _U_GL[:, None] ** 2
    denom = 1.0 + 2.0 * u2 * evals[None, :]
    prod_t = np.prod(denom ** -0.5, axis=1)
    exp_t = np.exp(-np.sum((u2 * mu_t2[None, :]) / denom, axis=1))
    return float((1.0 / _SQRTPI) * np.sum(_DU_GL * (1.0 - prod_t * exp_t) / (_U_GL ** 2)))


def _bisect_newton_batch(lo: np.ndarray, hi: np.ndarray, b0: np.ndarray, y: np.ndarray, qa: np.ndarray):
    flo = lo - b0 - y * qa * _sig_neg_np(y * lo)
    fhi = hi - b0 - y * qa * _sig_neg_np(y * hi)
    valid = (flo <= 1e-10) & (fhi >= -1e-10) & (lo <= hi + 1e-11)
    lo_w, hi_w = np.minimum(lo, hi), np.maximum(lo, hi)
    x = 0.5 * (lo_w + hi_w)
    for _ in range(13):
        s = _sig_neg_np(y * x)
        fx = x - b0 - y * qa * s
        less = fx < 0.0
        lo_w = np.where(less, x, lo_w)
        hi_w = np.where(less, hi_w, x)
        df = 1.0 + qa * s * (1.0 - s)
        xn = x - fx / np.where(df > 1e-7, df, 1.0)
        x = np.where((df > 1e-7) & (xn > lo_w) & (xn < hi_w), xn, 0.5 * (lo_w + hi_w))
    x = np.where(np.abs(flo) < 1e-11, lo, np.where(np.abs(fhi) < 1e-11, hi, x))
    return x, valid


def _solve_1d_branches_batch(b0: np.ndarray, y: np.ndarray, q: np.ndarray, a: np.ndarray):
    """Batched 1D root solver for shape (K, C, M), y: (1, C, 1), q: (1, C, 1), a: (K, 1, 1)."""
    qa = q * a
    t1 = b0 + y * qa
    lo_b, hi_b = np.minimum(b0, t1) - 1e-9, np.maximum(b0, t1) + 1e-9
    nonconvex = qa <= (-4.0 + 1e-9)
    if not np.any(nonconvex):
        r1, v1 = _bisect_newton_batch(lo_b, hi_b, b0, y, qa)
        return [(r1, v1 & (a > 1e-14))]
    qa_safe = np.where(nonconvex, qa, -5.0)
    sc = np.maximum(1e-12, 0.5 - np.sqrt(np.maximum(0.0, 0.25 + 1.0 / qa_safe)))
    fc = np.log((1.0 - sc) / sc)
    r1, v1 = _bisect_newton_batch(lo_b, np.where(nonconvex, -fc, hi_b), b0, y, qa)
    r2, v2 = _bisect_newton_batch(np.where(nonconvex, fc, hi_b + 1.0), hi_b, b0, y, qa)
    pos_a = a > 1e-14
    return [(r1, v1 & pos_a), (r2, v2 & nonconvex & pos_a)]


def _prox_2d_vec(mup: np.ndarray, mum: np.ndarray, y: np.ndarray, q: np.ndarray,
                 zcp: np.ndarray, zcm: np.ndarray, V: np.ndarray, Vinv: np.ndarray):
    """Exact batched 2D Moreau proximal operator over (C, M) via single (5, C, M) root pass."""
    C, M = mup.shape[0], zcp.shape[1]
    v00, v01, v11 = float(Vinv[0, 0]), float(Vinv[0, 1]), float(Vinv[1, 1])
    V00, V01, V11 = float(V[0, 0]), float(V[0, 1]), float(V[1, 1])
    zcp_b = np.broadcast_to(zcp, (C, M))
    zcm_b = np.broadcast_to(zcm, (C, M))

    # Analytical inactive candidates: interior (--), corner, inactive ray_m, inactive ray_p
    cond0 = (mup + zcp_b <= 1e-9) & (mum + zcm_b <= 1e-9)
    best_val = np.where(cond0, q * _LOG2, np.inf)
    best_zp, best_zm = zcp_b.copy(), zcm_b.copy()
    best_j00, best_j01 = np.ones((C, M)), np.zeros((C, M))
    best_j10, best_j11 = np.zeros((C, M)), np.ones((C, M))

    def upd(mask, val, zp, zm, j00, j01, j10, j11):
        nonlocal best_val, best_zp, best_zm, best_j00, best_j01, best_j10, best_j11
        imp = mask & (val < best_val)
        best_val = np.where(imp, val, best_val)
        best_zp = np.where(imp, zp, best_zp)
        best_zm = np.where(imp, zm, best_zm)
        best_j00 = np.where(imp, j00, best_j00)
        best_j01 = np.where(imp, j01, best_j01)
        best_j10 = np.where(imp, j10, best_j10)
        best_j11 = np.where(imp, j11, best_j11)

    dp_c, dm_c = -mup - zcp_b, -mum - zcm_b
    mp_b, mm_b = np.broadcast_to(-mup, (C, M)), np.broadcast_to(-mum, (C, M))
    vk3 = q * _LOG2 + 0.5 * (v00 * dp_c * dp_c + 2.0 * v01 * dp_c * dm_c + v11 * dm_c * dm_c)
    upd(np.ones((C, M), dtype=bool), vk3, mp_b, mm_b, 0.0, 0.0, 0.0, 0.0)

    zm0 = zcm_b - (v01 / v11) * dp_c
    dm1 = zm0 - zcm_b
    val_m0 = q * _LOG2 + 0.5 * (v00 * dp_c * dp_c + 2.0 * v01 * dp_c * dm1 + v11 * dm1 * dm1)
    upd(mum + zm0 <= 1e-7, val_m0, mp_b, zm0, 0.0, 0.0, v01 / v11, 1.0)

    zp0 = zcp_b - (v01 / v00) * dm_c
    dp2 = zp0 - zcp_b
    val_p0 = q * _LOG2 + 0.5 * (v00 * dp2 * dp2 + 2.0 * v01 * dp2 * dm_c + v11 * dm_c * dm_c)
    upd(mup + zp0 <= 1e-7, val_p0, zp0, mm_b, 1.0, v01 / v00, 0.0, 0.0)

    # Batch all 5 active 1D problems: 0:(+,-), 1:(-,+), 2:(+,+), 3:(zp=-mup, zm>-mum), 4:(zm=-mum, zp>-mup)
    d0 = np.array([1.0, 0.0, 1.0])
    d1 = np.array([0.0, -1.0, -1.0])
    Vd0 = V00 * d0 + V01 * d1
    Vd1 = V01 * d0 + V11 * d1
    a_5 = np.array([d0[0] * Vd0[0], d1[1] * Vd1[1], d0[2] * Vd0[2] + d1[2] * Vd1[2], 1.0 / v11, 1.0 / v00])[:, None, None]
    b0_5 = np.stack([
        mup + zcp_b,
        -(mum + zcm_b),
        (mup + zcp_b) - (mum + zcm_b),
        -(mum + zm0),
        mup + zp0,
    ], axis=0)

    for F5, vm5 in _solve_1d_branches_batch(b0_5, y[None, :, :], q[None, :, :], a_5):
        s5 = _sig_neg_np(y[None, :, :] * F5)
        c5 = q[None, :, :] * s5 * (1.0 - s5)
        den5 = 1.0 + c5 * a_5

        for k_idx, (gp, gm) in enumerate(((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))):
            sk, ck, denk = s5[k_idx], c5[k_idx], den5[k_idx]
            zp = zcp_b + y * q * sk * Vd0[k_idx]
            zm = zcm_b + y * q * sk * Vd1[k_idx]
            ok_p = (mup + zp >= -1e-7) if gp > 0.5 else (mup + zp <= 1e-7)
            ok_m = (mum + zm >= -1e-7) if gm > 0.5 else (mum + zm <= 1e-7)
            ok = vm5[k_idx] & ok_p & ok_m & (denk > 1e-6)
            fr = np.maximum(mup + zp, 0.0) - np.maximum(mum + zm, 0.0)
            dp, dm = zp - zcp_b, zm - zcm_b
            val = q * np.logaddexp(0.0, -y * fr) + 0.5 * (v00 * dp * dp + 2.0 * v01 * dp * dm + v11 * dm * dm)
            coef = ck / np.where(denk > 1e-6, denk, 1.0)
            upd(ok, val, zp, zm,
                1.0 - coef * Vd0[k_idx] * d0[k_idx], -coef * Vd0[k_idx] * d1[k_idx],
                -coef * Vd1[k_idx] * d0[k_idx], 1.0 - coef * Vd1[k_idx] * d1[k_idx])

        # k=3: ray zp = -mup, zm > -mum
        zm3 = -F5[3] - mum
        den3 = den5[3]
        ok3 = vm5[3] & (mum + zm3 >= -1e-7) & (den3 > 1e-6)
        dm3 = zm3 - zcm_b
        val3 = q * np.logaddexp(0.0, y * np.maximum(mum + zm3, 0.0)) + 0.5 * (v00 * dp_c * dp_c + 2.0 * v01 * dp_c * dm3 + v11 * dm3 * dm3)
        ds3 = np.where(den3 > 1e-6, den3, 1.0)
        upd(ok3, val3, mp_b, zm3, 0.0, 0.0, (v01 / v11) / ds3, 1.0 / ds3)

        # k=4: ray zm = -mum, zp > -mup
        zp4 = F5[4] - mup
        den4 = den5[4]
        ok4 = vm5[4] & (mup + zp4 >= -1e-7) & (den4 > 1e-6)
        dp4 = zp4 - zcp_b
        val4 = q * np.logaddexp(0.0, -y * np.maximum(mup + zp4, 0.0)) + 0.5 * (v00 * dp4 * dp4 + 2.0 * v01 * dp4 * dm_c + v11 * dm_c * dm_c)
        ds4 = np.where(den4 > 1e-6, den4, 1.0)
        upd(ok4, val4, zp4, mm_b, 1.0 / ds4, (v01 / v00) / ds4, 0.0, 0.0)

    return best_zp, best_zm, best_j00, best_j01, best_j10, best_j11


def _mat_sqrt_inv_2x2(Q: np.ndarray, V: np.ndarray):
    a, b, d = float(Q[0, 0]), float(Q[0, 1]), float(Q[1, 1])
    tr, df = 0.5 * (a + d), 0.5 * (a - d)
    r = math.hypot(df, b)
    l1, l2 = max(tr + r, 1e-14), max(tr - r, 1e-14)
    if r < 1e-15:
        Qhalf = np.array([[math.sqrt(l1), 0.0], [0.0, math.sqrt(l2)]])
    else:
        vx, vy = (l1 - d, b) if abs(b) > 1e-15 else ((1.0, 0.0) if df >= 0.0 else (0.0, 1.0))
        nrm = math.hypot(vx, vy)
        c, s = vx / nrm, vy / nrm
        sq1, sq2 = math.sqrt(l1), math.sqrt(l2)
        Qhalf = np.array([[c * c * sq1 + s * s * sq2, c * s * (sq1 - sq2)],
                          [c * s * (sq1 - sq2), s * s * sq1 + c * c * sq2]])
    va, vb, vd = float(V[0, 0]), float(V[0, 1]), float(V[1, 1])
    vtr, vdf = 0.5 * (va + vd), 0.5 * (va - vd)
    vr = math.hypot(vdf, vb)
    vl1, vl2 = max(vtr + vr, 1e-14), max(vtr - vr, 1e-14)
    if vr < 1e-15:
        Vinv = np.array([[1.0 / vl1, 0.0], [0.0, 1.0 / vl2]])
    else:
        vx, vy = (vl1 - vd, vb) if abs(vb) > 1e-15 else ((1.0, 0.0) if vdf >= 0.0 else (0.0, 1.0))
        nrm = math.hypot(vx, vy)
        c, s = vx / nrm, vy / nrm
        iv1, iv2 = 1.0 / vl1, 1.0 / vl2
        Vinv = np.array([[c * c * iv1 + s * s * iv2, c * s * (iv1 - iv2)],
                         [c * s * (iv1 - iv2), s * s * iv1 + c * c * iv2]])
    return Qhalf, Vinv


def _solve_zero_kappa_node(gc: float, gs: float, p0_v: np.ndarray, p1_v: np.ndarray,
                           mu_l2: float, lam: float, n_s: float, xr: float, w_init: np.ndarray):
    w = w_init.copy()
    for _ in range(55):
        mup, mum = gc * _YC8 * w[0] + gs * _S8 * w[1], gc * _YC8 * w[2] + gs * _S8 * w[3]
        gp, gm = (mup > 0.0).astype(np.float64), (mum > 0.0).astype(np.float64)
        f = np.maximum(mup, 0.0) - np.maximum(mum, 0.0)
        ell = np.logaddexp(0.0, -_Y8 * f)
        sig = _sig_neg_np(_Y8 * f)
        r0, r1 = float(p0_v @ ell), float(p1_v @ ell)
        J = np.column_stack([gc * _YC8 * gp, gs * _S8 * gp, -gc * _YC8 * gm, -gs * _S8 * gm])
        dl = -_Y8 * sig
        gr0, gr1 = J.T @ (p0_v * dl), J.T @ (p1_v * dl)
        if lam > 0.0 and abs(xr) > 1e-12 and n_s > 0.0:
            v0 = max(1e-12, float(p0_v @ (ell * ell) - r0 * r0))
            v1 = max(1e-12, float(p1_v @ (ell * ell) - r1 * r1))
            sig_dR = math.sqrt(2.0 * (v0 + v1) / n_s)
            gv = J.T @ (p0_v * (2.0 * (ell - r0) * dl) + p1_v * (2.0 * (ell - r1) * dl))
            gap = (r0 - r1) + sig_dR * xr
            ggap = (gr0 - gr1) + (gv / (n_s * sig_dR)) * xr
        else:
            gap, ggap = r0 - r1, gr0 - gr1
        obj = 0.5 * (r0 + r1) + lam * gap * gap + mu_l2 * float(w @ w)
        grad = 0.5 * (gr0 + gr1) + 2.0 * lam * gap * ggap + 2.0 * mu_l2 * w
        if float(np.linalg.norm(grad)) < 1e-11:
            break
        d2l = sig * (1.0 - sig)
        H = (J.T * (0.5 * (p0_v + p1_v) * d2l)) @ J + 2.0 * lam * np.outer(ggap, ggap) + 2.0 * mu_l2 * np.eye(4)
        step = np.linalg.solve(H + 1e-7 * np.eye(4), grad)
        al = 1.0
        while al > 1e-3:
            wn = w - al * step
            fn = np.maximum(gc * _YC8 * wn[0] + gs * _S8 * wn[1], 0.0) - np.maximum(gc * _YC8 * wn[2] + gs * _S8 * wn[3], 0.0)
            en = np.logaddexp(0.0, -_Y8 * fn)
            r0n, r1n = float(p0_v @ en), float(p1_v @ en)
            if lam > 0.0 and abs(xr) > 1e-12 and n_s > 0.0:
                v0n = max(1e-12, float(p0_v @ (en * en) - r0n * r0n))
                v1n = max(1e-12, float(p1_v @ (en * en) - r1n * r1n))
                gapn = (r0n - r1n) + math.sqrt(2.0 * (v0n + v1n) / n_s) * xr
            else:
                gapn = r0n - r1n
            if 0.5 * (r0n + r1n) + lam * gapn * gapn + mu_l2 * float(wn @ wn) <= obj + 1e-11:
                w = wn
                break
            al *= 0.5
        else:
            w = w - 0.05 * step
    return w


def _eval_ood_and_ratio(w: np.ndarray, Q: np.ndarray, z_cav: np.ndarray, w_fin: np.ndarray,
                        kappa: float, gc: float, gs: float, eta_c: float, p_ood: float):
    wc, ws, wmc, wms = float(w[0]), float(w[1]), float(w[2]), float(w[3])
    p_ood_v = 0.5 * np.where(_YC8 == _Y8, 1.0 - eta_c, eta_c) * np.where(_S8 == _Y8, p_ood, 1.0 - p_ood)
    mup_o = gc * _YC8 * wc + gs * _S8 * ws
    mum_o = gc * _YC8 * wmc + gs * _S8 * wms
    mup_os = gc * _YC8 * wc - gs * _S8 * ws
    mum_os = gc * _YC8 * wmc - gs * _S8 * wms
    if kappa < 1e-10:
        f0 = np.maximum(mup_o, 0.0) - np.maximum(mum_o, 0.0)
        ood = float(p_ood_v @ ((f0 > 0.0) == (_Y8 > 0.0)).astype(np.float64))
    else:
        s0, s1 = math.sqrt(max(float(Q[0, 0]), 1e-14)), math.sqrt(max(float(Q[1, 1]), 1e-14))
        rho = float(Q[0, 1]) / (s0 * s1)
        s1_c = s1 * math.sqrt(max(1.0 - rho * rho, 1e-12))
        z0 = s0 * _G41_X[None, :]
        a_mat = mup_o[:, None] + z0
        mu_z1 = rho * (s1 / s0) * z0
        cdf_v = _ndtr_np((a_mat - mum_o[:, None] - mu_z1) / s1_c)
        hit_pos = np.where(a_mat > 0.0, cdf_v, 0.0)
        hit_neg = np.where(a_mat <= 0.0, 1.0, 1.0 - cdf_v)
        ood = float(p_ood_v @ (np.where(_Y8[:, None] > 0.0, hit_pos, hit_neg) @ _G41_W))
    fp = np.maximum(mup_o[:, None] + z_cav[0:1, :], 0.0) - np.maximum(mum_o[:, None] + z_cav[1:2, :], 0.0)
    fps = np.maximum(mup_os[:, None] + z_cav[0:1, :], 0.0) - np.maximum(mum_os[:, None] + z_cav[1:2, :], 0.0)
    uc_val = float(p_ood_v @ (((0.5 * (fp + fps)) @ w_fin) * _Y8))
    us_val = float(p_ood_v @ (((0.5 * (fp - fps)) @ w_fin) * _S8))
    return ood, abs(us_val) / (abs(uc_val) + 1e-12)


def _readout_observables(w: np.ndarray, Q: np.ndarray, V: np.ndarray, q0: float, kappa: float,
                         gc: float, gs: float, eta_c: float, p_ood: float,
                         ys: np.ndarray, ycs: np.ndarray, ss: np.ndarray, es: np.ndarray,
                         probs_e: np.ndarray, wt_tot: np.ndarray):
    wc, ws, wmc, wms = float(w[0]), float(w[1]), float(w[2]), float(w[3])
    mup = (gc * ycs * wc + gs * ss * ws)[:, None]
    mum = (gc * ycs * wmc + gs * ss * wms)[:, None]
    mup_sw = (gc * ycs * wc - gs * ss * ws)[:, None]
    mum_sw = (gc * ycs * wmc - gs * ss * wms)[:, None]
    y_col = ys[:, None]

    if kappa < 1e-10:
        z_cav = np.zeros((2, 1))
        w_fin = np.array([1.0])
        zp, zm = np.zeros((16, 1)), np.zeros((16, 1))
        j00 = j11 = np.ones((16, 1))
        j01 = j10 = np.zeros((16, 1))
        Vinv = np.eye(2)
    else:
        Qhalf, Vinv = _mat_sqrt_inv_2x2(Q, V)
        z_cav = Qhalf @ _G_FIN
        w_fin = _W_FIN
        qa = np.where(es == 0, q0, 2.0 - q0)[:, None]
        zp, zm, j00, j01, j10, j11 = _prox_2d_vec(mup, mum, y_col, qa, z_cav[0:1, :], z_cav[1:2, :], V, Vinv)

    ap, am = mup + zp, mum + zm
    hp, hm = np.maximum(ap, 0.0), np.maximum(am, 0.0)
    ftr = hp - hm
    ftr_sw = np.maximum(mup_sw + zp, 0.0) - np.maximum(mum_sw + zm, 0.0)
    ell_mat = np.logaddexp(0.0, -y_col * ftr)

    acc_i = ((ftr > 0.0) == (y_col > 0.0)).astype(np.float64) @ w_fin
    ons_i = ((((ap > 0.0) * zp - (am > 0.0) * zm) * y_col) @ w_fin)
    u_i = (0.5 * (ftr + ftr_sw)) @ w_fin
    s_i = (0.5 * (ftr - ftr_sw)) @ w_fin

    conf_m = ss != ys
    clean_conf_m = conf_m & (ycs == ys)
    src_conf_acc = float(np.sum(wt_tot[conf_m] * acc_i[conf_m]) / np.sum(wt_tot[conf_m]))
    nu_conf = float(np.sum(wt_tot[clean_conf_m] * ons_i[clean_conf_m]) / np.sum(wt_tot[clean_conf_m]))

    m_y1 = ys > 0.0
    sgn_e = np.where(es == 0, 1.0, -1.0)
    du_tr = float(np.sum(sgn_e[m_y1] * 2.0 * probs_e[m_y1] * u_i[m_y1]))
    ds_tr = float(np.sum(sgn_e[m_y1] * 2.0 * probs_e[m_y1] * s_i[m_y1]))

    ood, ratio_us_uc = _eval_ood_and_ratio(w, Q, z_cav, w_fin, kappa, gc, gs, eta_c, p_ood)
    hpc = np.maximum(mup + z_cav[0:1, :], 0.0)
    hmc = np.maximum(mum + z_cav[1:2, :], 0.0)
    return {
        "ood_acc": ood, "ratio_us_uc": ratio_us_uc, "nu_conf": nu_conf,
        "du_tr": du_tr, "ds_tr": ds_tr, "src_conf_acc": src_conf_acc,
        "hp": hp, "hm": hm, "hpc": hpc, "hmc": hmc, "ell_mat": ell_mat,
        "w_fin": w_fin, "z_cav": z_cav, "Vinv": Vinv,
        "jm": (j00 @ w_fin, j01 @ w_fin, j10 @ w_fin, j11 @ w_fin),
    }


def _solve_2d_moreau(case: dict) -> dict:
    gc, gs = float(case.get("gamma_c", 1.0)), float(case.get("gamma_s", 1.2))
    p0, p1 = float(case.get("p0", 0.95)), float(case.get("p1", 0.75))
    eta_c, p_ood = float(case.get("eta_c", 0.15)), float(case.get("p_ood", 0.10))
    kappa = float(case.get("kappa_xi", 0.0))
    n_s = float(case.get("n", 1000.0))
    d_xi = float(case.get("d_xi", 3000.0))
    beta = float(case.get("beta_xi", n_s / d_xi))
    mu_l2, lam = float(case.get("mu_l2", 0.02)), float(case.get("lam", 50.0))
    n_cav = float(case.get("n_cav", 4000.0))

    ckey = (gc, gs, p0, p1, eta_c, p_ood, kappa, beta, mu_l2, lam, n_s, n_cav)
    if ckey in _CACHE:
        return _CACHE[ckey]

    ys_l, ycs_l, ss_l, es_l, pr_l = [], [], [], [], []
    for y in (1.0, -1.0):
        for yc in (1.0, -1.0):
            pyc = (1.0 - eta_c) if yc == y else eta_c
            for s in (1.0, -1.0):
                for e_idx, pe in ((0, p0), (1, p1)):
                    ys_l.append(y); ycs_l.append(yc); ss_l.append(s); es_l.append(e_idx)
                    pr_l.append(0.5 * pyc * (pe if s == y else (1.0 - pe)))
    ys = np.array(ys_l); ycs = np.array(ycs_l); ss = np.array(ss_l); es = np.array(es_l, dtype=np.int64)
    probs_e = np.array(pr_l); wt_tot = 0.5 * probs_e
    y_col = ys[:, None]
    p0_v = 0.5 * np.where(_YC8 == _Y8, 1.0 - eta_c, eta_c) * np.where(_S8 == _Y8, p0, 1.0 - p0)
    p1_v = 0.5 * np.where(_YC8 == _Y8, 1.0 - eta_c, eta_c) * np.where(_S8 == _Y8, p1, 1.0 - p1)

    if kappa < 1e-10:
        w0 = _solve_zero_kappa_node(gc, gs, p0_v, p1_v, mu_l2, lam, n_s, 0.0, np.array([1.0, 0.15, -1.0, -0.15]))
        Q = np.array([[1e-14, 0.0], [0.0, 1e-14]])
        V = np.array([[1e-14, 0.0], [0.0, 1e-14]])
        f0 = np.maximum(gc * _YC8 * w0[0] + gs * _S8 * w0[1], 0.0) - np.maximum(gc * _YC8 * w0[2] + gs * _S8 * w0[3], 0.0)
        e0 = np.logaddexp(0.0, -_Y8 * f0)
        q0 = 1.0 + 4.0 * lam * float(p0_v @ e0 - p1_v @ e0)
    else:
        w0 = np.array([0.9, 0.4, -0.9, -0.4], dtype=np.float64)
        q_init = max(1e-8, kappa * 0.3)
        v_init = max(1e-8, (kappa / (2.0 * mu_l2)) * (1.0 - 0.5 * beta))
        Q = np.array([[q_init, 0.0], [0.0, q_init]], dtype=np.float64)
        V = np.array([[v_init, 0.0], [0.0, v_init]], dtype=np.float64)
        q0 = 1.0 if lam == 0.0 else 0.5
        m_w, v_w = np.zeros(4), np.zeros(4)

        for step_idx in range(1, 136):
            g_grid, w_grid = (_G_WARM, _W_WARM) if step_idx <= 45 else (_G_LOOP, _W_LOOP)
            Qhalf, Vinv = _mat_sqrt_inv_2x2(Q, V)
            z_cav = Qhalf @ g_grid
            mup = (gc * ycs * w0[0] + gs * ss * w0[1])[:, None]
            mum = (gc * ycs * w0[2] + gs * ss * w0[3])[:, None]
            qa = np.where(es == 0, q0, 2.0 - q0)[:, None]
            zp, zm, j00, j01, j10, j11 = _prox_2d_vec(mup, mum, y_col, qa, z_cav[0:1, :], z_cav[1:2, :], V, Vinv)

            fv = np.maximum(mup + zp, 0.0) - np.maximum(mum + zm, 0.0)
            loss_i = np.logaddexp(0.0, -y_col * fv) @ w_grid
            r0 = float(probs_e[es == 0] @ loss_i[es == 0])
            r1 = float(probs_e[es == 1] @ loss_i[es == 1])

            nup, num = zp - z_cav[0:1, :], zm - z_cav[1:2, :]
            dlp = -((Vinv[0, 0] * nup + Vinv[0, 1] * num) @ w_grid)
            dlm = -((Vinv[1, 0] * nup + Vinv[1, 1] * num) @ w_grid)
            grad = 2.0 * mu_l2 * w0 + np.array([
                np.sum(wt_tot * gc * ycs * dlp), np.sum(wt_tot * gs * ss * dlp),
                np.sum(wt_tot * gc * ycs * dlm), np.sum(wt_tot * gs * ss * dlm),
            ])

            q00 = float(wt_tot @ ((nup * nup) @ w_grid)) * beta
            q01 = float(wt_tot @ ((nup * num) @ w_grid)) * beta
            q11 = float(wt_tot @ ((num * num) @ w_grid)) * beta
            Qn = np.array([[q00, q01], [q01, q11]])

            j00m = float(wt_tot @ (j00 @ w_grid))
            j01m = float(wt_tot @ (j01 @ w_grid))
            j10m = float(wt_tot @ (j10 @ w_grid))
            j11m = float(wt_tot @ (j11 @ w_grid))
            sv = kappa / (2.0 * mu_l2)
            Vt = np.array([
                [sv * ((1.0 - beta) + beta * j00m), sv * beta * j01m],
                [sv * beta * j10m, sv * ((1.0 - beta) + beta * j11m)],
            ])
            Vt = 0.5 * (Vt + Vt.T)

            lr_w = 0.05 if step_idx <= 45 else (0.018 if step_idx <= 95 else 0.006)
            b1p, b2p = 1.0 - 0.7 ** step_idx, 1.0 - 0.9 ** step_idx
            m_w = 0.7 * m_w + 0.3 * grad
            v_w = 0.9 * v_w + 0.1 * (grad * grad)
            w0 = w0 - lr_w * (m_w / b1p) / (np.sqrt(v_w / b2p) + 1e-8)

            q0_t = 1.0 + 4.0 * lam * (r0 - r1)
            if lam > 0.0:
                q0 += 0.065 * max(-1.5, min(1.5, q0_t - q0))

            err_qv = max(float(np.max(np.abs(Qn - Q))), float(np.max(np.abs(Vt - V))))
            Q = 0.5 * Q + 0.5 * Qn
            V = 0.5 * V + 0.5 * Vt
            if step_idx > 50 and float(np.linalg.norm(grad)) < 2e-4 and err_qv < 1e-5 and (lam == 0.0 or abs(q0_t - q0) < 1e-3):
                break

    base_obs = _readout_observables(w0, Q, V, q0, kappa, gc, gs, eta_c, p_ood, ys, ycs, ss, es, probs_e, wt_tot)

    # Exact within-(y,e) cell moments & V-REx Schur-screened 4x4 LEACE contrast expectation
    hp, hm, hpc, hmc = base_obs["hp"], base_obs["hm"], base_obs["hpc"], base_obs["hmc"]
    ell_mat, w_fin = base_obs["ell_mat"], base_obs["w_fin"]
    cell_pr = np.zeros(4)
    mh_tr, mhh_tr = np.zeros((4, 2)), np.zeros((4, 2, 2))
    mh_cv, mhh_cv = np.zeros((4, 2)), np.zeros((4, 2, 2))
    ml_tr, mll_tr, mhl_tr = np.zeros(4), np.zeros(4), np.zeros((4, 2))

    for i in range(16):
        cid = (0 if ys[i] > 0.0 else 2) + int(es[i])
        pr = probs_e[i]
        cell_pr[cid] += pr
        wt_row = pr * w_fin
        h_p, h_m, l_r = hp[i], hm[i], ell_mat[i]
        mh_tr[cid, 0] += float(wt_row @ h_p); mh_tr[cid, 1] += float(wt_row @ h_m)
        mhh_tr[cid, 0, 0] += float(wt_row @ (h_p * h_p)); mhh_tr[cid, 0, 1] += float(wt_row @ (h_p * h_m))
        mhh_tr[cid, 1, 0] = mhh_tr[cid, 0, 1]; mhh_tr[cid, 1, 1] += float(wt_row @ (h_m * h_m))
        ml_tr[cid] += float(wt_row @ l_r); mll_tr[cid] += float(wt_row @ (l_r * l_r))
        mhl_tr[cid, 0] += float(wt_row @ (l_r * h_p)); mhl_tr[cid, 1] += float(wt_row @ (l_r * h_m))
        hc_p, hc_m = hpc[i], hmc[i]
        mh_cv[cid, 0] += float(wt_row @ hc_p); mh_cv[cid, 1] += float(wt_row @ hc_m)
        mhh_cv[cid, 0, 0] += float(wt_row @ (hc_p * hc_p)); mhh_cv[cid, 0, 1] += float(wt_row @ (hc_p * hc_m))
        mhh_cv[cid, 1, 0] = mhh_cv[cid, 0, 1]; mhh_cv[cid, 1, 1] += float(wt_row @ (hc_m * hc_m))

    for cid in range(4):
        mh_tr[cid] /= cell_pr[cid]; mhh_tr[cid] /= cell_pr[cid]
        mh_cv[cid] /= cell_pr[cid]; mhh_cv[cid] /= cell_pr[cid]
        ml_tr[cid] /= cell_pr[cid]; mll_tr[cid] /= cell_pr[cid]; mhl_tr[cid] /= cell_pr[cid]

    C_tr = [mhh_tr[c] - np.outer(mh_tr[c], mh_tr[c]) for c in range(4)]
    C_cv = [mhh_cv[c] - np.outer(mh_cv[c], mh_cv[c]) for c in range(4)]
    g_hl = [mhl_tr[c] - mh_tr[c] * ml_tr[c] for c in range(4)]
    r_env = [0.5 * (ml_tr[e] + ml_tr[2 + e]) for e in (0, 1)]
    v_env = [max(1e-12, 0.5 * (mll_tr[e] + mll_tr[2 + e]) - r_env[e] ** 2) for e in (0, 1)]
    sig_dR2 = (2.0 / n_s) * (v_env[0] + v_env[1])

    u_pop_tr = np.concatenate([mh_tr[0] - mh_tr[1], mh_tr[2] - mh_tr[3]])
    u_pop_cv = np.concatenate([mh_cv[0] - mh_cv[1], mh_cv[2] - mh_cv[3]])
    Sig_U0 = np.zeros((4, 4))
    Sig_U0[:2, :2] = (4.0 / n_s) * (C_tr[0] + C_tr[1])
    Sig_U0[2:, 2:] = (4.0 / n_s) * (C_tr[2] + C_tr[3])
    c_UdR = (2.0 / n_s) * np.concatenate([g_hl[0] + g_hl[1], g_hl[2] + g_hl[3]])

    # Exact Moreau Hessian H_M = sum_i wt_i A_i^T V^{-1}(I - J_i) A_i + 2*mu_l2*I and risk-gap gradient g_dR
    f_pop = np.maximum(gc * _YC8 * w0[0] + gs * _S8 * w0[1], 0.0) - np.maximum(gc * _YC8 * w0[2] + gs * _S8 * w0[3], 0.0)
    s_pop = _sig_neg_np(_Y8 * f_pop)
    J_pop = np.column_stack([
        gc * _YC8 * (gc * _YC8 * w0[0] + gs * _S8 * w0[1] > 0.0),
        gs * _S8 * (gc * _YC8 * w0[0] + gs * _S8 * w0[1] > 0.0),
        -gc * _YC8 * (gc * _YC8 * w0[2] + gs * _S8 * w0[3] > 0.0),
        -gs * _S8 * (gc * _YC8 * w0[2] + gs * _S8 * w0[3] > 0.0),
    ])
    if kappa < 1e-10:
        g_dR = J_pop.T @ ((p0_v - p1_v) * (-_Y8 * s_pop))
        H_bar = (J_pop.T * (0.5 * (p0_v + p1_v) * s_pop * (1.0 - s_pop))) @ J_pop + 2.0 * mu_l2 * np.eye(4)
    else:
        Vinv_f = base_obs["Vinv"]
        j00v, j01v, j10v, j11v = base_obs["jm"]
        sig_tr = _sig_neg_np(ys[:, None] * (hp - hm))
        gp_tr, gm_tr = (hp > 0.0).astype(np.float64), (hm > 0.0).astype(np.float64)
        dl_p = ((-ys[:, None] * sig_tr * gp_tr) @ w_fin)
        dl_m = ((ys[:, None] * sig_tr * gm_tr) @ w_fin)
        sgn_env = np.where(es == 0, 1.0, -1.0)
        g_dR = np.array([
            np.sum(sgn_env * probs_e * gc * ycs * dl_p), np.sum(sgn_env * probs_e * gs * ss * dl_p),
            np.sum(sgn_env * probs_e * gc * ycs * dl_m), np.sum(sgn_env * probs_e * gs * ss * dl_m),
        ])
        H_bar = 2.0 * mu_l2 * np.eye(4)
        for i in range(16):
            qa_i = max(abs(q0 if es[i] == 0 else (2.0 - q0)), 1e-4)
            K_i = (Vinv_f @ np.array([[1.0 - j00v[i], -j01v[i]], [-j10v[i], 1.0 - j11v[i]]])) / qa_i
            K_i = 0.5 * (K_i + K_i.T)
            xp_i = np.array([gc * ycs[i], gs * ss[i]])
            H_bar[:2, :2] += wt_tot[i] * K_i[0, 0] * np.outer(xp_i, xp_i)
            H_bar[:2, 2:] += wt_tot[i] * K_i[0, 1] * np.outer(xp_i, xp_i)
            H_bar[2:, :2] += wt_tot[i] * K_i[1, 0] * np.outer(xp_i, xp_i)
            H_bar[2:, 2:] += wt_tot[i] * K_i[1, 1] * np.outer(xp_i, xp_i)
        ev_h, ec_h = np.linalg.eigh(H_bar)
        H_bar = (ec_h * np.maximum(ev_h, 2.0 * mu_l2)) @ ec_h.T

    s_stiff = float(g_dR @ np.linalg.solve(H_bar, g_dR))
    theta_lam = 1.0 / (1.0 + 2.0 * lam * s_stiff)
    Sig_U_scr = Sig_U0 - (1.0 - theta_lam * theta_lam) * np.outer(c_UdR, c_UdR) / max(sig_dR2, 1e-14)
    ev_u, ec_u = np.linalg.eigh(Sig_U_scr)
    Sig_U_scr = (ec_u * np.maximum(ev_u, 0.0)) @ ec_u.T

    Sig_U_cv = np.zeros((4, 4))
    Sig_U_cv[:2, :2] = (4.0 / n_cav) * (C_cv[0] + C_cv[1])
    Sig_U_cv[2:, 2:] = (4.0 / n_cav) * (C_cv[2] + C_cv[3])
    leace_u_ratio = _expected_l2_gaussian(u_pop_tr, Sig_U_scr) / (_expected_l2_gaussian(u_pop_cv, Sig_U_cv) + 1e-12)

    # Hypothesis A finite-n risk-gap dual variance integration (exact Newton at k=0; exact Moreau IFT for k>0)
    ood_acc, ratio_us_uc = base_obs["ood_acc"], base_obs["ratio_us_uc"]
    du_tr, ds_tr = base_obs["du_tr"], base_obs["ds_tr"]
    src_conf_acc, nu_conf = base_obs["src_conf_acc"], base_obs["nu_conf"]
    sig_dR = math.sqrt(sig_dR2)

    if lam > 0.0 and n_s > 0.0 and sig_dR > 1e-8:
        if kappa < 1e-10:
            acc_o = acc_r = acc_du = acc_ds = acc_sc = 0.0
            for xr, wr in zip(_G7_X, _G7_W):
                wr_f = float(wr)
                wn = _solve_zero_kappa_node(gc, gs, p0_v, p1_v, mu_l2, lam, n_s, float(xr), w0)
                ob = _readout_observables(wn, Q, V, q0, kappa, gc, gs, eta_c, p_ood, ys, ycs, ss, es, probs_e, wt_tot)
                acc_o += wr_f * ob["ood_acc"]; acc_r += wr_f * ob["ratio_us_uc"]
                acc_du += wr_f * ob["du_tr"]; acc_ds += wr_f * ob["ds_tr"]
                acc_sc += wr_f * ob["src_conf_acc"]
            ood_acc, ratio_us_uc, du_tr, ds_tr, src_conf_acc = acc_o, acc_r, acc_du, acc_ds, acc_sc
        else:
            # Exact Implicit Function Theorem step dw(x_r) = -(H_bar + 2*lam*g_dR g_dR^T)^{-1}(2*lam*sig_dR*x_r*g_dR)
            H_tot = H_bar + 2.0 * lam * np.outer(g_dR, g_dR)
            dw_unit = -np.linalg.solve(H_tot, 2.0 * lam * sig_dR * g_dR)
            z_cav_f = base_obs["z_cav"]
            acc_o = acc_r = 0.0
            for xr, wr in zip(_G7_X, _G7_W):
                oo, rr = _eval_ood_and_ratio(w0 + float(xr) * dw_unit, Q, z_cav_f, w_fin, kappa, gc, gs, eta_c, p_ood)
                acc_o += float(wr) * oo
                acc_r += float(wr) * rr
            ood_acc, ratio_us_uc = acc_o, acc_r

    out = {
        "ood_acc": float(ood_acc),
        "ratio_us_uc": float(ratio_us_uc),
        "nu_conf": float(nu_conf),
        "du_tr": float(du_tr),
        "ds_tr": float(ds_tr),
        "src_conf_acc": float(src_conf_acc),
        "leace_u_ratio": float(leace_u_ratio),
        "tr_q": float(Q[0, 0] + Q[1, 1]),
        "w": w0.tolist(),
        "Q": Q.tolist(),
    }
    _CACHE[ckey] = out
    return out


def _relu_gauss(mu: float, sigma: float) -> float:
    if sigma < 1e-12:
        return mu if mu > 0.0 else 0.0
    u = mu / sigma
    return mu * _ndtr_scalar(u) + sigma * (math.exp(-0.5 * u * u) / _SQRT2PI)


def _solve_disjoint_gain(case: dict) -> float:
    gc, gs = float(case.get("gamma_c", 1.2)), float(case.get("gamma_s", 1.5))
    eta_c, p_al = float(case.get("eta_c", 0.15)), float(case.get("p_align", 0.85))
    mu_l2 = float(case.get("mu_l2", 0.02))
    sig_xi, d_p = float(case.get("sigma_xi", 1.0)), float(case.get("d_p", 64.0))
    pr_v = 0.5 * np.where(_YC8 == _Y8, 1.0 - eta_c, eta_c) * np.where(_S8 == _Y8, p_al, 1.0 - p_al)
    wp, wm = 1.0, -1.0
    m_w, v_w = [0.0, 0.0], [0.0, 0.0]
    std_p = sig_xi / math.sqrt(max(1.0, d_p))
    for step_idx in range(1, 251):
        sig_p, sig_m = 0.5 * std_p * abs(wp), 0.5 * std_p * abs(wm)
        gp, gm = 2.0 * mu_l2 * wp, 2.0 * mu_l2 * wm
        for k in range(8):
            y, yc, s, pr = float(_Y8[k]), float(_YC8[k]), float(_S8[k]), float(pr_v[k])
            ms_p, mc_p = 0.5 * gs * s * wp, 0.5 * gc * yc * wp
            ms_m, mc_m = 0.5 * gs * s * wm, 0.5 * gc * yc * wm
            fv = _relu_gauss(ms_p, sig_p) + _relu_gauss(mc_p, sig_p) - _relu_gauss(ms_m, sig_m) - _relu_gauss(mc_m, sig_m)
            wt = pr * (-y * (1.0 / (1.0 + math.exp(min(max(y * fv, -60.0), 60.0))))) * 0.5
            gp += wt * (gs * s * _ndtr_scalar(ms_p / max(sig_p, 1e-9)) + gc * yc * _ndtr_scalar(mc_p / max(sig_p, 1e-9)))
            gm -= wt * (gs * s * _ndtr_scalar(ms_m / max(sig_m, 1e-9)) + gc * yc * _ndtr_scalar(mc_m / max(sig_m, 1e-9)))
        if math.hypot(gp, gm) < 1e-9:
            break
        lr = 0.06 if step_idx <= 120 else 0.012
        b1p, b2p = 1.0 - 0.8 ** step_idx, 1.0 - 0.95 ** step_idx
        for idx, gk in enumerate((gp, gm)):
            m_w[idx] = 0.8 * m_w[idx] + 0.2 * gk
            v_w[idx] = 0.95 * v_w[idx] + 0.05 * gk * gk
            upd = lr * (m_w[idx] / b1p) / (math.sqrt(v_w[idx] / b2p) + 1e-9)
            if idx == 0:
                wp -= upd
            else:
                wm -= upd
    return float(0.25 * gs * (wp - wm))


def _solve_gate_rf(case: dict) -> float:
    obs = case["observable"]
    if case.get("rf_type", "merged") == "disjoint":
        if obs == "yc_interaction":
            return 0.0
        if obs == "mean_gain":
            return _solve_disjoint_gain(case)
        raise ValueError(f"Unknown disjoint gate_rf observable: {obs}")
    n_tr, d_p = float(case.get("n", 2000.0)), float(case.get("d_p", 64.0))
    sig_xi, p_al = float(case.get("sigma_xi", 1.0)), float(case.get("p_align", 0.85))
    b_bias = float(case.get("b_bias", 0.0))
    gc, gs = float(case.get("gamma_c", 1.2)), float(case.get("gamma_s", 1.5))
    res = _solve_2d_moreau({
        "gamma_c": gc, "gamma_s": gs, "p0": p_al, "p1": p_al,
        "eta_c": float(case.get("eta_c", 0.15)), "p_ood": p_al,
        "n": n_tr, "d_xi": 2.0 * d_p, "kappa_xi": 2.0 * sig_xi * sig_xi / n_tr,
        "mu_l2": float(case.get("mu_l2", 0.02)), "lam": 0.0,
    })
    w, Q = res["w"], res["Q"]
    s0, s1 = math.sqrt(max(Q[0][0], 1e-14)), math.sqrt(max(Q[1][1], 1e-14))
    dp = 0.5 * ((_relu_gauss(gc * w[0] + b_bias + gs * w[1], s0) - _relu_gauss(gc * w[0] + b_bias - gs * w[1], s0))
                - (_relu_gauss(gc * w[2] + b_bias + gs * w[3], s1) - _relu_gauss(gc * w[2] + b_bias - gs * w[3], s1)))
    dn = 0.5 * ((_relu_gauss(-gc * w[0] + b_bias + gs * w[1], s0) - _relu_gauss(-gc * w[0] + b_bias - gs * w[1], s0))
                - (_relu_gauss(-gc * w[2] + b_bias + gs * w[3], s1) - _relu_gauss(-gc * w[2] + b_bias - gs * w[3], s1)))
    if obs == "mean_gain":
        return float(0.5 * (dp + dn))
    if obs == "yc_interaction":
        return float(0.5 * (dp - dn))
    raise ValueError(f"Unknown merged gate_rf observable: {obs}")


def _solve_cavity_bbp(case: dict) -> float:
    obs = case["observable"]
    norm_dpop2 = float(case["norm_dpop2"])
    tr_perp = float(case["tr_noise_perp"])
    n_val = float(case["N_val"])
    cos_pop = float(case.get("cos_pop_true", 1.0))
    sig_par2 = float(case.get("sigma_par2", 0.0))
    perp2 = (4.0 / n_val) * tr_perp
    if sig_par2 <= 1e-12:
        cos_val = cos_pop * math.sqrt(norm_dpop2 / (norm_dpop2 + perp2))
    else:
        sig_p = math.sqrt((4.0 / n_val) * sig_par2)
        par_nodes = math.sqrt(norm_dpop2) + sig_p * _G41_X
        cos_val = float(cos_pop * np.sum(_G41_W * np.abs(par_nodes) / np.sqrt(par_nodes * par_nodes + perp2)))
    if obs == "cos_dhat_dtrue":
        return float(cos_val)
    if obs == "anisotropy_amplified_error":
        lam_ratio = float(case.get("lambda_1_over_perp", 100.0))
        return float(lam_ratio * math.sqrt(max(0.0, 1.0 - cos_val * cos_val)))
    if obs == "whitened_cos":
        d_dim = float(case.get("d_feat", 512.0))
        m_perp = d_dim - 1.0
        gamma = 0.25 * math.sqrt(d_dim / n_val)
        lam1_wy = float(case.get("lam1_wy", sig_par2 + 0.25 * norm_dpop2))
        pr_perp = max(1.0, min(m_perp, float(case.get("pr_perp", m_perp))))
        t2_perp = (tr_perp * tr_perp) / pr_perp
        rad = math.sqrt(max(0.0, (m_perp * t2_perp - tr_perp * tr_perp) / max(1.0, m_perp - 1.0)))
        lam_b = max(0.0, (tr_perp - rad) / m_perp)
        lam_c = tr_perp - (m_perp - 1.0) * lam_b
        deff_p = (lam_c / (lam_c + gamma)) + (m_perp - 1.0) * (lam_b / (lam_b + gamma))
        sig_p = math.sqrt((4.0 / n_val) * sig_par2)
        par_w = (math.sqrt(norm_dpop2) + sig_p * _G41_X) / math.sqrt(lam1_wy + gamma)
        perp_w2 = (4.0 / n_val) * deff_p
        return float(np.sum(_G41_W * np.abs(par_w) / np.sqrt(par_w * par_w + perp_w2)))
    if obs == "shortcut_retention_ratio":
        wc = _solve_cavity_bbp(dict(case, observable="whitened_cos"))
        return float(1.0 - wc)
    raise ValueError(f"Unknown cavity_bbp observable: {obs}")


def predict(case: dict) -> float:
    """Pure zero-free-parameter theoretical prediction entrypoint."""
    model = case.get("model", "2d_moreau")
    if model == "gate_rf":
        return float(_solve_gate_rf(case))
    if model in ("cavity_bbp", "resnet18_cavity"):
        return float(_solve_cavity_bbp(case))
    if model != "2d_moreau":
        raise ValueError(f"Unknown model: {model}")
    obs = case.get("observable", "ood_acc")
    res = _solve_2d_moreau(case)
    if obs not in res:
        raise ValueError(f"Unknown 2d_moreau observable: {obs}")
    return float(res[obs])
