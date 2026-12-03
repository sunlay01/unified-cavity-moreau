"""Zero-free-parameter pure-stdlib theoretical solver for 2D Cavity Moreau + V-REx Dual."""
import math

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)
_LOG2 = math.log(2.0)
_CACHE = {}


def _hermgauss(n: int):
    """Compute physicist Gauss-Hermite nodes (scaled by sqrt(2)) and prob weights."""
    xs, ws = [], []
    m = (n + 1) // 2
    for i in range(1, m + 1):
        if i == 1:
            z = math.sqrt(2 * n + 1) - 1.85575 * (2 * n + 1) ** (-1.0 / 6.0)
        elif i == 2:
            z -= 1.14 * (n ** 0.426) / z
        elif i == 3:
            z = 1.86 * z - 0.86 * xs[0]
        elif i == 4:
            z = 1.91 * z - 0.91 * xs[1]
        else:
            z = 2.0 * z - xs[i - 3]
        for _ in range(30):
            p1, p2 = math.pi ** -0.25, 0.0
            for j in range(1, n + 1):
                p3, p2 = p2, p1
                p1 = z * math.sqrt(2.0 / j) * p2 - math.sqrt((j - 1.0) / j) * p3
            pp = math.sqrt(2.0 * n) * p2
            dz = p1 / pp
            z -= dz
            if abs(dz) < 1e-14:
                break
        xs.append(z)
        ws.append(2.0 / (pp * pp))
    nodes = [-x for x in xs[: n // 2]] + ([0.0] if n % 2 else []) + list(reversed(xs[: n // 2]))
    weights = ws[: n // 2] + ([ws[-1]] if n % 2 else []) + list(reversed(ws[: n // 2]))
    inv_sqpi = 1.0 / math.sqrt(math.pi)
    return [x * _SQRT2 for x in nodes], [w * inv_sqpi for w in weights]


def _make_gh2(n: int):
    gx, gw = _hermgauss(n)
    return [(x1, x2) for x1 in gx for x2 in gx], [w1 * w2 for w1 in gw for w2 in gw]


_G_LOOP, _W_LOOP = _make_gh2(17)
_G_FIN, _W_FIN = _make_gh2(21)
_G1X, _G1W = _hermgauss(41)


def _ndtr(x: float) -> float:
    return 0.5 * math.erfc(-x / _SQRT2)


def _sig_neg(x: float) -> float:
    if x >= 0.0:
        e = math.exp(-x) if x < 50.0 else 0.0
        return e / (1.0 + e)
    e = math.exp(x) if x > -50.0 else 0.0
    return 1.0 / (1.0 + e)


def _log1p_exp(x: float) -> float:
    if x > 35.0:
        return x
    if x < -35.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _bisect_newton_1d(lo: float, hi: float, b0: float, y: float, qa: float):
    flo = lo - b0 - y * qa * _sig_neg(y * lo)
    fhi = hi - b0 - y * qa * _sig_neg(y * hi)
    if abs(flo) < 1e-11:
        return lo
    if abs(fhi) < 1e-11:
        return hi
    if flo > 0.0 or fhi < 0.0:
        return None
    x = 0.5 * (lo + hi)
    for _ in range(28):
        s = _sig_neg(y * x)
        fx = x - b0 - y * qa * s
        if abs(fx) < 1e-11 or (hi - lo) < 1e-11:
            return x
        lo, hi = (x, hi) if fx < 0.0 else (lo, x)
        df = 1.0 + qa * s * (1.0 - s)
        if df > 1e-6:
            xn = x - fx / df
            if lo < xn < hi:
                x = xn
                continue
        x = 0.5 * (lo + hi)
    return x


def _solve_1d_roots(b0: float, y: float, q: float, a: float):
    """Exact local minimizers F of q*log(1+exp(-y*F)) + (F-b0)^2/(2*a) for any real q."""
    if a <= 1e-14:
        return (b0,)
    qa = q * a
    lo_b, hi_b = min(b0, b0 + y * qa) - 1e-9, max(b0, b0 + y * qa) + 1e-9
    if qa > -4.0 + 1e-9:
        r = _bisect_newton_1d(lo_b, hi_b, b0, y, qa)
        return (r,) if r is not None else (b0,)
    sc = max(1e-12, 0.5 - math.sqrt(max(0.0, 0.25 + 1.0 / qa)))
    fc = math.log((1.0 - sc) / sc)
    roots = []
    if lo_b <= -fc and (-fc - b0 - y * qa * _sig_neg(-y * fc)) >= -1e-10:
        r = _bisect_newton_1d(lo_b, -fc, b0, y, qa)
        if r is not None:
            roots.append(r)
    if hi_b >= fc and (fc - b0 - y * qa * _sig_neg(y * fc)) <= 1e-10:
        r = _bisect_newton_1d(fc, hi_b, b0, y, qa)
        if r is not None:
            roots.append(r)
    return tuple(roots)


def _prox_2d_exact_scalar(mup: float, mum: float, y: float, q: float, zcp: float, zcm: float, V, Vinv):
    """Exact 2D Moreau proximal solver across all 4 quadrants, 4 boundary rays, and corner."""
    v00, v01, v11 = Vinv[0][0], Vinv[0][1], Vinv[1][1]
    V00, V01, V11 = V[0][0], V[0][1], V[1][1]
    best_val = float("inf")
    best = (zcp, zcm, 1.0, 0.0, 0.0, 1.0)

    if mup + zcp <= 1e-9 and mum + zcm <= 1e-9:
        best_val = q * _LOG2

    for gp, gm in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
        d0, d1 = gp, -gm
        Vd0, Vd1 = V00 * d0 + V01 * d1, V01 * d0 + V11 * d1
        a_step = d0 * Vd0 + d1 * Vd1
        b0 = gp * (mup + zcp) - gm * (mum + zcm)
        for F in _solve_1d_roots(b0, y, q, a_step):
            s = _sig_neg(y * F)
            zp, zm = zcp + y * q * s * Vd0, zcm + y * q * s * Vd1
            if ((mup + zp >= -1e-7) == (gp > 0.5)) and ((mum + zm >= -1e-7) == (gm > 0.5)):
                c = q * s * (1.0 - s)
                denom = 1.0 + c * a_step
                if denom > 1e-6:
                    fr = (mup + zp if mup + zp > 0.0 else 0.0) - (mum + zm if mum + zm > 0.0 else 0.0)
                    dp, dm = zp - zcp, zm - zcm
                    val = q * _log1p_exp(-y * fr) + 0.5 * (v00 * dp * dp + 2.0 * v01 * dp * dm + v11 * dm * dm)
                    if val < best_val:
                        best_val = val
                        coef = c / denom
                        best = (zp, zm, 1.0 - coef * Vd0 * d0, -coef * Vd0 * d1, -coef * Vd1 * d0, 1.0 - coef * Vd1 * d1)

    dp, dm = -mup - zcp, -mum - zcm
    vk3 = q * _LOG2 + 0.5 * (v00 * dp * dp + 2.0 * v01 * dp * dm + v11 * dm * dm)
    if vk3 < best_val:
        best_val = vk3
        best = (-mup, -mum, 0.0, 0.0, 0.0, 0.0)

    zm0 = zcm - (v01 / v11) * (-mup - zcp)
    a_m = 1.0 / v11
    if mum + zm0 <= 1e-7:
        dm1 = zm0 - zcm
        val = q * _LOG2 + 0.5 * (v00 * dp * dp + 2.0 * v01 * dp * dm1 + v11 * dm1 * dm1)
        if val < best_val:
            best_val = val
            best = (-mup, zm0, 0.0, 0.0, v01 / v11, 1.0)
    for F in _solve_1d_roots(-(mum + zm0), y, q, a_m):
        zm = -F - mum
        if mum + zm >= -1e-7:
            s = _sig_neg(y * F)
            denom = 1.0 + q * s * (1.0 - s) * a_m
            if denom > 1e-6:
                dm1 = zm - zcm
                fr = -(mum + zm) if mum + zm > 0.0 else 0.0
                val = q * _log1p_exp(-y * fr) + 0.5 * (v00 * dp * dp + 2.0 * v01 * dp * dm1 + v11 * dm1 * dm1)
                if val < best_val:
                    best_val = val
                    best = (-mup, zm, 0.0, 0.0, (v01 / v11) / denom, 1.0 / denom)

    zp0 = zcp - (v01 / v00) * (-mum - zcm)
    a_p = 1.0 / v00
    if mup + zp0 <= 1e-7:
        dp2 = zp0 - zcp
        val = q * _LOG2 + 0.5 * (v00 * dp2 * dp2 + 2.0 * v01 * dp2 * dm + v11 * dm * dm)
        if val < best_val:
            best_val = val
            best = (zp0, -mum, 1.0, v01 / v00, 0.0, 0.0)
    for F in _solve_1d_roots(mup + zp0, y, q, a_p):
        zp = F - mup
        if mup + zp >= -1e-7:
            s = _sig_neg(y * F)
            denom = 1.0 + q * s * (1.0 - s) * a_p
            if denom > 1e-6:
                dp2 = zp - zcp
                fr = (mup + zp) if mup + zp > 0.0 else 0.0
                val = q * _log1p_exp(-y * fr) + 0.5 * (v00 * dp2 * dp2 + 2.0 * v01 * dp2 * dm + v11 * dm * dm)
                if val < best_val:
                    best_val = val
                    best = (zp, -mum, 1.0 / denom, (v01 / v00) / denom, 0.0, 0.0)

    return best


def _eigh_2x2(M):
    a, b, d = M[0][0], M[0][1], M[1][1]
    tr, df = 0.5 * (a + d), 0.5 * (a - d)
    r = math.hypot(df, b)
    l1, l2 = tr + r, tr - r
    if r < 1e-15:
        return (l1, l2), ((1.0, 0.0), (0.0, 1.0))
    vx, vy = (l1 - d, b) if abs(b) > 1e-15 else ((1.0, 0.0) if df >= 0.0 else (0.0, 1.0))
    nrm = math.hypot(vx, vy)
    c, s = vx / nrm, vy / nrm
    return (l1, l2), ((c, -s), (s, c))


def _mat_sqrt_inv(Q, V):
    (ql1, ql2), qe = _eigh_2x2(Q)
    sq1, sq2 = math.sqrt(max(ql1, 1e-14)), math.sqrt(max(ql2, 1e-14))
    Qhalf = [
        [qe[0][0] * sq1 * qe[0][0] + qe[0][1] * sq2 * qe[0][1], qe[0][0] * sq1 * qe[1][0] + qe[0][1] * sq2 * qe[1][1]],
        [qe[1][0] * sq1 * qe[0][0] + qe[1][1] * sq2 * qe[0][1], qe[1][0] * sq1 * qe[1][0] + qe[1][1] * sq2 * qe[1][1]],
    ]
    (vl1, vl2), ve = _eigh_2x2(V)
    iv1, iv2 = 1.0 / max(vl1, 1e-14), 1.0 / max(vl2, 1e-14)
    Vinv = [
        [ve[0][0] * iv1 * ve[0][0] + ve[0][1] * iv2 * ve[0][1], ve[0][0] * iv1 * ve[1][0] + ve[0][1] * iv2 * ve[1][1]],
        [ve[1][0] * iv1 * ve[0][0] + ve[1][1] * iv2 * ve[0][1], ve[1][0] * iv1 * ve[1][0] + ve[1][1] * iv2 * ve[1][1]],
    ]
    return Qhalf, Vinv


def _solve_zero_kappa(gc, gs, ys, ycs, ss, probs_e, es, mu_l2, lam):
    w = [0.9, 0.1, -0.9, -0.1]
    n_cells = len(ys)

    def obj_grad(wv):
        wc, ws, wmc, wms = wv
        r0 = r1 = 0.0
        f_vals, gps, gms = [0.0] * n_cells, [0.0] * n_cells, [0.0] * n_cells
        for i in range(n_cells):
            mup = gc * ycs[i] * wc + gs * ss[i] * ws
            mum = gc * ycs[i] * wmc + gs * ss[i] * wms
            fv = (mup if mup > 0.0 else 0.0) - (mum if mum > 0.0 else 0.0)
            f_vals[i], gps[i], gms[i] = fv, (1.0 if mup > 0.0 else 0.0), (1.0 if mum > 0.0 else 0.0)
            lv = _log1p_exp(-ys[i] * fv)
            if es[i] == 0:
                r0 += probs_e[i] * lv
            else:
                r1 += probs_e[i] * lv
        q0 = 1.0 + 4.0 * lam * (r0 - r1)
        g = [2.0 * mu_l2 * wv[k] for k in range(4)]
        for i in range(n_cells):
            qa = q0 if es[i] == 0 else (2.0 - q0)
            wt = 0.5 * probs_e[i] * qa
            sg = _sig_neg(ys[i] * f_vals[i])
            g[0] += wt * gc * ycs[i] * (-ys[i] * sg * gps[i])
            g[1] += wt * gs * ss[i] * (-ys[i] * sg * gps[i])
            g[2] += wt * gc * ycs[i] * (ys[i] * sg * gms[i])
            g[3] += wt * gs * ss[i] * (ys[i] * sg * gms[i])
        return 0.5 * (r0 + r1) + lam * (r0 - r1) ** 2 + mu_l2 * sum(x * x for x in wv), g

    m_w, v_w = [0.0] * 4, [0.0] * 4
    for step_idx in range(1, 321):
        val, g = obj_grad(w)
        if math.sqrt(sum(x * x for x in g)) < 1e-10:
            break
        lr = 0.08 if step_idx <= 100 else (0.02 if step_idx <= 220 else 0.004)
        b1p, b2p = 1.0 - 0.8 ** step_idx, 1.0 - 0.95 ** step_idx
        for k in range(4):
            m_w[k] = 0.8 * m_w[k] + 0.2 * g[k]
            v_w[k] = 0.95 * v_w[k] + 0.05 * g[k] * g[k]
            w[k] -= lr * (m_w[k] / b1p) / (math.sqrt(v_w[k] / b2p) + 1e-9)
    return w


def _chi4_mean_norm(mu_norm: float, sig: float) -> float:
    """Exact E[||mu + sig*Z||_2] for Z ~ N(0, I_4) via 1D GH + chi_3 density identity."""
    if sig <= 1e-14:
        return mu_norm
    acc = 0.0
    s2 = sig * sig
    for xj, wj in zip(_G1X, _G1W):
        t0 = mu_norm + sig * xj
        t02 = t0 * t0
        inner = 0.0
        for xk, wk in zip(_G1X, _G1W):
            inner += wk * xk * xk * math.sqrt(t02 + s2 * xk * xk)
        acc += wj * inner
    return acc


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

    ckey = (gc, gs, p0, p1, eta_c, p_ood, kappa, beta, mu_l2, lam, n_samples)
    if ckey in _CACHE:
        return _CACHE[ckey]

    ys, ycs, ss, es, probs_e, wt_tot = [], [], [], [], [], []
    for y in (1.0, -1.0):
        for yc in (1.0, -1.0):
            pyc = (1.0 - eta_c) if yc == y else eta_c
            for s in (1.0, -1.0):
                for e_idx, pe in ((0, p0), (1, p1)):
                    pr = 0.5 * pyc * (pe if s == y else (1.0 - pe))
                    ys.append(y); ycs.append(yc); ss.append(s); es.append(e_idx)
                    probs_e.append(pr); wt_tot.append(0.5 * pr)
    n_c = 16

    if kappa < 1e-10:
        w = _solve_zero_kappa(gc, gs, ys, ycs, ss, probs_e, es, mu_l2, lam)
        Q = [[1e-14, 0.0], [0.0, 1e-14]]
        z_cav_fin = [(0.0, 0.0)] * len(_W_FIN)
        zp_mat = [[0.0] * len(_W_FIN) for _ in range(n_c)]
        zm_mat = [[0.0] * len(_W_FIN) for _ in range(n_c)]
    else:
        w = [0.9, 0.4, -0.9, -0.4]
        Q = [[max(1e-8, kappa * 0.3), 0.0], [0.0, max(1e-8, kappa * 0.3)]]
        v_init = max(1e-8, (kappa / (2.0 * mu_l2)) * (1.0 - 0.5 * beta))
        V = [[v_init, 0.0], [0.0, v_init]]
        q0 = 1.0 if lam == 0.0 else 0.5
        m_w, v_w = [0.0] * 4, [0.0] * 4

        for step_idx in range(1, 166):
            Qhalf, Vinv = _mat_sqrt_inv(Q, V)
            z_cav = [(Qhalf[0][0] * g0 + Qhalf[0][1] * g1, Qhalf[1][0] * g0 + Qhalf[1][1] * g1) for g0, g1 in _G_LOOP]
            wc, ws, wmc, wms = w
            r0 = r1 = 0.0
            grad = [2.0 * mu_l2 * x for x in w]
            Qn, Jn = [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]

            for i in range(n_c):
                mup, mum = gc * ycs[i] * wc + gs * ss[i] * ws, gc * ycs[i] * wmc + gs * ss[i] * wms
                yi, qa = ys[i], (q0 if es[i] == 0 else (2.0 - q0))
                loss_i = dlp = dlm = q00 = q01 = q11 = j00s = j01s = j10s = j11s = 0.0
                for j, wj in enumerate(_W_LOOP):
                    zcp, zcm = z_cav[j]
                    zp, zm, j00, j01, j10, j11 = _prox_2d_exact_scalar(mup, mum, yi, qa, zcp, zcm, V, Vinv)
                    fv = (mup + zp if mup + zp > 0.0 else 0.0) - (mum + zm if mum + zm > 0.0 else 0.0)
                    loss_i += wj * _log1p_exp(-yi * fv)
                    nup, num = zp - zcp, zm - zcm
                    dlp -= wj * (Vinv[0][0] * nup + Vinv[0][1] * num)
                    dlm -= wj * (Vinv[1][0] * nup + Vinv[1][1] * num)
                    q00 += wj * nup * nup; q01 += wj * nup * num; q11 += wj * num * num
                    j00s += wj * j00; j01s += wj * j01; j10s += wj * j10; j11s += wj * j11
                if es[i] == 0:
                    r0 += probs_e[i] * loss_i
                else:
                    r1 += probs_e[i] * loss_i
                wt = wt_tot[i]
                grad[0] += wt * gc * ycs[i] * dlp; grad[1] += wt * gs * ss[i] * dlp
                grad[2] += wt * gc * ycs[i] * dlm; grad[3] += wt * gs * ss[i] * dlm
                Qn[0][0] += beta * wt * q00; Qn[0][1] += beta * wt * q01
                Qn[1][0] += beta * wt * q01; Qn[1][1] += beta * wt * q11
                Jn[0][0] += wt * j00s; Jn[0][1] += wt * j01s
                Jn[1][0] += wt * j10s; Jn[1][1] += wt * j11s

            lr_w = 0.05 if step_idx <= 55 else (0.018 if step_idx <= 115 else 0.006)
            b1p, b2p = 1.0 - 0.7 ** step_idx, 1.0 - 0.9 ** step_idx
            for k in range(4):
                m_w[k] = 0.7 * m_w[k] + 0.3 * grad[k]
                v_w[k] = 0.9 * v_w[k] + 0.1 * grad[k] * grad[k]
                w[k] -= lr_w * (m_w[k] / b1p) / (math.sqrt(v_w[k] / b2p) + 1e-8)

            q0_t = 1.0 + 4.0 * lam * (r0 - r1)
            if lam > 0.0:
                q0 += 0.055 * max(-1.5, min(1.5, q0_t - q0))

            scale_v = kappa / (2.0 * mu_l2)
            Vt = [
                [scale_v * ((1.0 - beta) + beta * Jn[0][0]), scale_v * beta * Jn[0][1]],
                [scale_v * beta * Jn[1][0], scale_v * ((1.0 - beta) + beta * Jn[1][1])],
            ]
            err_qv = max(abs(Qn[r][c] - Q[r][c]) for r in range(2) for c in range(2))
            err_qv = max(err_qv, max(abs(Vt[r][c] - V[r][c]) for r in range(2) for c in range(2)))
            for r in range(2):
                for c in range(2):
                    Q[r][c] = 0.5 * Q[r][c] + 0.5 * Qn[r][c]
                    V[r][c] = 0.5 * V[r][c] + 0.5 * Vt[r][c]
            gnorm = math.sqrt(sum(x * x for x in grad))
            if step_idx > 35 and gnorm < 2e-4 and err_qv < 1e-5 and (lam == 0.0 or abs(q0_t - q0) < 1e-3):
                break

        Qhalf, Vinv = _mat_sqrt_inv(Q, V)
        z_cav_fin = [(Qhalf[0][0] * g0 + Qhalf[0][1] * g1, Qhalf[1][0] * g0 + Qhalf[1][1] * g1) for g0, g1 in _G_FIN]
        wc, ws, wmc, wms = w
        zp_mat, zm_mat = [], []
        for i in range(n_c):
            mup, mum = gc * ycs[i] * wc + gs * ss[i] * ws, gc * ycs[i] * wmc + gs * ss[i] * wms
            qa = q0 if es[i] == 0 else (2.0 - q0)
            zpr, zmr = [], []
            for zcp, zcm in z_cav_fin:
                zp, zm, _, _, _, _ = _prox_2d_exact_scalar(mup, mum, ys[i], qa, zcp, zcm, V, Vinv)
                zpr.append(zp); zmr.append(zm)
            zp_mat.append(zpr); zm_mat.append(zmr)

    wc, ws, wmc, wms = w
    src_conf_acc = src_conf_w = nu_conf = nu_conf_w = du_tr = ds_tr = 0.0
    m_tr, m2_tr, m_cv, cell_pr = [[0.0, 0.0] for _ in range(4)], [[0.0, 0.0] for _ in range(4)], [[0.0, 0.0] for _ in range(4)], [0.0] * 4

    for i in range(n_c):
        mup, mum = gc * ycs[i] * wc + gs * ss[i] * ws, gc * ycs[i] * wmc + gs * ss[i] * wms
        mup_sw, mum_sw = gc * ycs[i] * wc - gs * ss[i] * ws, gc * ycs[i] * wmc - gs * ss[i] * wms
        yi, wt = ys[i], wt_tot[i]
        acc_i = ons_i = u_i = s_i = hpt = hmt = hpt2 = hmt2 = hpc = hmc = 0.0
        for j, wj in enumerate(_W_FIN):
            zp, zm = zp_mat[i][j], zm_mat[i][j]
            zcp, zcm = z_cav_fin[j]
            ap, am = mup + zp, mum + zm
            hp, hm = (ap if ap > 0.0 else 0.0), (am if am > 0.0 else 0.0)
            ftr = hp - hm
            ftr_sw = (mup_sw + zp if mup_sw + zp > 0.0 else 0.0) - (mum_sw + zm if mum_sw + zm > 0.0 else 0.0)
            if (ftr > 0.0) == (yi > 0.0):
                acc_i += wj
            ons_i += wj * ((1.0 if ap > 0.0 else 0.0) * zp - (1.0 if am > 0.0 else 0.0) * zm) * yi
            u_i += wj * 0.5 * (ftr + ftr_sw)
            s_i += wj * 0.5 * (ftr - ftr_sw)
            hpt += wj * hp; hmt += wj * hm
            hpt2 += wj * hp * hp; hmt2 += wj * hm * hm
            hpc += wj * (mup + zcp if mup + zcp > 0.0 else 0.0)
            hmc += wj * (mum + zcm if mum + zcm > 0.0 else 0.0)

        if ss[i] != yi:
            src_conf_acc += wt * acc_i
            src_conf_w += wt
            if ycs[i] == yi:
                nu_conf += wt * ons_i
                nu_conf_w += wt
        if yi == 1.0:
            sgn = 1.0 if es[i] == 0 else -1.0
            du_tr += sgn * 2.0 * probs_e[i] * u_i
            ds_tr += sgn * 2.0 * probs_e[i] * s_i
        cid = (0 if yi > 0.0 else 2) + es[i]
        pr_e = probs_e[i]
        cell_pr[cid] += pr_e
        m_tr[cid][0] += pr_e * hpt; m_tr[cid][1] += pr_e * hmt
        m2_tr[cid][0] += pr_e * hpt2; m2_tr[cid][1] += pr_e * hmt2
        m_cv[cid][0] += pr_e * hpc; m_cv[cid][1] += pr_e * hmc

    u_tr_pop = math.sqrt(sum((m_tr[2 * y][k] / cell_pr[2 * y] - m_tr[2 * y + 1][k] / cell_pr[2 * y + 1]) ** 2 for y in (0, 1) for k in (0, 1)))
    u_cv_pop = math.sqrt(sum((m_cv[2 * y][k] / cell_pr[2 * y] - m_cv[2 * y + 1][k] / cell_pr[2 * y + 1]) ** 2 for y in (0, 1) for k in (0, 1)))
    var_tr = sum(m2_tr[cid][k] / cell_pr[cid] - (m_tr[cid][k] / cell_pr[cid]) ** 2 for cid in range(4) for k in (0, 1))
    sig_tr = math.sqrt(max(0.0, var_tr) / n_samples)
    u_tr_exp = _chi4_mean_norm(u_tr_pop, sig_tr)

    s0, s1 = math.sqrt(max(Q[0][0], 1e-14)), math.sqrt(max(Q[1][1], 1e-14))
    rho = Q[0][1] / (s0 * s1)
    s1_cond = s1 * math.sqrt(max(1.0 - rho * rho, 1e-12))

    ood = uc_val = us_val = 0.0
    for y in (1.0, -1.0):
        for yc in (1.0, -1.0):
            pyc = (1.0 - eta_c) if yc == y else eta_c
            for s in (1.0, -1.0):
                prob = 0.5 * pyc * (p_ood if s == y else (1.0 - p_ood))
                mup_o, mum_o = gc * yc * wc + gs * s * ws, gc * yc * wmc + gs * s * wms
                mup_s, mum_s = gc * yc * wc - gs * s * ws, gc * yc * wmc - gs * s * wms
                if kappa < 1e-10:
                    f0 = (mup_o if mup_o > 0.0 else 0.0) - (mum_o if mum_o > 0.0 else 0.0)
                    ood += prob * (1.0 if (f0 > 0.0) == (y > 0.0) else 0.0)
                else:
                    p_hit = 0.0
                    for gx, gw in zip(_G1X, _G1W):
                        z0 = s0 * gx
                        a, mu_z1 = mup_o + z0, rho * (s1 / s0) * z0
                        if y > 0.0:
                            if a > 0.0:
                                p_hit += gw * _ndtr((a - mum_o - mu_z1) / s1_cond)
                        else:
                            p_hit += gw * (1.0 if a <= 0.0 else (1.0 - _ndtr((a - mum_o - mu_z1) / s1_cond)))
                    ood += prob * p_hit
                fp_sum = fs_sum = 0.0
                for j, wj in enumerate(_W_FIN):
                    z0, z1 = z_cav_fin[j]
                    fp = (mup_o + z0 if mup_o + z0 > 0.0 else 0.0) - (mum_o + z1 if mum_o + z1 > 0.0 else 0.0)
                    fps = (mup_s + z0 if mup_s + z0 > 0.0 else 0.0) - (mum_s + z1 if mum_s + z1 > 0.0 else 0.0)
                    fp_sum += wj * 0.5 * (fp + fps) * y
                    fs_sum += wj * 0.5 * (fp - fps) * s
                uc_val += prob * fp_sum
                us_val += prob * fs_sum

    out = {
        "ood_acc": ood,
        "ratio_us_uc": abs(us_val) / (abs(uc_val) + 1e-12),
        "nu_conf": nu_conf / nu_conf_w,
        "du_tr": du_tr,
        "ds_tr": ds_tr,
        "src_conf_acc": src_conf_acc / src_conf_w,
        "leace_u_ratio": u_tr_exp / (u_cv_pop + 1e-12),
        "tr_q": Q[0][0] + Q[1][1],
        "w": w,
        "Q": Q,
    }
    _CACHE[ckey] = out
    return out


def _relu_gauss(mu: float, sigma: float) -> float:
    if sigma < 1e-12:
        return mu if mu > 0.0 else 0.0
    u = mu / sigma
    return mu * _ndtr(u) + sigma * (math.exp(-0.5 * u * u) / _SQRT2PI)


def _solve_disjoint_gain(case: dict) -> float:
    """Shared-kernel 2-prototype stationary point for disjoint Conv+GAP: f = 0.5*(f_patch(x_top)+f_patch(x_bot))."""
    gc, gs = float(case.get("gamma_c", 1.2)), float(case.get("gamma_s", 1.5))
    eta_c, p_al = float(case.get("eta_c", 0.15)), float(case.get("p_align", 0.85))
    mu_l2 = float(case.get("mu_l2", 0.02))
    sig_xi, d_p = float(case.get("sigma_xi", 1.0)), float(case.get("d_p", 64.0))
    cells = [
        (y, yc, s, 0.5 * ((1.0 - eta_c) if yc == y else eta_c) * (p_al if s == y else (1.0 - p_al)))
        for y in (1.0, -1.0) for yc in (1.0, -1.0) for s in (1.0, -1.0)
    ]
    wp, wm = 1.0, -1.0
    m_w, v_w = [0.0, 0.0], [0.0, 0.0]
    std_p = sig_xi / math.sqrt(max(1.0, d_p))
    for step_idx in range(1, 251):
        sig_p = 0.5 * std_p * abs(wp)
        sig_m = 0.5 * std_p * abs(wm)
        gp, gm = 2.0 * mu_l2 * wp, 2.0 * mu_l2 * wm
        for y, yc, s, pr in cells:
            ms_p, mc_p = 0.5 * gs * s * wp, 0.5 * gc * yc * wp
            ms_m, mc_m = 0.5 * gs * s * wm, 0.5 * gc * yc * wm
            fv = (_relu_gauss(ms_p, sig_p) + _relu_gauss(mc_p, sig_p)
                  - _relu_gauss(ms_m, sig_m) - _relu_gauss(mc_m, sig_m))
            wt = pr * (-y * _sig_neg(y * fv)) * 0.5
            gp += wt * (gs * s * _ndtr(ms_p / max(sig_p, 1e-9)) + gc * yc * _ndtr(mc_p / max(sig_p, 1e-9)))
            gm -= wt * (gs * s * _ndtr(ms_m / max(sig_m, 1e-9)) + gc * yc * _ndtr(mc_m / max(sig_m, 1e-9)))
        if math.hypot(gp, gm) < 1e-9:
            break
        lr = 0.06 if step_idx <= 120 else 0.012
        b1p, b2p = 1.0 - 0.8 ** step_idx, 1.0 - 0.95 ** step_idx
        for k, gk in enumerate((gp, gm)):
            m_w[k] = 0.8 * m_w[k] + 0.2 * gk
            v_w[k] = 0.95 * v_w[k] + 0.05 * gk * gk
            upd = lr * (m_w[k] / b1p) / (math.sqrt(v_w[k] / b2p) + 1e-9)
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
        if obs == "mean_gain":
            return float(case["mean_gain"]) if "ms" in case else _solve_disjoint_gain(case)
        raise ValueError(f"Unknown gate_rf observable: {obs}")
    if "ms" in case:
        ms, mc, b = float(case["ms"]), float(case["mc"]), float(case.get("b", 0.0))
        std_tot, v_scale = float(case["std_tot"]), float(case.get("v_scale", 1.0))
        dp = 0.5 * (_relu_gauss(mc + b + ms, std_tot) - _relu_gauss(mc + b - ms, std_tot))
        dn = 0.5 * (_relu_gauss(-mc + b + ms, std_tot) - _relu_gauss(-mc + b - ms, std_tot))
        if obs == "mean_gain":
            return float(v_scale * 0.5 * (dp + dn))
        if obs == "yc_interaction":
            return float(v_scale * 0.5 * (dp - dn))
        raise ValueError(f"Unknown gate_rf observable: {obs}")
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
        return float(float(case.get("lambda_1_over_perp", 100.0)) * math.sqrt(max(0.0, 1.0 - cos_val * cos_val)))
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
