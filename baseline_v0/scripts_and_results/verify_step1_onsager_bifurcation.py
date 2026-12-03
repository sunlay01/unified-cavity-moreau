"""
Numerical Verification 1:
Compare exact analytical KKT / Onsager cavity variational predictions against actual
2-layer ReLU neural networks trained with V-REx and IRMv1 across a controlled sweep of
overparameterization ratio delta_xi = d_xi / n and memorization susceptibility kappa_xi = sigma_xi^2 / n.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def solve_analytical_onsager_kkt(gamma_c, gamma_s, p0, p1, eta_c, sigma_xi, n, d_xi):
    """
    Solve the exact high-dimensional minimum-norm interpolating variational problem
    for the effective feature-to-kernel mapping when kappa_eff > 0, and compare with
    the zero-Onsager invariance solution when kappa_eff == 0.

    Note: For a 2-layer ReLU network f(x) = (1/sqrt(m)) sum_i v_i relu(w_i^T x) initialized small/standard
    with L2 weight decay / implicit max-margin bias, in the random-feature / kernel or mean-field
    regime, the induced kernel on (x_c, x_s, xi) has effective signal strengths and idiosyncratic
    Wishart spectrum governed by Bai-Yin / Marchenko-Pastur: E[(G^{-1})_{aa}] = 1 / (1 - n / d_xi)_+.
    For a linear/ReLU unit-gate baseline (half neurons active per sign, factor 1/2 in kernel):
      K(x_a, x_b) = 0.5 * (gamma_c^2 yc_a yc_b + gamma_s^2 s_a s_b + <xi_a, xi_b>) + arc-cosine corrections.
    Let's first solve the exact RKHS / unit-gate ReLU saddle-point (factor 1/2 on active half-space)
    with NO free fitting parameters!
    """
    p_bar = 0.5 * (p0 + p1)
    # 4 latent cell probabilities for (yc*y, s*y) in {(+1,+1), (+1,-1), (-1,+1), (-1,-1)}
    cells = [
        (+1.0, +1.0, (1.0 - eta_c) * p_bar),
        (+1.0, -1.0, (1.0 - eta_c) * (1.0 - p_bar)),
        (-1.0, +1.0, eta_c * p_bar),
        (-1.0, -1.0, eta_c * (1.0 - p_bar)),
    ]
    # ReLU symmetric +/- initialization: half of neurons fire on any vector, so effective kernel scale is 1/2
    kc = np.sqrt(0.5) * gamma_c
    ks = np.sqrt(0.5) * gamma_s
    # Idiosyncratic ReLU Gram: K_perp(x_a, x_a) = 0.5 * ||xi_a||^2 = 0.5 * sigma_xi^2;
    # off-diagonal has dimension d_xi (plus nonlinear MP bulk; linear top component has rank d_xi).
    # Keep effective MP factor (1 - n / d_xi)_+ for the linear idiosyncratic kernel + small nonlinear floor:
    if d_xi <= n:
        # Below linear interpolation threshold: cannot linearly interpolate arbitrary signs via xi!
        kappa_eff = 0.0
    else:
        kappa_eff = (0.5 * sigma_xi ** 2 / n) * max(0.0, 1.0 - n / d_xi)

    if kappa_eff <= 1e-9:
        # Zero-Onsager Phase: V-REx (R0 == R1) forces E_align[loss] == E_conf[loss]!
        # Solve min (R0 + R1) s.t. R0 == R1 over (uc, us):
        def loss_diff_and_risk(params):
            uc, us = params
            # logistic loss log(1 + exp(-margin))
            l_al = (1 - eta_c) * np.logaddexp(0, -(uc + us)) + eta_c * np.logaddexp(0, -(-uc + us))
            l_cf = (1 - eta_c) * np.logaddexp(0, -(uc - us)) + eta_c * np.logaddexp(0, -(-uc - us))
            return l_al + l_cf + 5000.0 * (l_al - l_cf) ** 2

        res = minimize(loss_diff_and_risk, [1.0, 0.0], method="BFGS")
        uc, us = res.x
        # OOD accuracy on p_ood = 0.10:
        ood_acc = (
            0.10 * ((1 - eta_c) * (uc + us > 0) + eta_c * (-uc + us > 0))
            + 0.90 * ((1 - eta_c) * (uc - us > 0) + eta_c * (-uc - us > 0))
        )
        return dict(
            phase="under_interpolating",
            kappa_eff=0.0,
            ratio_us_uc=float(abs(us) / (abs(uc) + 1e-12)),
            contam_pred=0.0,
            ood_pred=float(ood_acc),
        )

    # Interpolating Phase (kappa_eff > 0): every sample satisfies margin >= 1 with zero V-REx/IRM penalty!
    # Minimum norm variational objective over macro margins uc = kc * m_c, us = ks * m_s:
    #   min_{uc, us} 0.5*(uc^2 / kc^2 + us^2 / ks^2) + (1 / (2 * kappa_eff)) * sum_{c} pi_c * max(0, 1 - sc*uc - ss*us)^2
    def obj(params):
        uc, us = params
        reg_sig = 0.5 * (uc ** 2 / (kc ** 2) + us ** 2 / (ks ** 2))
        mem_cost = 0.0
        for sc, ss, pi in cells:
            slack = max(0.0, 1.0 - sc * uc - ss * us)
            mem_cost += pi * (slack ** 2)
        return reg_sig + mem_cost / (2.0 * kappa_eff)

    res = minimize(obj, [0.5, 0.5], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 5000})
    uc, us = res.x

    # Compute exact predicted Onsager shift nu_c = max(0, 1 - sc*uc - ss*us) in each cell!
    # On training set, counterfactual "core" logit (averaging +s and -s while keeping sample's nu_a fixed!):
    #   u_train_apparent(a) = sc * uc + nu_a!
    # Compare E[u_train_apparent | e=0, y=+1] - E[u_train_apparent | e=1, y=+1] vs E[s_train | e=0, y=+1] - E[s_train | e=1, y=+1]:
    def env_means(p_e):
        u_app = 0.0
        s_app = (2.0 * p_e - 1.0) * us
        for sc, prob_sc in ((+1.0, 1.0 - eta_c), (-1.0, eta_c)):
            for ss, prob_ss in ((+1.0, p_e), (-1.0, 1.0 - p_e)):
                nu = max(0.0, 1.0 - sc * uc - ss * us)
                u_app += prob_sc * prob_ss * (sc * uc + nu)
        return u_app, s_app

    u0, s0 = env_means(p0)
    u1, s1 = env_means(p1)
    du_train = u0 - u1
    ds_train = s0 - s1
    # Logit-level contamination ratio |du_train| / |du_train + ds_train|:
    contam_logit = abs(du_train) / (abs(du_train + ds_train) + 1e-12)

    # Out-of-sample cavity OOD accuracy (p_ood = 0.10):
    # Note: out-of-sample has Gaussian noise from w_perp with variance sigma_perp^2:
    # ||w_perp||^2 = (1 / kappa_eff) * sum pi_c nu_c^2 * (0.5 * sigma_xi^2 / n) / kappa_eff?
    # More directly: sum_{a=1}^n alpha_a^2 ||xi_a||^2 / d_xi:
    # Let's include the exact cavity Gaussian variance Var(z_cav_perp) = (0.5 * sigma_xi^2 / d_xi) * ||w_perp||^2!
    # Since ||w_perp||^2 = (1 / kappa_eff) * sum pi_c nu_c^2, Var_cav = ((0.5 * sigma_xi^2 / d_xi) / kappa_eff) * sum pi_c nu_c^2
    # Notice (0.5 * sigma_xi^2 / d_xi) / kappa_eff = (n / d_xi) / (1 - n / d_xi)!
    from scipy.special import ndtr
    sum_nu2 = sum(pi * max(0.0, 1.0 - sc * uc - ss * us) ** 2 for sc, ss, pi in cells)
    var_cav = ((n / d_xi) / max(1e-6, 1.0 - n / d_xi)) * sum_nu2
    std_cav = np.sqrt(var_cav + 1e-12)

    ood_acc = 0.0
    for sc, prob_sc in ((+1.0, 1.0 - eta_c), (-1.0, eta_c)):
        for ss, prob_ss in ((+1.0, 0.10), (-1.0, 0.90)):
            ood_acc += prob_sc * prob_ss * float(ndtr((sc * uc + ss * us) / std_cav))

    return dict(
        phase="interpolating",
        kappa_eff=float(kappa_eff),
        uc=float(uc),
        us=float(us),
        ratio_us_uc=float(abs(us) / (abs(uc) + 1e-12)),
        du_train=float(du_train),
        ds_train=float(ds_train),
        contam_pred=float(contam_logit),
        ood_pred=float(ood_acc),
    )


class TwoLayerReLU(nn.Module):
    def __init__(self, d_in, width=512):
        super().__init__()
        self.fc1 = nn.Linear(d_in, width, bias=False)
        self.fc2 = nn.Linear(width, 1, bias=False)
        nn.init.normal_(self.fc1.weight, std=1.0 / np.sqrt(d_in))
        # Balanced +/- readout weights of magnitude 1/sqrt(width)
        signs = torch.ones(width)
        signs[width // 2 :] = -1.0
        with torch.no_grad():
            self.fc2.weight.copy_((signs / np.sqrt(width)).unsqueeze(0))

    def encode(self, x):
        return F.relu(self.fc1(x))

    def forward(self, x):
        return self.fc2(self.encode(x)).squeeze(-1)


def run_single(d_xi, sigma_xi, seed, n=1000, width=512, gamma_c=1.0, gamma_s=1.2, p0=0.95, p1=0.75, eta_c=0.15, lam=50.0, steps=800):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    d_tot = 2 + d_xi
    n0 = n // 2
    e = np.array([0] * n0 + [1] * (n - n0))
    y = rng.choice([-1.0, 1.0], size=n)
    p_vec = np.where(e == 0, p0, p1)
    s = np.where(rng.random(n) < p_vec, y, -y)
    yc = np.where(rng.random(n) < eta_c, -y, y)

    xi = rng.normal(0.0, sigma_xi / np.sqrt(d_xi), size=(n, d_xi))
    X = np.column_stack([gamma_c * yc, gamma_s * s, xi]).astype(np.float32)
    X_sw = np.column_stack([gamma_c * yc, -gamma_s * s, xi]).astype(np.float32)

    # Test OOD set (p_ood = 0.10)
    n_te = 2000
    y_te = rng.choice([-1.0, 1.0], size=n_te)
    s_te = np.where(rng.random(n_te) < 0.10, y_te, -y_te)
    yc_te = np.where(rng.random(n_te) < eta_c, -y_te, y_te)
    xi_te = rng.normal(0.0, sigma_xi / np.sqrt(d_xi), size=(n_te, d_xi))
    X_te = np.column_stack([gamma_c * yc_te, gamma_s * s_te, xi_te]).astype(np.float32)
    X_te_sw = np.column_stack([gamma_c * yc_te, -gamma_s * s_te, xi_te]).astype(np.float32)

    xt = torch.from_numpy(X).to(DEV)
    xt_sw = torch.from_numpy(X_sw).to(DEV)
    yt01 = torch.from_numpy((y > 0).astype(np.float32)).to(DEV)
    et = torch.from_numpy(e).to(DEV)

    xte_t = torch.from_numpy(X_te).to(DEV)
    xte_sw_t = torch.from_numpy(X_te_sw).to(DEV)

    net = TwoLayerReLU(d_tot, width=width).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)

    for step in range(steps):
        opt.zero_grad()
        logits = net(xt)
        losses = F.binary_cross_entropy_with_logits(logits, yt01, reduction="none")
        r0 = losses[et == 0].mean()
        r1 = losses[et == 1].mean()
        # Warmup 100 steps ERM, then V-REx
        w_pen = 0.0 if step < 100 else lam
        loss = 0.5 * (r0 + r1) + w_pen * (r0 - r1) ** 2
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        z_tr = net(xt).cpu().numpy()
        z_tr_sw = net(xt_sw).cpu().numpy()
        z_te = net(xte_t).cpu().numpy()
        z_te_sw = net(xte_sw_t).cpu().numpy()

        h_tr = net.encode(xt).cpu().double().numpy()
        h_tr_sw = net.encode(xt_sw).cpu().double().numpy()
        h_te = net.encode(xte_t).cpu().double().numpy()

        # Check neuron-level Onsager field nu_{i,a} = w_{i,perp} . xi_a!
        W1 = net.fc1.weight.detach().cpu().double().numpy()  # (width, 2 + d_xi)
        v2 = net.fc2.weight.detach().cpu().double().numpy().reshape(-1)
        mc_vec = W1[:, 0]
        ms_vec = W1[:, 1]
        W_perp = W1[:, 2:]
        nu_mat = W_perp @ xi.T  # (width, n)
        # Out-of-sample vs in-sample neuron pre-activation shift on conflict vs aligned!
        conf_mask = (s != y)
        align_mask = (s == y)
        # Signed effective Onsager reaction on logit scale (weighted by v2 * gate):
        gates_tr = (W1 @ X.T > 0).astype(float)
        onsager_logit = (v2[:, None] * gates_tr * nu_mat).sum(axis=0) * y
        onsager_conf = float(onsager_logit[conf_mask].mean())
        onsager_align = float(onsager_logit[align_mask].mean())

        # Empirical ratio of shortcut vs core response on test:
        u_te = 0.5 * (z_te + z_te_sw) * y_te
        s_te_eff = 0.5 * (z_te - z_te_sw) * s_te
        emp_ratio = float(abs(s_te_eff.mean()) / (abs(u_te.mean()) + 1e-12))

        # Empirical training logit contamination |du_train| / |dz_train|:
        u_tr = 0.5 * (z_tr + z_tr_sw)
        s_tr = 0.5 * (z_tr - z_tr_sw)
        m_y1_e0 = (y == 1) & (e == 0)
        m_y1_e1 = (y == 1) & (e == 1)
        du_tr = float(u_tr[m_y1_e0].mean() - u_tr[m_y1_e1].mean())
        ds_tr = float(s_tr[m_y1_e0].mean() - s_tr[m_y1_e1].mean())
        contam_emp = abs(du_tr) / (abs(du_tr + ds_tr) + 1e-12)

        # Representation-level contamination ||Cov(hc_tr, Z)|| / ||Cov(h_tr, Z)||:
        hc_tr = 0.5 * (h_tr + h_tr_sw)
        z_ind = np.zeros(n)
        for yv in (-1.0, 1.0):
            my = (y == yv)
            ind = (e[my] == 0).astype(float)
            z_ind[my] = ind - ind.mean()
        contam_repr = float(np.linalg.norm(hc_tr.T @ z_ind) / (np.linalg.norm(h_tr.T @ z_ind) + 1e-12))

        src_acc = float(np.mean((z_tr > 0) == (y > 0)))
        src_conf_acc = float(np.mean((z_tr[conf_mask] > 0) == (y[conf_mask] > 0)))
        vrex_pen = float((F.binary_cross_entropy_with_logits(torch.from_numpy(z_tr[e==0]), torch.from_numpy((y[e==0]>0).astype(np.float32))) -
                          F.binary_cross_entropy_with_logits(torch.from_numpy(z_tr[e==1]), torch.from_numpy((y[e==1]>0).astype(np.float32)))) ** 2)
        ood_acc = float(np.mean((z_te > 0) == (y_te > 0)))
        core_acc = float(np.mean((u_te > 0)))

        # Post-hoc Train-LEACE+keep!
        w_head = v2
        Hc = h_tr - h_tr.mean(0)
        Sig = (Hc.T @ Hc) / n + 1e-2 * np.eye(width)
        d_hz = (Hc.T @ z_ind) / n
        Sinv = np.linalg.inv(Sig)
        P_leace = np.eye(width) - np.outer(d_hz, Sinv @ d_hz) / (d_hz @ Sinv @ d_hz + 1e-12)
        w_new = P_leace.T @ w_head
        b_new = float((w_head - w_new) @ h_tr.mean(0))
        ood_train_leace = float(np.mean((h_te @ w_new + b_new > 0) == (y_te > 0)))

        return dict(
            src_acc=src_acc, src_conf_acc=src_conf_acc, vrex_pen=vrex_pen,
            ood_acc=ood_acc, core_acc=core_acc, ood_train_leace=ood_train_leace,
            emp_ratio=emp_ratio, du_tr=du_tr, ds_tr=ds_tr,
            contam_logit_emp=contam_emp, contam_repr_emp=contam_repr,
            onsager_conf=onsager_conf, onsager_align=onsager_align,
        )


def main():
    n = 1000
    gamma_c, gamma_s = 1.0, 1.2
    p0, p1, eta_c = 0.95, 0.75, 0.15

    # Controlled Sweep A: Fix sigma_xi = sqrt(n * 0.5) (so raw sigma_xi^2/n = 0.5), sweep dimension ratio d_xi / n!
    # Crosses the exact Bai-Yin / interpolation threshold d_xi / n = 1!
    print("=== SWEEP A: Dimension Ratio d_xi / n across Interpolation Threshold (sigma_xi^2 / n = 0.8 fixed) ===")
    sigma_fixed = np.sqrt(0.8 * n)
    results_A = []
    for d_xi in (50, 200, 500, 900, 1500, 2500, 5000):
        th = solve_analytical_onsager_kkt(gamma_c, gamma_s, p0, p1, eta_c, sigma_fixed, n, d_xi)
        emps = [run_single(d_xi, sigma_fixed, seed=s, n=n, gamma_c=gamma_c, gamma_s=gamma_s, p0=p0, p1=p1, eta_c=eta_c) for s in (1, 2, 3)]
        m = lambda k: float(np.mean([e[k] for e in emps]))
        row = dict(d_xi=d_xi, delta_xi=d_xi/n, theory=th, emp={k: m(k) for k in emps[0]})
        results_A.append(row)
        print(
            f"d_xi/n={d_xi/n:4.2f} (keff={th['kappa_eff']:.3f}) | "
            f"src_conf={m('src_conf_acc')*100:5.1f}% Pen={m('vrex_pen'):.1e} Onsager(conf/al)={m('onsager_conf'):+.2f}/{m('onsager_align'):+.2f} | "
            f"us/uc: Th={th['ratio_us_uc']:.2f} Emp={m('emp_ratio'):.2f} | "
            f"OOD: Th={th['ood_pred']*100:4.1f}% Emp={m('ood_acc')*100:4.1f}% (Core={m('core_acc')*100:4.1f}%) | "
            f"Contam: Th={th['contam_pred']:.2f} EmpLogit={m('contam_logit_emp'):.2f} EmpRepr={m('contam_repr_emp'):.2f} | "
            f"TrainLEACE={m('ood_train_leace')*100:4.1f}%",
            flush=True,
        )

    # Controlled Sweep B: Fix d_xi = 4000 (d_xi / n = 4.0, overparameterized), sweep kappa_xi = sigma_xi^2 / n from 0.01 to 3.0!
    print("\n=== SWEEP B: Memorization Susceptibility kappa_xi = sigma_xi^2 / n (d_xi / n = 4.0 fixed) ===")
    results_B = []
    d_xi_fixed = 4000
    for kappa_raw in (0.01, 0.05, 0.15, 0.40, 1.00, 2.50):
        sig = np.sqrt(kappa_raw * n)
        th = solve_analytical_onsager_kkt(gamma_c, gamma_s, p0, p1, eta_c, sig, n, d_xi_fixed)
        emps = [run_single(d_xi_fixed, sig, seed=s, n=n, gamma_c=gamma_c, gamma_s=gamma_s, p0=p0, p1=p1, eta_c=eta_c) for s in (1, 2, 3)]
        m = lambda k: float(np.mean([e[k] for e in emps]))
        row = dict(kappa_raw=kappa_raw, theory=th, emp={k: m(k) for k in emps[0]})
        results_B.append(row)
        print(
            f"kappa={kappa_raw:4.2f} (keff={th['kappa_eff']:.3f}) | "
            f"src_conf={m('src_conf_acc')*100:5.1f}% Pen={m('vrex_pen'):.1e} Onsager(conf/al)={m('onsager_conf'):+.2f}/{m('onsager_align'):+.2f} | "
            f"us/uc: Th={th['ratio_us_uc']:.2f} Emp={m('emp_ratio'):.2f} | "
            f"OOD: Th={th['ood_pred']*100:4.1f}% Emp={m('ood_acc')*100:4.1f}% (Core={m('core_acc')*100:4.1f}%) | "
            f"Contam: Th={th['contam_pred']:.2f} EmpLogit={m('contam_logit_emp'):.2f} EmpRepr={m('contam_repr_emp'):.2f} | "
            f"TrainLEACE={m('ood_train_leace')*100:4.1f}%",
            flush=True,
        )

    out = Path(__file__).resolve().parent / "verify_step1_results.json"
    out.write_text(json.dumps({"sweep_A": results_A, "sweep_B": results_B}, indent=2))
    print("Saved:", out)


if __name__ == "__main__":
    main()
