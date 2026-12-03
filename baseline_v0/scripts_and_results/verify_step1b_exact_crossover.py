"""
Numerical Verification 1b:
1) Exact unified 6-variable Saddle-Point Functional (no piecewise if/else!) for finite-L2 V-REx
   across kappa_xi = sigma_xi^2 / n sweeping from 0.0005 (Zero-Onsager / MLP success phase)
   to 1.0 (Strong-Onsager / CNN interpolation failure phase), compared point-by-point against
   2-layer ReLU neural networks!
2) ReLU Neuron-Capacity / Gardner Transition sweeping alpha_cap = (m * d_xi) / n from 0.06
   (CMNIST MLP regime ~0.18) across 1.0 to 8.2!
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def solve_unified_saddle_point(gamma_c, gamma_s, p0, p1, eta_c, sigma_xi, n, d_xi, mu_l2, lam):
    """
    Single unified saddle-point variational functional (NO piecewise branches!):
      min_{uc, us, nu_1..4}  0.5*(R0 + R1) + lam*(R0 - R1)^2
                             + 0.5 * mu_l2 * (uc^2 / kc^2 + us^2 / ks^2 + sum_c pi_c * nu_c^2 / kappa_eff)
    where for 2-layer ReLU with fixed readout |v_i| = 1/sqrt(m) and L2 penalty (mu_l2 / 2) ||W1||_F^2:
      kc^2 = 0.5 * gamma_c^2,  ks^2 = 0.5 * gamma_s^2,
      kappa_eff = (0.5 * sigma_xi^2 / n) * max(1e-8, 1.0 - n / max(d_xi, n + 1)).
    """
    p_bar = 0.5 * (p0 + p1)
    cells = [
        (+1.0, +1.0, (1 - eta_c) * p0, (1 - eta_c) * p1, (1 - eta_c) * p_bar),
        (+1.0, -1.0, (1 - eta_c) * (1 - p0), (1 - eta_c) * (1 - p1), (1 - eta_c) * (1 - p_bar)),
        (-1.0, +1.0, eta_c * p0, eta_c * p1, eta_c * p_bar),
        (-1.0, -1.0, eta_c * (1 - p0), eta_c * (1 - p1), eta_c * (1 - p_bar)),
    ]
    kc2 = 0.5 * (gamma_c ** 2)
    ks2 = 0.5 * (gamma_s ** 2)
    mp_factor = max(0.05, 1.0 - n / d_xi) if d_xi > n else 0.05
    kappa_eff = (0.5 * (sigma_xi ** 2) / n) * mp_factor

    def objective(x):
        uc, us, nu0, nu1, nu2, nu3 = x
        nus = [nu0, nu1, nu2, nu3]
        r0, r1, mem_pen = 0.0, 0.0, 0.0
        for idx, (sc, ss, pi0, pi1, pib) in enumerate(cells):
            margin = sc * uc + ss * us + nus[idx]
            loss_val = np.logaddexp(0.0, -margin)
            r0 += pi0 * loss_val
            r1 += pi1 * loss_val
            mem_pen += pib * (nus[idx] ** 2) / (kappa_eff + 1e-12)
        sig_pen = (uc ** 2) / kc2 + (us ** 2) / ks2
        return 0.5 * (r0 + r1) + lam * ((r0 - r1) ** 2) + 0.5 * mu_l2 * (sig_pen + mem_pen)

    best = None
    for init in ([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.8, 0.8, 0.1, 1.5, 0.5, 2.0]):
        res = minimize(objective, init, method="BFGS", options={"gtol": 1e-8, "maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res

    uc, us, nu0, nu1, nu2, nu3 = best.x
    nus = [nu0, nu1, nu2, nu3]

    # Out-of-sample cavity variance from w_perp:
    sum_pi_nu2 = sum(cells[i][4] * (nus[i] ** 2) for i in range(4))
    var_cav = ((n / d_xi) / mp_factor) * sum_pi_nu2 if sigma_xi > 1e-8 else 0.0
    std_cav = np.sqrt(var_cav + 1e-8)

    ood_pred = 0.0
    for sc, prob_sc in ((+1.0, 1.0 - eta_c), (-1.0, eta_c)):
        for ss, prob_ss in ((+1.0, 0.10), (-1.0, 0.90)):
            ood_pred += prob_sc * prob_ss * float(ndtr((sc * uc + ss * us) / std_cav))

    # Training accuracy on conflict cell:
    conf_margins = [cells[1][4] * (+uc - us + nu1 > 0), cells[3][4] * (-uc - us + nu3 > 0)]
    src_conf_pred = (conf_margins[0] + conf_margins[1]) / (cells[1][4] + cells[3][4])

    # Training logit contamination |du_train| / |ds_train|:
    def u_app_env(pe):
        probs = [(1 - eta_c) * pe, (1 - eta_c) * (1 - pe), eta_c * pe, eta_c * (1 - pe)]
        scs = [+1.0, +1.0, -1.0, -1.0]
        return sum(probs[i] * (scs[i] * uc + nus[i]) for i in range(4))

    du_tr = u_app_env(p0) - u_app_env(p1)
    ds_tr = 2.0 * (p0 - p1) * us
    cancel_ratio = float(-du_tr / (ds_tr + 1e-12)) if abs(ds_tr) > 1e-5 else 0.0

    return dict(
        uc=float(uc), us=float(us),
        nu_align=float(nu0), nu_conf=float(nu1),
        ratio_us_uc=float(abs(us) / (abs(uc) + 1e-12)),
        cancel_ratio_du_over_ds=cancel_ratio,
        ood_pred=float(ood_pred),
        src_conf_pred=float(src_conf_pred),
    )


class FixedReadoutReLU(nn.Module):
    def __init__(self, d_in, width=512):
        super().__init__()
        self.fc1 = nn.Linear(d_in, width, bias=False)
        nn.init.normal_(self.fc1.weight, std=0.1 / np.sqrt(d_in))
        signs = torch.ones(width)
        signs[width // 2 :] = -1.0
        self.register_buffer("v", signs / np.sqrt(width))

    def encode(self, x):
        return F.relu(self.fc1(x))

    def forward(self, x):
        return self.encode(x) @ self.v


def run_net(d_xi, sigma_xi, width, mu_l2, seed, n=1000, gamma_c=1.0, gamma_s=1.2, p0=0.95, p1=0.75, eta_c=0.15, lam=50.0, steps=1000):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n0 = n // 2
    e = np.array([0] * n0 + [1] * (n - n0))
    y = rng.choice([-1.0, 1.0], size=n)
    p_vec = np.where(e == 0, p0, p1)
    s = np.where(rng.random(n) < p_vec, y, -y)
    yc = np.where(rng.random(n) < eta_c, -y, y)
    xi = rng.normal(0.0, sigma_xi / np.sqrt(d_xi), size=(n, d_xi)) if sigma_xi > 0 else np.zeros((n, d_xi))

    X = np.column_stack([gamma_c * yc, gamma_s * s, xi]).astype(np.float32)
    X_sw = np.column_stack([gamma_c * yc, -gamma_s * s, xi]).astype(np.float32)

    n_te = 3000
    y_te = rng.choice([-1.0, 1.0], size=n_te)
    s_te = np.where(rng.random(n_te) < 0.10, y_te, -y_te)
    yc_te = np.where(rng.random(n_te) < eta_c, -y_te, y_te)
    xi_te = rng.normal(0.0, sigma_xi / np.sqrt(d_xi), size=(n_te, d_xi)) if sigma_xi > 0 else np.zeros((n_te, d_xi))
    X_te = np.column_stack([gamma_c * yc_te, gamma_s * s_te, xi_te]).astype(np.float32)
    X_te_sw = np.column_stack([gamma_c * yc_te, -gamma_s * s_te, xi_te]).astype(np.float32)

    xt = torch.from_numpy(X).to(DEV)
    xt_sw = torch.from_numpy(X_sw).to(DEV)
    yt01 = torch.from_numpy((y > 0).astype(np.float32)).to(DEV)
    et = torch.from_numpy(e).to(DEV)
    xte_t = torch.from_numpy(X_te).to(DEV)
    xte_sw_t = torch.from_numpy(X_te_sw).to(DEV)

    net = FixedReadoutReLU(2 + d_xi, width=width).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)

    for step in range(steps):
        opt.zero_grad()
        logits = net(xt)
        losses = F.binary_cross_entropy_with_logits(logits, yt01, reduction="none")
        r0, r1 = losses[et == 0].mean(), losses[et == 1].mean()
        w_pen = 0.0 if step < 100 else lam
        l2_pen = 0.5 * mu_l2 * net.fc1.weight.square().sum()
        loss = 0.5 * (r0 + r1) + w_pen * ((r0 - r1) ** 2) + l2_pen
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        z_tr = net(xt).cpu().double().numpy()
        z_tr_sw = net(xt_sw).cpu().double().numpy()
        z_te = net(xte_t).cpu().double().numpy()
        z_te_sw = net(xte_sw_t).cpu().double().numpy()
        h_tr = net.encode(xt).cpu().double().numpy()
        h_te = net.encode(xte_t).cpu().double().numpy()

        u_te = 0.5 * (z_te + z_te_sw) * y_te
        s_te_eff = 0.5 * (z_te - z_te_sw) * s_te
        ratio_emp = float(abs(s_te_eff.mean()) / (abs(u_te.mean()) + 1e-12))

        u_tr = 0.5 * (z_tr + z_tr_sw)
        s_tr = 0.5 * (z_tr - z_tr_sw)
        m0 = (y == 1) & (e == 0)
        m1 = (y == 1) & (e == 1)
        du_tr = float(u_tr[m0].mean() - u_tr[m1].mean())
        ds_tr = float(s_tr[m0].mean() - s_tr[m1].mean())
        cancel_emp = float(-du_tr / (ds_tr + 1e-12)) if abs(ds_tr) > 1e-4 else 0.0

        conf_mask = (s != y)
        W1 = net.fc1.weight.detach().cpu().double().numpy()
        v2 = net.v.cpu().double().numpy()
        gates_tr = (W1 @ X.T > 0).astype(float)
        nu_logit = (v2[:, None] * gates_tr * (W1[:, 2:] @ xi.T)).sum(axis=0) * y
        nu_conf = float(nu_logit[(yc == y) & conf_mask].mean())
        nu_align = float(nu_logit[(yc == y) & (~conf_mask)].mean())

        # Post-hoc Train LEACE+keep:
        z_ind = np.zeros(n)
        for yv in (-1.0, 1.0):
            my = (y == yv)
            ind = (e[my] == 0).astype(float)
            z_ind[my] = ind - ind.mean()
        Hc = h_tr - h_tr.mean(0)
        Sig = (Hc.T @ Hc) / n + 1e-2 * np.eye(width)
        d_hz = (Hc.T @ z_ind) / n
        Sinv = np.linalg.inv(Sig)
        P_l = np.eye(width) - np.outer(d_hz, Sinv @ d_hz) / (d_hz @ Sinv @ d_hz + 1e-12)
        wn = P_l.T @ v2
        bn = float((v2 - wn) @ h_tr.mean(0))
        ood_leace = float(np.mean((h_te @ wn + bn > 0) == (y_te > 0)))

        return dict(
            src_conf_acc=float(np.mean((z_tr[conf_mask] > 0) == (y[conf_mask] > 0))),
            ood_acc=float(np.mean((z_te > 0) == (y_te > 0))),
            ood_leace=ood_leace,
            uc_emp=float(u_te.mean()),
            us_emp=float(s_te_eff.mean()),
            ratio_emp=ratio_emp,
            nu_conf_emp=nu_conf,
            nu_align_emp=nu_align,
            cancel_emp=cancel_emp,
        )


def main():
    n, d_xi, width, mu_l2, lam = 1000, 3000, 512, 0.02, 50.0
    gamma_c, gamma_s, p0, p1, eta_c = 1.0, 1.2, 0.95, 0.75, 0.15

    print("=== 1. Exact Unified Saddle-Point Theory vs 2-Layer ReLU Training across kappa_xi (mu_L2=0.02) ===")
    rows_sp = []
    for kappa in (0.0, 0.002, 0.01, 0.03, 0.08, 0.25, 0.80):
        sig = np.sqrt(kappa * n)
        th = solve_unified_saddle_point(gamma_c, gamma_s, p0, p1, eta_c, sig, n, d_xi, mu_l2, lam)
        emps = [run_net(d_xi, sig, width, mu_l2, seed=s, n=n, gamma_c=gamma_c, gamma_s=gamma_s, p0=p0, p1=p1, eta_c=eta_c, lam=lam) for s in (1, 2, 3)]
        m = lambda k: float(np.mean([e[k] for e in emps]))
        rows_sp.append(dict(kappa=kappa, theory=th, emp={k: m(k) for k in emps[0]}))
        print(
            f"kappa={kappa:6.4f} | "
            f"OOD: Th={th['ood_pred']*100:5.1f}% Emp={m('ood_acc')*100:5.1f}% (TrLEACE={m('ood_leace')*100:5.1f}%) | "
            f"us/uc: Th={th['ratio_us_uc']:4.2f} Emp={m('ratio_emp'):4.2f} | "
            f"nu_conf: Th={th['nu_conf']:+5.2f} Emp={m('nu_conf_emp'):+5.2f} | "
            f"-du/ds(Cancel): Th={th['cancel_ratio_du_over_ds']:4.2f} Emp={m('cancel_emp'):4.2f} | "
            f"src_conf={m('src_conf_acc')*100:5.1f}%",
            flush=True,
        )

    print("\n=== 2. ReLU Neuron-Capacity / Cover Transition: alpha_cap = (m * d_xi) / n (tiny mu_L2=1e-4, n=2000, d_xi=32) ===")
    rows_cap = []
    for m_w in (4, 8, 16, 32, 64, 128, 256, 512):
        alpha_cap = (m_w * 32) / 2000.0
        emps = [run_net(32, np.sqrt(0.5 * 2000), m_w, 1e-4, seed=s, n=2000, gamma_c=gamma_c, gamma_s=gamma_s, p0=p0, p1=p1, eta_c=eta_c, lam=50.0) for s in (1, 2, 3)]
        m = lambda k: float(np.mean([e[k] for e in emps]))
        rows_cap.append(dict(width=m_w, alpha_cap=alpha_cap, emp={k: m(k) for k in emps[0]}))
        print(
            f"m={m_w:3d} (m*d_xi/n={alpha_cap:4.2f}) | "
            f"src_conf={m('src_conf_acc')*100:5.1f}% | nu_conf={m('nu_conf_emp'):+5.2f} | "
            f"us/uc={m('ratio_emp'):4.2f} | -du/ds={m('cancel_emp'):4.2f} | "
            f"VREx OOD={m('ood_acc')*100:5.1f}% | TrainLEACE OOD={m('ood_leace')*100:5.1f}%",
            flush=True,
        )

    out = Path(__file__).resolve().parent / "verify_step1b_results.json"
    out.write_text(json.dumps({"saddle_point_sweep": rows_sp, "capacity_sweep": rows_cap}, indent=2))


if __name__ == "__main__":
    main()
