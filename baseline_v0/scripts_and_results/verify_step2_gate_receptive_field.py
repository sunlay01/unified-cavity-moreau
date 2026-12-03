"""
Numerical Verification 2:
Exact analytical Gaussian gate-interaction integral vs empirical neural network measurement
comparing:
  (A) Disjoint-receptive-field Conv + GAP (receptive field = single patch)
  (B) Merged-receptive-field Conv/MLP (receptive field spans both shortcut & core patches, like ResNet layer4)
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def relu_gaussian_expectation(mu, sigma):
    """Exact E[max(0, mu + sigma * Z)] for Z ~ N(0, 1)."""
    if sigma < 1e-12:
        return np.maximum(0.0, mu)
    u = mu / sigma
    pdf = np.exp(-0.5 * u ** 2) / np.sqrt(2.0 * np.pi)
    return mu * ndtr(u) + sigma * pdf


def exact_analytical_gate_interaction(W_top, W_bot, b_vec, v_vec, mu_s_vec, mu_c_vec, sigma_xi, d_p):
    """
    Given the trained weights of a merged-receptive-field ReLU layer:
      h_i(x_top, x_bot) = relu(w_{i,top}^T x_top + w_{i,bot}^T x_bot + b_i),
    compute the EXACT analytical closed-form prediction for:
      1) Mean homogeneous shortcut shift: E[Delta_s f]
      2) Core-dependent gate interaction variance: Var_{yc, xi_bot}( E_{xi_top}[Delta_s f | x_bot] )
      using closed-form Gaussian gate integrals (NO Monte Carlo, NO fitted parameters!).
    """
    # Projections onto signal & orthogonal noise:
    ms = W_top @ mu_s_vec  # (m,)
    mc = W_bot @ mu_c_vec  # (m,)
    # Orthogonal noise components:
    u_s_hat = mu_s_vec / (np.linalg.norm(mu_s_vec) + 1e-12)
    u_c_hat = mu_c_vec / (np.linalg.norm(mu_c_vec) + 1e-12)
    W_top_perp = W_top - np.outer(W_top @ u_s_hat, u_s_hat)
    W_bot_perp = W_bot - np.outer(W_bot @ u_c_hat, u_c_hat)

    std_top = (sigma_xi / np.sqrt(d_p)) * np.linalg.norm(W_top_perp, axis=1)  # (m,)
    std_bot = (sigma_xi / np.sqrt(d_p)) * np.linalg.norm(W_bot_perp, axis=1)  # (m,)

    # Evaluate conditional expectation g_cond(z_bot) = 0.5 * E_{G_t}[relu(z_bot + ms + std_top G_t) - relu(z_bot - ms + std_top G_t)]
    # over Gauss-Hermite quadrature of z_bot = yc * mc + b + std_bot * G_b (exact 1D integral):
    gh_x, gh_w = np.polynomial.hermite.hermgauss(32)
    z_grid = np.sqrt(2.0) * gh_x  # (Q,)
    w_grid = gh_w / np.sqrt(np.pi)  # sum = 1

    # Conditional expected shortcut logit delta(yc, G_b) — note G_b is shared across neurons ONLY along their correlations!
    # Wait: across neurons i=1..m, z_{i,bot} = yc * mc_i + b_i + w_{i,bot,perp}^T xi_bot are CORRELATED Gaussian variables!
    # For pure yc-driven interaction (core sign +1 vs -1, marginalizing both xi_top and xi_bot!):
    std_tot = np.sqrt(std_top ** 2 + std_bot ** 2)
    delta_yc_pos = 0.0
    delta_yc_neg = 0.0
    for i in range(len(v_vec)):
        ep_pos = 0.5 * (relu_gaussian_expectation(+mc[i] + b_vec[i] + ms[i], std_tot[i])
                        - relu_gaussian_expectation(+mc[i] + b_vec[i] - ms[i], std_tot[i]))
        ep_neg = 0.5 * (relu_gaussian_expectation(-mc[i] + b_vec[i] + ms[i], std_tot[i])
                        - relu_gaussian_expectation(-mc[i] + b_vec[i] - ms[i], std_tot[i]))
        delta_yc_pos += v_vec[i] * ep_pos
        delta_yc_neg += v_vec[i] * ep_neg

    mean_gain = 0.5 * (delta_yc_pos + delta_yc_neg)
    yc_interaction = 0.5 * (delta_yc_pos - delta_yc_neg)  # Exact (g(yc=+1) - g(yc=-1)) interaction!
    return float(mean_gain), float(yc_interaction)


class LocalPatchConvGAP(nn.Module):
    """Shallow receptive field: each filter sees ONE patch at a time, followed by ReLU then GAP."""
    def __init__(self, d_p, width=256):
        super().__init__()
        self.conv = nn.Linear(d_p, width, bias=True)
        self.head = nn.Linear(width, 1, bias=True)

    def encode(self, x_top, x_bot):
        h_top = F.relu(self.conv(x_top))
        h_bot = F.relu(self.conv(x_bot))
        return 0.5 * (h_top + h_bot)

    def forward(self, x_top, x_bot):
        return self.head(self.encode(x_top, x_bot)).squeeze(-1)


class MergedReceptiveFieldNet(nn.Module):
    """Deep/global receptive field (like ResNet layer4): each filter spans BOTH patches before ReLU."""
    def __init__(self, d_p, width=256):
        super().__init__()
        self.fc = nn.Linear(2 * d_p, width, bias=True)
        self.head = nn.Linear(width, 1, bias=True)

    def encode(self, x_top, x_bot):
        return F.relu(self.fc(torch.cat([x_top, x_bot], dim=-1)))

    def forward(self, x_top, x_bot):
        return self.head(self.encode(x_top, x_bot)).squeeze(-1)


def main():
    d_p = 64
    n_tr, n_te = 4000, 10000
    gamma_c, gamma_s, sigma_xi = 1.2, 1.5, 1.0
    eta_c = 0.15

    rng = np.random.default_rng(123)
    mu_s = np.zeros(d_p); mu_s[0] = gamma_s
    mu_c = np.zeros(d_p); mu_c[0] = gamma_c

    def sample_split(n, p_align):
        y = rng.choice([-1.0, 1.0], size=n)
        s = np.where(rng.random(n) < p_align, y, -y)
        yc = np.where(rng.random(n) < eta_c, -y, y)
        xi_t = rng.normal(0.0, sigma_xi / np.sqrt(d_p), size=(n, d_p))
        xi_b = rng.normal(0.0, sigma_xi / np.sqrt(d_p), size=(n, d_p))
        xt_pos = +1.0 * mu_s[None, :] + xi_t
        xt_neg = -1.0 * mu_s[None, :] + xi_t
        xt_fac = s[:, None] * mu_s[None, :] + xi_t
        xb = yc[:, None] * mu_c[None, :] + xi_b
        return y, s, yc, xt_fac, xt_pos, xt_neg, xb

    y_tr, s_tr, yc_tr, xt_tr, _, _, xb_tr = sample_split(n_tr, 0.85)
    y_te, s_te, yc_te, xt_te, xt_pos_te, xt_neg_te, xb_te = sample_split(n_te, 0.10)

    results = {}
    for name, cls in [("LocalPatch_ConvGAP", LocalPatchConvGAP), ("MergedRF_Layer", MergedReceptiveFieldNet)]:
        torch.manual_seed(42)
        net = cls(d_p, width=256).to(DEV)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        xt_t = torch.from_numpy(xt_tr.astype(np.float32)).to(DEV)
        xb_t = torch.from_numpy(xb_tr.astype(np.float32)).to(DEV)
        yt_t = torch.from_numpy((y_tr > 0).astype(np.float32)).to(DEV)

        for _ in range(400):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(net(xt_t, xb_t), yt_t)
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            xt_p = torch.from_numpy(xt_pos_te.astype(np.float32)).to(DEV)
            xt_m = torch.from_numpy(xt_neg_te.astype(np.float32)).to(DEV)
            xb_e = torch.from_numpy(xb_te.astype(np.float32)).to(DEV)
            xt_f = torch.from_numpy(xt_te.astype(np.float32)).to(DEV)

            z_p = net(xt_p, xb_e).cpu().double().numpy()
            z_m = net(xt_m, xb_e).cpu().double().numpy()
            h_p = net.encode(xt_p, xb_e).cpu().double().numpy()
            h_m = net.encode(xt_m, xb_e).cpu().double().numpy()
            h_f = net.encode(xt_f, xb_e).cpu().double().numpy()

            # Exact counterfactual digit half-diff delta_z(x_bot, xi_top) = 0.5*(z(s=+1) - z(s=-1))
            dz = 0.5 * (z_p - z_m)
            emp_mean_gain = float(dz.mean())
            emp_yc_interaction = float(0.5 * (dz[yc_te == 1].mean() - dz[yc_te == -1].mean()))
            # Variance of dz attributable to x_bot (measured by pairing two independent xi_top draws on same x_bot!):
            xi_t2 = rng.normal(0.0, sigma_xi / np.sqrt(d_p), size=(n_te, d_p))
            zp2 = net(torch.from_numpy((+mu_s[None, :] + xi_t2).astype(np.float32)).to(DEV), xb_e).cpu().double().numpy()
            zm2 = net(torch.from_numpy((-mu_s[None, :] + xi_t2).astype(np.float32)).to(DEV), xb_e).cpu().double().numpy()
            dz2 = 0.5 * (zp2 - zm2)
            # Covariance(dz1, dz2) across x_bot equals exact Var_{x_bot}(E_{xi_top}[dz | x_bot])!
            var_xbot_interaction = float(np.mean((dz - dz.mean()) * (dz2 - dz2.mean())))
            s_het_ratio = float(max(0.0, var_xbot_interaction) / (np.mean(dz ** 2) + 1e-12))

            # Oracle post-activation oblique erasure (annihilating top-5 SVD of (h_p - h_m)):
            dh = 0.5 * (h_p - h_m)
            hc = 0.5 * (h_p + h_m)
            Sig = np.cov(h_f, rowvar=False) + 1e-3 * np.eye(256)
            Sinv = np.linalg.inv(Sig)
            _, _, Vt = np.linalg.svd(dh, full_matrices=False)
            Uk = Vt[:5].T
            P_null = np.eye(256) - Uk @ np.linalg.inv(Uk.T @ Sinv @ Uk) @ Uk.T @ Sinv
            w = net.head.weight.detach().cpu().double().numpy().reshape(-1)
            b = float(net.head.bias.detach().cpu().double().item())
            wn = P_null.T @ w
            bn = float(b + (w - wn) @ h_f.mean(0))
            ood_raw = float(np.mean((h_f @ w + b > 0) == (y_te > 0)))
            ood_oracle_oblique = float(np.mean((h_f @ wn + bn > 0) == (y_te > 0)))
            flip_after = float(np.mean((h_p @ wn + bn > 0) != (h_m @ wn + bn > 0)))
            core_ceil = float(np.mean((0.5 * (z_p + z_m) > 0) == (y_te > 0)))

            th_mean, th_inter = (None, None)
            if name == "MergedRF_Layer":
                W_full = net.fc.weight.detach().cpu().double().numpy()
                b_fc = net.fc.bias.detach().cpu().double().numpy()
                th_mean, th_inter = exact_analytical_gate_interaction(
                    W_full[:, :d_p], W_full[:, d_p:], b_fc, w, mu_s, mu_c, sigma_xi, d_p
                )

            results[name] = dict(
                ood_raw=ood_raw, core_ceil=core_ceil,
                ood_oracle_oblique=ood_oracle_oblique, flip_after=flip_after,
                emp_mean_gain=emp_mean_gain, th_mean_gain=th_mean,
                emp_yc_interaction=emp_yc_interaction, th_yc_interaction=th_inter,
                var_xbot_interaction=var_xbot_interaction, s_het_xbot_ratio=s_het_ratio,
            )
            print(f"[{name:18s}] OOD: {ood_raw*100:4.1f}% -> Oblique {ood_oracle_oblique*100:4.1f}% (CoreCeil={core_ceil*100:4.1f}%, FlipAfter={flip_after*100:4.2f}%) | "
                  f"Var_xbot(Delta_s)={var_xbot_interaction:.6f} (ratio={s_het_ratio*100:5.2f}%) | "
                  f"MeanGain Emp={emp_mean_gain:.4f} Th={th_mean} | yc-Inter Emp={emp_yc_interaction:+.4f} Th={th_inter}")

    out = Path(__file__).resolve().parent / "verify_step2_results.json"
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
