import json
import sys
from pathlib import Path
import numpy as np
import torch

ARCHIVE = Path("/Users/sunlay/Documents/Codex/2026-11-12/new-chat-4/work/birm_cifarmnist_seed21")
CF_THREE = Path("/Users/sunlay/Documents/Codex/2026-11-12/new-chat-4/work/cifarmnist_binary_three_seeds")
LEACE_DIR = Path("/Users/sunlay/Documents/Codex/2026-11-07/https-github-com-sunlay01-ood-dynamics/work/audit_repo/experiments/class_conditional_leace_20261130/algorithms")

sys.path.insert(0, str(ARCHIVE))
sys.path.insert(0, str(CF_THREE))
sys.path.insert(0, str(LEACE_DIR))

import run as ref
from audit_uniform_saturation import paired_view
from class_conditional_leace import (
    build_class_env_Z,
    fit_class_conditional_leace,
    fit_within_y_leace,
    apply_leace_to_head,
    split_half_excess_replicability,
)


def load_ckpt(seed, fam, arm, step):
    root = ARCHIVE if seed == 21 else CF_THREE / f"seed{seed}"
    folder = (root if fam == "vrex" else root / "irmv1") if seed == 21 else root / fam
    path = root / "warm_100.pt" if step == 100 else folder / f"{arm}_{step}.pt"
    cp = torch.load(path, map_location="cpu", weights_only=True)
    return cp["model"]


@torch.inference_mode()
def extract_features(net, x, batch_bn=False):
    net.train(batch_bn)
    if batch_bn:
        # Official protocol passes entire 1000-image test tensor at once
        h = net.encoder(x.to(ref.DEV)).cpu().double().numpy()
        z = net.class_classifier(torch.from_numpy(h).float().to(ref.DEV)).flatten().cpu().double().numpy()
        return h, z
    hs = []
    for b in x.split(256):
        hs.append(net.encoder(b.to(ref.DEV)).cpu().double().numpy())
    h = np.concatenate(hs, axis=0)
    w = net.class_classifier.weight.detach().cpu().double().numpy().reshape(-1)
    b0 = float(net.class_classifier.bias.detach().cpu().double().item())
    z = h @ w + b0
    return h, z


def compute_rmt_r(evals):
    pos = np.sort(evals[evals > 1e-8])[::-1]
    if len(pos) < 20:
        return float("nan")
    # bulk: drop top 5% spikes and bottom 20% near-zero tail
    lo = max(1, int(0.05 * len(pos)))
    hi = int(0.80 * len(pos))
    bulk = np.sort(pos[lo:hi])
    gaps = np.diff(bulk)
    gaps = gaps[gaps > 1e-12]
    if len(gaps) < 5:
        return float("nan")
    r = np.minimum(gaps[:-1], gaps[1:]) / np.maximum(gaps[:-1], gaps[1:])
    return float(np.mean(r))


def compute_chi_sg(h, rng):
    idx = rng.choice(len(h), size=min(512, len(h)), replace=False)
    hc = h[idx] - h.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(hc, axis=1, keepdims=True) + 1e-12
    hn = hc / norms
    Q = hn @ hn.T
    iu = np.triu_indices(len(idx), k=1)
    return float(np.var(Q[iu]))


def main():
    torch.set_num_threads(4)
    rng = np.random.default_rng(42)

    # Load source and test splits
    px_src, y_src_t, e_src_t, ag_src_t = ref.load_split("source")
    x_src = ref.normalized(px_src)
    sw_src = paired_view(x_src, y_src_t.bool(), ag_src_t.bool())
    y_src = y_src_t.numpy().astype(int).reshape(-1)
    e_src = e_src_t.numpy().astype(int).reshape(-1)
    ag_src = ag_src_t.bool().numpy().reshape(-1)

    px_te, y_te_t, _, ag_te_t = ref.load_split("test")
    x_te_norm = ref.normalized(px_te)
    sw_te_norm = paired_view(x_te_norm, y_te_t.bool(), ag_te_t.bool())
    x_te_off = px_te.float() / 255.0
    sw_te_off = paired_view(x_te_off, y_te_t.bool(), ag_te_t.bool())
    y_te = y_te_t.numpy().astype(int).reshape(-1)
    ag_te = ag_te_t.bool().numpy().reshape(-1)
    digit_src = np.where(ag_src, y_src, 1 - y_src)
    digit_te = np.where(ag_te, y_te, 1 - y_te)

    Z_src = build_class_env_Z(y_src, e_src)

    configs = [
        ("warm", "warm", 100),
        ("irmv1", "native", 200),
        ("irmv1", "native", 500),
        ("irmv1", "uniform", 500),
        ("vrex", "native", 200),
        ("vrex", "native", 500),
        ("vrex", "uniform", 500),
    ]

    rows = []
    for seed in (21, 22, 23):
        for fam, arm, step in configs:
            state = load_ckpt(seed, "vrex" if fam == "warm" else fam, "native" if fam == "warm" else arm, step)
            net = ref.network()
            net.load_state_dict(state)
            net.eval()

            w = net.class_classifier.weight.detach().cpu().double().numpy().reshape(-1)
            b = float(net.class_classifier.bias.detach().cpu().double().item())

            h_src, z_src = extract_features(net, x_src, batch_bn=False)
            h_src_sw, z_src_sw = extract_features(net, sw_src, batch_bn=False)

            h_te, z_te = extract_features(net, x_te_norm, batch_bn=False)
            h_te_sw, z_te_sw = extract_features(net, sw_te_norm, batch_bn=False)

            # Also check official BN test
            h_te_off, z_te_off = extract_features(net, x_te_off, batch_bn=True)

            # Counterfactual decomposition: h = h_core + h_short
            hc_src = 0.5 * (h_src + h_src_sw)
            hs_src = 0.5 * (h_src - h_src_sw)
            hc_te = 0.5 * (h_te + h_te_sw)
            hs_te = 0.5 * (h_te - h_te_sw)

            # 1. Covariance spectrum, PR, RMT <r>, chi_SG
            h_centered = h_src - h_src.mean(axis=0, keepdims=True)
            cov = (h_centered.T @ h_centered) / len(h_src)
            evals = np.linalg.eigvalsh(cov)[::-1]
            evals_pos = np.maximum(evals, 0.0)
            pr = float((evals_pos.sum() ** 2) / (np.sum(evals_pos ** 2) + 1e-12))
            top1_frac = float(evals_pos[0] / (evals_pos.sum() + 1e-12))
            rmt_r = compute_rmt_r(evals_pos)
            chi_sg = compute_chi_sg(h_src, rng)

            # 2. Subspace collinearity & channel polysemanticity (evaluated on test to avoid train memorization)
            mu_core = hc_te[y_te == 1].mean(0) - hc_te[y_te == 0].mean(0)
            mu_short = hs_te[digit_te == 1].mean(0) - hs_te[digit_te == 0].mean(0)
            cos_cs = float(abs(mu_core @ mu_short) / (np.linalg.norm(mu_core) * np.linalg.norm(mu_short) + 1e-12))

            # Channel selectivity t-stats on test
            std_c = np.sqrt(0.5 * (hc_te[y_te == 1].var(0) + hc_te[y_te == 0].var(0)) + 1e-8)
            std_s = np.sqrt(0.5 * (hs_te[digit_te == 1].var(0) + hs_te[digit_te == 0].var(0)) + 1e-8)
            t_core = np.abs(mu_core) / std_c
            t_short = np.abs(mu_short) / std_s
            poly_frac = float(np.mean((t_core > 0.3) & (t_short > 0.3)))

            # 3. Homogeneous vs Car-dependent interaction share in shortcut logit & representation (test)
            u_te = 0.5 * (z_te + z_te_sw)
            s_te = 0.5 * (z_te - z_te_sw)  # signed with input digit; align by digit_te
            s_te_signed = np.where(digit_te == 1, s_te, -s_te)
            s_mean_sq = float(np.mean(s_te_signed) ** 2)
            s_tot_sq = float(np.mean(s_te_signed ** 2))
            s_het_frac_logit = float((s_tot_sq - s_mean_sq) / (s_tot_sq + 1e-12))

            hs_te_signed = np.where((digit_te == 1)[:, None], hs_te, -hs_te)
            hs_mean_vec = hs_te_signed.mean(0)
            hs_het_frac_repr = float(np.mean(np.sum((hs_te_signed - hs_mean_vec) ** 2, axis=1)) / (np.mean(np.sum(hs_te_signed ** 2, axis=1)) + 1e-12))

            # Zero-gate switching across the 512 GAP channels when swapping digit
            active_x = h_te > 1e-6
            active_sw = h_te_sw > 1e-6
            dead_frac = float(np.mean(~active_x & ~active_sw))
            channel_flip_frac = float(np.mean(active_x != active_sw))

            # 4. Source identifiability: Sigma_HZ decomposition into hc_src vs hs_src!
            Zc = Z_src - Z_src.mean(0, keepdims=True)
            sig_hz = (h_src.T @ Zc) / len(h_src)
            sig_hcz = (hc_src.T @ Zc) / len(h_src)
            sig_hsz = (hs_src.T @ Zc) / len(h_src)
            core_contam_ratio = float(np.linalg.norm(sig_hcz) / (np.linalg.norm(sig_hz) + 1e-12))
            short_purity_ratio = float(np.linalg.norm(sig_hsz) / (np.linalg.norm(sig_hz) + 1e-12))
            cos_hz_mushort = float(
                np.linalg.norm((mu_short / (np.linalg.norm(mu_short) + 1e-12)) @ sig_hz)
                / (np.linalg.norm(sig_hz) + 1e-12)
            )

            # HFC metric
            # class-averaged env mean diff on source
            d_list = []
            chi_w = np.zeros_like(cov)
            for yv in (0, 1):
                m0 = h_src[(y_src == yv) & (e_src == 0)].mean(0)
                m1 = h_src[(y_src == yv) & (e_src == 1)].mean(0)
                d_list.append(m1 - m0)
                for ev in (0, 1):
                    sub = h_src[(y_src == yv) & (e_src == ev)]
                    sc = sub - sub.mean(0, keepdims=True)
                    chi_w += (sc.T @ sc) / len(h_src)
            d_bar = 0.5 * (d_list[0] + d_list[1])
            hfc = float(abs(w @ d_bar) / np.sqrt(max(w @ chi_w @ w, 1e-12)))

            r_real, r_null, r_exc_val = split_half_excess_replicability(h_src, y_src, e_src, seed=seed)

            # 5. Test interventions on frozen 512-dim head!
            src_acc = float(np.mean((z_src > 0) == (y_src == 1)))
            src_conflict_acc = float(np.mean((z_src[~ag_src] > 0) == (y_src[~ag_src] == 1)))
            ood_norm = float(np.mean((z_te > 0) == (y_te == 1)))
            ood_off = float(np.mean((z_te_off > 0) == (y_te == 1)))
            core_acc = float(np.mean((u_te > 0) == (y_te == 1)))
            flip_rate = float(np.mean((z_te > 0) != (z_te_sw > 0)))

            # Fit OrthProj+keep, LEACE+keep (reg=1e-4, 1e-2, 1e-1), WithinY-LEACE+keep, and Oracle-Digit LEACE+keep
            interventions = {}
            for reg in (1e-4, 1e-2, 1e-1):
                op = fit_class_conditional_leace(h_src, y_src, e_src, reg=reg)
                w_l, b_l = apply_leace_to_head(w, b, op["P_leace"], op["mu_H"])
                z_l = h_te @ w_l + b_l
                z_l_sw = h_te_sw @ w_l + b_l
                interventions[f"leace_{reg}"] = (
                    float(np.mean((z_l > 0) == (y_te == 1))),
                    float(np.mean((0.5 * (z_l + z_l_sw) > 0) == (y_te == 1))),
                    float(np.mean((z_l > 0) != (z_l_sw > 0))),
                )
                if reg == 1e-4:
                    w_o, b_o = apply_leace_to_head(w, b, op["P_orth"], op["mu_H"])
                    z_o = h_te @ w_o + b_o
                    z_o_sw = h_te_sw @ w_o + b_o
                    interventions["orthproj"] = (
                        float(np.mean((z_o > 0) == (y_te == 1))),
                        float(np.mean((0.5 * (z_o + z_o_sw) > 0) == (y_te == 1))),
                        float(np.mean((z_o > 0) != (z_o_sw > 0))),
                    )

            op_wy = fit_within_y_leace(h_src, y_src, e_src, reg=1e-2)
            w_wy, b_wy = apply_leace_to_head(w, b, op_wy["P_leace"], op_wy["mu_H"])
            z_wy = h_te @ w_wy + b_wy
            z_wy_sw = h_te_sw @ w_wy + b_wy
            interventions["withiny_1e-2"] = (
                float(np.mean((z_wy > 0) == (y_te == 1))),
                float(np.mean((0.5 * (z_wy + z_wy_sw) > 0) == (y_te == 1))),
                float(np.mean((z_wy > 0) != (z_wy_sw > 0))),
            )

            # Oracle counterfactual digit LEACE on source (pass digit_src as environment!)
            op_or = fit_class_conditional_leace(h_src, y_src, digit_src, reg=1e-2)
            w_or, b_or = apply_leace_to_head(w, b, op_or["P_leace"], op_or["mu_H"])
            z_or = h_te @ w_or + b_or
            z_or_sw = h_te_sw @ w_or + b_or
            interventions["oracle_digit_leace"] = (
                float(np.mean((z_or > 0) == (y_te == 1))),
                float(np.mean((0.5 * (z_or + z_or_sw) > 0) == (y_te == 1))),
                float(np.mean((z_or > 0) != (z_or_sw > 0))),
            )

            rec = dict(
                seed=seed, fam=fam, arm=arm, step=step,
                src_acc=src_acc, src_conflict_acc=src_conflict_acc,
                ood_norm=ood_norm, ood_off=ood_off, core_acc=core_acc, flip_rate=flip_rate,
                PR=pr, top1_frac=top1_frac, rmt_r=rmt_r, chi_sg=chi_sg, hfc=hfc,
                r_exc=r_exc_val,
                cos_cs=cos_cs, poly_frac=poly_frac,
                s_het_logit=s_het_frac_logit, hs_het_repr=hs_het_frac_repr,
                dead_frac=dead_frac, channel_flip_frac=channel_flip_frac,
                core_contam_ratio=core_contam_ratio, short_purity_ratio=short_purity_ratio,
                cos_hz_mushort=cos_hz_mushort,
                interventions=interventions,
            )
            rows.append(rec)
            print(
                f"[s{seed} {fam:5s} {arm:7s} t={step}] "
                f"src={src_acc*100:5.1f}(conf={src_conflict_acc*100:5.1f}) "
                f"OOD={ood_norm*100:5.1f} Core={core_acc*100:5.1f} Flip={flip_rate*100:5.1f} | "
                f"PR={pr:4.2f} cos_cs={cos_cs:.3f} s_het={s_het_frac_logit:.3f} "
                f"contam={core_contam_ratio:.3f} cosHZ={cos_hz_mushort:.3f} | "
                f"Orth={interventions['orthproj'][0]*100:5.1f}(c={interventions['orthproj'][1]*100:4.1f}) "
                f"L1e-4={interventions['leace_0.0001'][0]*100:5.1f} "
                f"L1e-2={interventions['leace_0.01'][0]*100:5.1f}(c={interventions['leace_0.01'][1]*100:4.1f},f={interventions['leace_0.01'][2]*100:4.1f}) "
                f"OracL={interventions['oracle_digit_leace'][0]*100:5.1f}(c={interventions['oracle_digit_leace'][1]*100:4.1f},f={interventions['oracle_digit_leace'][2]*100:4.1f})",
                flush=True,
            )

    out_path = Path(__file__).resolve().parent / "resnet18_cifarmnist_audit.json"
    out_path.write_text(json.dumps(rows, indent=2))
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
