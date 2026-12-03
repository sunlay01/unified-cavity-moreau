# Literature Map & Novelty Audit: Two-Prototype ReLU + V-REx Dual + 2D Cavity Moreau

## 1. Collision Verdict
- **full_collision**: `false`
- **Assessment**: Individual building blocks exist across convex ReLU duality, DRO/V-REx duality, CGMT/Moreau asymptotics, and benign overfitting, but **no prior work unifies them into a zero-free-parameter, ReLU-gated 2D cavity saddle-point theory for V-REx OOD phase transitions and train-vs-cavity LEACE erasure**.

## 2. Reusable Prior-Art Lemmas (Weaponry — Do Not Re-prove)
1. **Weight-Decay ReLU Prototype Collapse**: Under explicit $L_2$ weight decay, two-layer ReLU global minima / late-stage dynamics condense onto sparse directional prototypes (Savarese et al., 2019; Pilanci & Ergen, 2020; Parhi & Nowak, 2021; Lázic et al., 2026 arXiv:2610.04533). For fixed-sign readouts $\pm 1$, this justifies reducing $m$ neurons to $(w_+, w_-)$ up to symmetry verification under V-REx.
2. **V-REx Legendre-Fenchel Dual**: Krueger et al. (2021) V-REx penalty $\bar{R} + \lambda \mathrm{Var}_e(R_e)$ has a standard $\chi^2$-DRO convex conjugate dual $\sup_q \sum_e q_e R_e - \psi_\lambda^*(q)$, converting coupled environment risks into a linear environment-reweighted loss in the inner problem.
3. **CGMT / Replica + Moreau Proximal Operators**: Thrampoulidis et al. (2015, 2018) and Loureiro et al. (2021) reduce high-dimensional proportional-limit M-estimators and two-layer models to scalar/vector Moreau proximal fixed-point equations; Marchenko-Pastur / Bai-Yin laws govern Wishart resolvents.
4. **Signal-Noise Decomposition & Benign Overfitting**: Cao et al. (NeurIPS 2022) and Kou et al. (ICML 2023) establish ID benign overfitting via $w_i = m_{i,c}v_c + m_{i,s}v_s + \sum_a c_{i,a}\xi_a$ in 2-layer ReLU CNNs.
5. **LEACE Linear Concept Erasure**: Belrose et al. (NeurIPS 2023) gives the closed-form optimal oblique projection setting $\mathrm{Cov}(X', Z) = 0$.

## 3. Exact Assumptions of Closest Prior Work & Where They Leave Gaps
- **FeAT (Chen et al., NeurIPS 2023)**: Uses linear activation $\psi(x)=x$ (collapsing kernels into 1 vector), forces vanishing noise $\sigma_p \to 0$ (erasing the Onsager memorization term), and analyzes only 1-step dynamics ($t_1 \to t_1+1$). It therefore predicts IRMv1/V-REx succeeds once core features emerge—directly falsified in `input_bundle` when $\kappa_\xi > 0$.
- **High-Dim Spurious / Group-DRO CGMT (e.g., imbalanced CGMT / ridge spurious regression, 2024–2025)**: Handles linear/random-feature or fixed-feature ridge/classification, not feature-learning two-layer ReLU condensation with nonlinear gating $g_i(X)$ under V-REx.
- **LEACE Literature (Belrose et al., 2023)**: Notes finite-sample overfitting and nonlinear probes generally, but lacks an exact high-dimensional Onsager reaction mechanism explaining why memorized training covariances reverse-contaminate linear erasure while unmemorized cavity sets recover it.

## 4. Bugs & Heuristic Jumps Identified in `input_bundle/`
In [verify_step1b_exact_crossover.py](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/ood_discover_run/input_bundle/verify_step1b_exact_crossover.py) and [submission_under_audit.md](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/ood_discover_run/input_bundle/submission_under_audit.md):
1. **Clamped MP heuristic**: `mp_factor = max(0.05, 1.0 - n / d_xi)` is an ad-hoc linear Wishart patch (breaking when $d_\xi \le n$ or finite width $m$), whereas true ReLU capacity transition occurs near $\alpha_{\mathrm{cap}} = m d_\xi / n \approx 1/2$ (`verify_step1`).
2. **Constant `0.5` gate approximation**: `kc2 = 0.5*gamma_c^2`, `ks2 = 0.5*gamma_s^2`, `kappa_eff = 0.5*...` freezes the ReLU activation probability at $1/2$, ignoring gate alignment with $(w_+, w_-)$ and causing the $\kappa_\xi=0.08$ mismatch (`84.3%` theory vs `50.8%` empirical OOD; `us/uc` `0.45` vs `1.38`).
3. **Unstructured per-cell $\nu_0..\nu_3$**: Treats Onsager fields as free variational scalars without deriving them from a 2D Moreau proximal operator of the ReLU-gated loss on $(w_+, w_-)$.

## 5. True Novel Gap (Target for Zero-Free-Parameter Derivation)
Derive and verify **exact proportional-limit saddle-point equations** coupling:
1. $L_2$-induced **two-prototype condensation** $(w_+, w_-)$ with exact self-consistent ReLU gating (no `0.5` freeze);
2. **V-REx Legendre dual** weights $q_e(\lambda)$ inside the outer variational min-max;
3. **2D cavity Moreau proximal operator** for $(\text{ReLU}(z_+), \text{ReLU}(z_-))$ yielding exact Onsager fields, $\kappa_\xi$ phase transition (MLP under-memorized $\leftrightarrow$ CNN interpolation-blinding), and **memorized-train vs unmemorized-cavity LEACE** covariance distortion laws with zero fitted parameters.
