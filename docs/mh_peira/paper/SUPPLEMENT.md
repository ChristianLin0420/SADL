---
title: "Supplement · When Does Readable Object State Improve Control?"
geometry: margin=0.9in
fontsize: 10pt
colorlinks: true
---

## A. Derivations and assumptions

The [objective audit](../correspondence/THEORY.md) provides the detailed calculations and numerical checks. This appendix states the claims with the scope used in the paper.

### A.1 Exact gradient and moving moments

For $S=\mathbb{E}(xy^\top+yx^\top)$, $N=\mathbb{E}(xx^\top+yy^\top)$ and $Q=(N+\lambda I)^{-1}$, the derivative of the alignment energy is

$$
\mathrm{d}E=-\tfrac12\operatorname{tr}(Q\,\mathrm{d}S)
+\tfrac12\operatorname{tr}((QSQ+\lambda I)\,\mathrm{d}N).
$$

Use $\mathrm{d}Q=-Q(\mathrm{d}N)Q$ and trace cyclicity. For $n$ equally weighted pairs the derivative for a source is $((QSQ+\lambda I)x_i-Qy_i)/n$. Swap $x,y$ for a future. Reuse of a frame sums all contributions. A surrogate that fixes $Q$ and $QSQ$ at the exact moments matches the first derivative. The true Hessian includes derivatives of $Q$ and $QSQ$.

With moving moments $\bar S,\bar N$, source gradient error multiplied by $n$ is $(\bar Q\bar S\bar Q-QSQ)x_i-(\bar Q-Q)y_i$. The resolvent identity and $\|Q\|,\|\bar Q\|\le 1/\lambda$ give
$$
\|\bar Q-Q\|\le\|\bar N-N\|/\lambda^2,\qquad
\|\bar Q\bar S\bar Q-QSQ\|
\le\|\bar S-S\|/\lambda^2+2\|S\|\|\bar N-N\|/\lambda^3.
$$
The moment discrepancy itself depends on the training path.

### A.2 Missing-direction curvature

For a realizable independent centered mode of variance $v>0$ and lag correlation $\rho_h$, the added blocks of $S$ and $N$ are $2\rho_hv\epsilon^2$ and $2v\epsilon^2$. The cross blocks vanish at the considered lags. Substitution gives
$$
\Delta E(\epsilon)=\sum_h w_h\left[
 \lambda_h v\epsilon^2-
 \frac{\rho_h v\epsilon^2}{\lambda_h+2v\epsilon^2}
\right],
 \qquad
\Delta E''(0)=2v\sum_h w_h(\lambda_h-\rho_h/\lambda_h).
$$
For a lag-one positive AR mode with correlation $\phi$ and common ridge, later correlations $\phi^h$ are smaller. Adding later lags with positive weights weakens this independent-mode local curvature. For a rotating signal the signed correlations are $\cos(h\omega)$, so adding lags can change the sign.

The joint curvature along the realizable parameter path adds the prediction and variance penalty curvatures. A strictly negative joint curvature establishes a negative Hessian direction at a fully stationary, smooth point with a nonzero parameter tangent. Exact moments and a verified full gradient are required for this argument. The [contact stationarity runs](../rescue_evidence/RESULTS.md) found zero verified object-deficient stationary points of the combined objective.

### A.3 Future pairing and common phase

With future rows permuted by a bijection $\pi$, $N_\pi=N$, and
$$
E_\pi-E=\frac{1}{2n}\sum_i\big(
   \|x_i-y_{\pi(i)}\|_Q^2-\|x_i-y_i\|_Q^2\big).
$$
Expand squared norms. The marginal quadratic terms cancel because the two target multisets agree. In a time bin, write $x_i=\mu_x+\tilde x_i$ and $y_i=\mu_y+\tilde y_i$. The mean–residual products sum to zero for both assignments. The energy difference depends on residual products, and the mean–mean cross-term is preserved. A finite, episode-excluding shuffle can retain residual dependence. The actual training paths may subsequently change both moments.

To construct the same-time matching, let the largest episode contribute $m$ out of $n$ rows in a bin. A different-episode bijection retains at most $\min(n,2(n-m))$ rows because each retained row from the largest episode requires a partner outside it. Drop $\max(0,2m-n)$ rows from that episode. Group identical episodes contiguously and rotate by $\lfloor n'/2\rfloor$ on the remaining $n'$ rows. Each group fits within $\lfloor n'/2\rfloor$, so a retained index maps to a different group. The construction attains the bound. [Support and motion diagnostics](../correspondence/EVIDENCE.md).

### A.4 Content, geometry and control

Take the embedding $(e_o,Me_a)$ for object and arm error relative to the goal, with $M>1$. Two endpoints give errors $(0,1)$ and $(1,0)$. Both coordinates are exactly readable, yet squared latent cost $M^2$ versus $1$ favors the endpoint with larger object error. This counterexample uses exact prediction.

For the finite-bank regret inequality, take $a^*=\arg\min_{a\in A}J(a)$. With $U=b+cJ+d$ and $\epsilon=U(\hat a)-\min_{a\in A}U(a)$,
$$
c[J(\hat a)-J(a^*)]=U(\hat a)-U(a^*)+d(a^*)-d(\hat a)
\le \epsilon+\max_A d-\min_A d.
$$
The principle applies to fully executed open-loop commands at the given start. The closed-loop experiment replans and uses actual first-hit outcomes.

### A.5 Lower-target harm

For the paired protocol, define $H=1$ if any of the 36 fixed checkpoints has standard success and matched-policy failure on a sampled lower goal. Within this suite each checkpoint's decrement is bounded below by $-H$. Under independent Bernoulli goal draws, a one-sided Clopper–Pearson upper bound on $\Pr(H=1)$ therefore bounds the mean loss on this suite and under this execution protocol. It counts goals once and conditions on the evaluated checkpoints. A crossed bootstrap also summarizes variability over the observed goal and training-seed levels. A zero-width interval when all observed paired outcomes agree reflects the empirical resampling support. [Independent replay design](FALLBACK_PROTOCOL.md).

## B. Intervention and comparison index

| Study | Analysis unit and outcome | Record |
|---|---|---|
| Original synthetic grid | 400 training runs, object and arm readout, geometry and frequency | [Gates 0–1](../RESULTS.md) |
| Final post-loss rescue | 68 of 400 validation-selected donors, with matched optimizer states | [Results](../final_gate_evidence/RESULTS.md) |
| Final PushT evaluation | Ten training seeds, threshold events, controlled displacement and crossed CEM | [Results](../gate2a4/RESULTS.md) |
| Cube visual acquisition | 12 seed families, early and late H1, Slow SVReg and controlled pixel routes | [Results](../cube/RESULTS.md) |
| Same-time shuffle | Matched supports and all 12 parents, residual height, geometry, and planning | [Evidence and failures](../correspondence/EVIDENCE.md) |
| Cube fixed ranking | 16 held-out lift and 16 lower goals, common action banks and score comparison | [Results](../action_ranking/RESULTS.md) |
| Cube lift confirmation | 12 families × 320 distinct goals across three architecture-matched conditions | [Results](../cube_lift/RESULTS.md) |
| Fallback replication | 160 existing lower goals × 36 checkpoints, independent execution | [Results](FALLBACK_RESULTS.md) |

![Alternatives to the original planner](../correspondence/figures/04_planning.png)

*Figure S1. The earlier retrieval-mean and narrowed-scale intervention hurt movement success. This evaluation has its own model and search comparisons and uses fewer goals and a larger CEM budget.*

![Examples of successful and unsuccessful simulated lifts](../cube_lift/figures/test_03_examples.png)

*Figure S2. Detailed first-solve physical examples selected from the fixed audit. Separate lines show cube trajectories under stored commands rather than interpolating the learned latent state.*

## C. Reproduction and numerics

Reproduce the earlier experiments using the [correspondence instructions](../correspondence/REPRODUCE.md), [ranking instructions](../action_ranking/REPRODUCE.md) and [lift protocol and commands](../cube_lift/REPRODUCE.md). Use the same checkpoints, dataset, library, router weights and packages for the independent replay. The launch used four nonoverlapping worker shards by seed modulo four, all on physical GPU 0. The traces use one additional process in the same isolated environment. The verification controls run the same solver with an observer that records ordered hashes.

```bash
source /root/envs/mh_peira_svreg/bin/activate
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/src:$PWD" INTACT_SKIP_UNUSED_PATCH_MEAN=1
for remainder in 0 1 2 3; do
    keys=()
    for seed in {4300..4311}; do
        if ((seed % 4 == remainder)); then
            keys+=("${seed}_A" "${seed}_L" "${seed}_C")
        fi
    done
    python -m experiments.cube_lift.fallback_audit --keys "${keys[@]}"
done
python -m experiments.cube_lift.fallback_audit --trace
python -m experiments.cube_lift.fallback_audit --trace-mixed
python -m experiments.cube_lift.analyze_fallback
python -m experiments.cube_lift.paper_figures \
    --audit runs/cube_lift/paper_fallback/independent_summary.json
```

The per-trial and comparison files record raw SHA-256 hashes and numerical outcomes. Original and fresh executions use the same scoring budget per solve. The CUDA and EGL assignments are checked separately. GPU 0 is an NVIDIA L20Y with CUDA 12.4, driver 550.127.08, PyTorch 2.6.0+cu124 and MuJoCo 3.8.1. Large execution arrays remain under `runs/cube_lift/paper_fallback` on the study server. The paper archive includes task-level comparison records, checksums and numerical controls. Render the manuscripts from this directory with Pandoc and XeLaTeX.
