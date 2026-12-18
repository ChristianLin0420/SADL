## 1. Why the incumbent persists

A robot arm moves after nearly every command. An object may move only on contact. A predictor can exploit the first signal and leave no usable coordinates for the second. We ask whether a change in the learning objective can recover the missing information and still support action. High rank alone cannot answer this question.

For $n$ adjacent pairs let $X,Y$ contain the two views of the shared encoder. The rows of $H$ contain ten commands ending immediately **before** each source frame. Put $P=HH^+$ and $R=I-P$ for CPA. Ordinary one-step alignment (H1) uses $R=I$. Define

$$
S_R=(X^\top RY+Y^\top RX)/n,\quad
N=(X^\top X+Y^\top Y)/n,\quad Q=(N+\lambda I)^{-1}.
$$

The training objective is full-code action-conditioned prediction error plus a sliced variance penalty plus $\alpha E_R$, where

$$
E_R=-\tfrac12\operatorname{tr}(S_RQ)+\tfrac{\lambda}{2}\operatorname{tr}N.
$$

Averaging squared shortfalls of standard deviation below one over random directions discourages collapse. Prediction receives the current command. Both time views receive gradients. Conditioning changes only the cross moment. In particular $E_R-E_I=\operatorname{tr}(X^\top P Y Q)/n$ has either sign. This asymmetry can remove a reward that maintains an action-responsive incumbent.

**Derivative.** From $dQ=-Q(dN)Q$, the exact derivative is

$$
dE_R=-\tfrac12\langle Q,dS_R\rangle+
\tfrac12\langle Q S_R Q+\lambda I,dN\rangle .
$$

A surrogate using these two frozen coefficients matches first derivatives at the current exact moments. Its Hessian omits coefficient derivatives. Training uses moving averages, so even the first derivative is approximate after initialization. The stationarity statements below concern direct population or fixed-sample energy.

**Connection to the earlier study.** We use the trace form from [PEIRA](https://arxiv.org/abs/2605.17671), the content-versus-geometry question and sliced regularization from the [synthetic content study](https://arxiv.org/abs/2611.35007), and the action-conditioned prediction setting of [SADL](https://arxiv.org/abs/2611.21596). The contact model, projector, constraints and analysis here have separate assumptions. Historical PushT and Cube measurements contain no tests of this checked learner.

\newpage

## 2. When a change in alignment destabilizes the arm

Let independent centered stationary unit-variance modes obey
$$
u'=pu+\beta a+\eta,\qquad o'=qo+\xi .
$$
Commands are independent, centered and standardized. Independent white innovations have variances $1-p^2-\beta^2>0$ and $1-q^2>0$. Write $z=s(\cos\theta\,u+\sin\theta\,o)$ with $s>0$ and $v=\sin^2\theta$. Predict $z'$ by $bz+da$. For a history of length $h$, the lagged command coefficients in $u,u'$ are $\beta p^j,\beta p^{j+1}$ for $j=0,\ldots,h-1$. Thus the residual lag cross moments are
$$
r_u=p(1-\beta^2\textstyle\sum_{j=0}^{h-1}p^{2j}),\qquad r_o=q .
$$

**Proposition 1.** At a pure-arm interior radial minimum $0<s_*<1$ with positive radial curvature, the full objective has a stationary point at $(s_*,0,p,s_*\beta)$. Its angular curvature is
$$
2s_*^2D(s_*),\quad
D(s)=\beta^2-2p(q-p)-\alpha(r_o-r_u)/(2s^2+\lambda).
$$
A negative sign gives a strict saddle. A positive sign gives a strict local minimum in this parameterization.

**Proof.** The least-squares coefficients are $b=p+(q-p)v$ and $d=s\beta\cos\theta$. After profiling, the objective with variance coefficient $\gamma$ becomes
$$
F=s^2[1-(p+(q-p)v)^2-\beta^2(1-v)]
+\gamma(1-s)_+^2+\alpha s^2\left(\lambda-\frac{r_u+(r_o-r_u)v}{2s^2+\lambda}\right).
$$
The first angular derivative vanishes at zero and the second equals twice the derivative in $v$ there. The mixed radial-angular term vanishes. The predictor block is positive definite, so the Schur complement gives the classification. A zero sign needs higher-order analysis.

**Cost of escape.** The minimum mean squared error for reconstructing $u$ from $z$ equals $v$. At fixed scale the loss change is $s^2[vD(s)-(q-p)^2v^2]$. On $[0,\epsilon]$ a minimum occurs at an endpoint. For $D<0$, the learner prefers the full budget. The new object share then equals the arm share surrendered. Instability alone cannot imply improved allocation efficiency. At equality of the endpoint losses both are minimizers. For zero budget the pure rotation is excluded.

This calculation allows no inference of a saddle for the nonlinear contact predictor. In particular, persistence and sparse interaction can correlate the two modes.

\newpage

## 3. How much useful capacity is available?

Let $F$ be the centered observations, $T$ the four centered physical targets scaled to unit column norm, arm first. For any matrix $G$ let $P_G$ project onto its column space. Let $A,O$ be the mean of the two coordinate readout scores for each group.

**Proposition 2.** For affine encoders of width $k$ and affine probes, for every $t\ge0$ and $D_t=\mathrm{diag}(\sqrt t,\sqrt t,1,1)$,
$$
tA+O\le B_F(t)=\tfrac12\sum_{j=1}^{\min(k,4)}
\lambda_j(D_tT^\top P_F T D_t).
$$
For a required teacher span $U\subseteq\mathrm{col}(F)$ of rank $r\le k$, replace the right side by
$$
\tfrac12\|P_U T D_t\|_F^2+
\tfrac12\sum_{j=1}^{\min(k-r,4)}
\lambda_j(D_tT^\top(P_F-P_U)T D_t).
$$

**Proof.** Centering removes the intercept. Optimal same-sample linear prediction projects each target into the code span. Any other affine decoder has at least its residual sum of squares. The sum of explained squares in the best $k$ dimensions equals the sum of leading squared singular values of $P_FTD_t$. Requiring $U$ splits off its fixed contribution. The remaining orthogonal projector has at most $k-r$ dimensions inside the range of $P_F-P_U$. The same argument applies, and choosing the leading left singular vectors attains the bound for a label-informed same-sample encoder. This construction supplies a ceiling only.

**A diagnostic for reallocation.** At common weight $t$ define $s_t=B_F(t)-tA-O$. Paired on identical episodes,
$$
\Delta O=-t\Delta A-\Delta s_t.
$$
At equal arm retention, a positive object gain requires smaller slack. A gain bought by moving along a frontier can leave slack unchanged. Minimizing over a 4,001-point grid from zero to four gives a valid, potentially loose upper bound at an observed arm score. Per-seed minima need not share the same slope. We therefore evaluate frozen policies at a common validation floor separately.

The pilot had H1 object .3445. The mean exact-anchor object ceiling was .6041. At mean H1 arm minus .05 the unrestricted object ceiling was .7108. Both estimates depend on twelve validation episodes. Fit-on-evaluation labels and favorable arbitrary rotations make them optimistic. The nontrivial headroom justified testing the solver.

\newpage

## 4. What the remaining coordinate can learn

On training data let $F_0,F_1$ be the raw adjacent observation matrices and define $S_R,N$ as in Section 1 in observation space. Suppose $N\succ0$. Let $W_0$ be the teacher encoder, $B$ the selected canonical coefficient matrix, $M=W_0B$ and $J=I-BB^+$. The two fixed projectors act on different spaces,
$$
D=I-M(M^\top NM)^+M^\top N,\qquad
W_{\rm exact}=W_0+(W-W_0)J.
$$
$W_{\rm exact}B=M$, so the selected scores are present for every observation. $DWJ$ forms the residual alignment map. Left multiplication removes the least-squares regression on the teacher using the pooled uncentered second moment of eligible source and future observations. Right multiplication confines alignment to the remaining latent directions. For exact protection $DW_{\rm exact}J=DWJ$. For checked residual training we align $DWJ$ and guard $W$ directly. Neither uses extra inference coordinates. Prediction and SVReg see the full code throughout.

**Proposition 3.** For one remaining scalar direction $w$ with $M^\top Nw=0$ and $w^\top Nw=1$, alignment energy equals $\lambda/2-\rho/[2(1+\lambda)]$, where $\rho=w^\top S_Rw$. Let $N=LL^\top$, and $Q_0$ have orthonormal columns spanning $\ker(M^\top L)$. The maximal $\rho$ is the top eigenvalue of
$$
G=Q_0^\top L^{-1} S_R L^{-\top} Q_0.
$$
If $g=\lambda_1(G)-\lambda_2(G)>0$, the squared sine of the whitened angle to the leading line is at most $(\lambda_1-\rho)/g$.

**Proof.** Substitute $w=L^{-\top}Q_0b$ with $\|b\|=1$ and expand in an eigenbasis. Every coefficient outside the leading line costs at least $g$ per unit squared mass. In a tie use distance to the entire leading eigenspace and its next distinct gap. With a completely flat spectrum there is no directional preference. A slow background can attain the top value.

**Combined stationarity.** At fixed unit norm let $J_0$ denote prediction and variance terms. Stationarity requires
$$
(I-bb^\top)\left[\nabla_b J_0-\alpha Gb/(1+\lambda)\right]=0 .
$$
A leading eigenvector solves this only if its tangential task gradient vanishes. Learned scale, the constraints and moving averages further change the dynamics. Logged Rayleigh scores normalize the learned residual after training. For multiple residual directions they are variance-weighted averages. Rank zero gives no residual evidence.

\newpage

## 5. What a checked update guarantees

At the shared checkpoint, whiten teacher features and preceding commands on 16 training episodes. Compute the singular vectors of the whitened cross-covariance. Keep a signed canonical correlation on the other 16 only when it exceeds .10 and all 15 nonzero episode shifts. This selects reproducible action-responsive features. It cannot identify causal arm coordinates by itself.

For each orientation of two additional 32-episode folds fit the student-to-teacher ridge decoder on one, including its intercept, and score it on the other. Let $C_f,C_s$ be observation second moments about the **fit** mean. With $\delta=10^{-5}$ define
$$
L_f=(W^\top C_f W+\delta I)^{-1}W^\top C_f M,\quad
R_f=M-WL_f,\quad e_f=\lambda_{\max}(R_f^\top C_sR_f).
$$

**Algorithm.** Stage the Adam increment $d$ without changing its state. For each fold take a leading residual eigenvector $v$ and differentiate $v^\top R_f^\top C_sR_fv$ through the decoder, holding $v$ fixed. For gradient $g_f$ subtract
$$
g_f\,[\langle g_f,d\rangle+e_f-.98\tau]_+/
\max(\|g_f\|^2,10^{-20})
$$
from the encoder increment. Sweep both folds twice. At ties this uses one valid subgradient per fold. It can miss an outward direction. Recompute **both true spectral errors** for the proposed encoder, halving the entire model step up to twelve times. Commit only if both errors are at most $\tau$. Otherwise retain parameters, Adam moments, per-replica Adam clock and EMA values. The batch schedule advances on attempts. A rejection fraction of .05 or more is a stall.

**Proposition 4.** Starting at a checked feasible point, every stored iterate satisfies the two training inequalities to evaluation precision. Either both checks succeeded, or the previous feasible iterate was retained. Induction proves the claim regardless of linearization error. There is no descent, convergence or unseen-sample guarantee.

For the same decoder and intercept, the change to a new sample is bounded by $\|R_f\|_{\rm op}^2\|C_{\rm new}-C_s\|_{\rm op}$ by the Rayleigh quotient. If a teacher decoder $B_a$ has normalized error $d_a$ on $m$ standardized arm targets there, the composed decoder has $R^2\ge1-(\sqrt{d_a}+\sqrt{e_{\rm new}/m}\|B_a\|_F)^2$ by the triangle inequality. Weak teacher scores can still lose physical content.
