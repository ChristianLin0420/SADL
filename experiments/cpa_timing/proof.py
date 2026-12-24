"""Assemble the timing proofs from the frozen design with explicit boundary cases."""

from pathlib import Path

D = Path("docs/mh_peira/conditional/timing")
tex = (D / "plan.tex").read_text()
p = (
    tex[: tex.index(r"\sub{Proposed")]
    .replace("PUSHT TIMING PLAN", "PUSHT TIMING PROOFS")
    .replace("Design only", "Theory and validation")
    .replace("GPU 0 only", "Analytical appendix")
)
p += r"""
\sub{When can earlier conditioning help?}
The research question is whether a previously dominant signal displaces object information that matters for action selection. A conditional intervention can reduce this competition. The timing theorem requires a signed drive in the direction of the missing factor and a reinforcing drift. A third assumption connects the resulting representation to decisions. We separate these assumptions because better downstream performance alone cannot identify the mechanism.

\includegraphics[width=\linewidth]{timing.pdf}

\sub{Analytical checks}
This figure plots controlled differential equations. The conditioning windows have equal length six, and the final four time units use zero external drive. The rows below give final object shares. Values are theoretical examples, never visual measurements.

\begin{center}
\begin{tabular}{lrrr}\toprule
Dynamics & Early & Late & No pulse\\\midrule
Reinforcing & .81523 & .07778 & .02367\\
State independent & .59146 & .59146 & .41338\\
Corrective & .51335 & .54889 & .49506\\\bottomrule
\end{tabular}
\end{center}
The automatic derivative check over 201 angles for each of three mask settings had maximum absolute error $1.95\times10^{-16}$ or less. All 500 discrete checks agreed with the expected order. Gaussian sign errors for object shares .1, .5 and .9 were .3983, .2509 and .1041 in 200,000 simulated draws. Equations and reproducible tests accompany the visual study.
"""
p += tex[tex.index(r"\hd{1 ") : tex.index(r"\hd{4 ")]
p += r"""
\hd{4 \quad Boundary cases and visual interpretation}
\sub{A feasible history model}
Let standardized prior variables $H_f,H_o$ have mutually independent coordinates. Choose $F=\beta_f H_f+\sqrt{1-\beta_f^2}\eta_f$ and $O=\beta_o H_o+\sqrt{1-\beta_o^2}\eta_o$ with independent standard Gaussian innovations. Use fresh action and transition noises independent of these variables. Then $\mathrm{Cov}(H_i,i')=\rho_i\beta_i$ for $i\in\{F,O\}$ with corresponding subscripts. A diagonal history contraction with entries $m_i\in[0,1]$ removes $r_i=m_i\rho_i\beta_i^2$ and no cross terms, by multiplying the two covariances. Thus the diagonal case has realizable moments. Off-diagonal components in actual histories can violate it.

\sub{Derivative, stability and degeneracies}
Differentiating the profiled risk gives $L_x=2d\rho(x)-a+c(d-r_f+r_o)$, and $L_{xx}=-2d^2$. Because $(dx/d\theta)^2=4x(1-x)$ the logit formula holds for every interior point. At $\theta=0$, $L_{\theta\theta}=2L_x(0)$. A positive $b(-\infty)+u$ gives negative curvature there, even though the gradient at exactly zero vanishes. An interior critical point under constant drive with $d\ne0$ is unstable by the strictly positive logit derivative. When $d=0$, the drift equals $4a$, so integration gives $q(T)=q(0)+4aT+\int_0^T u(t)dt$. The same effective integral then yields identical endpoints. In the scalar example turning alignment off also changes the shared drift by replacing $c$ with zero. A common Lipschitz scalar tail preserves order by uniqueness. A previous separating threshold need not remain the threshold in that tail.

\sub{When realized conditioning differs}
Writing $K(s)=\exp(\int_s^T a(r)dr)$, the exact identity with unequal budget and model error is
\[
 w(T)=D(T)+\int_0^T a(s)K(s)D(s)ds+\int_0^T K(s)(e_E-e_L)(s)ds.
\]
It follows by applying the integrating factor to $w$ and using $K'=-aK$. Hence weak early drive can lose even under reinforcement. The post-clipping gradient distance is unsigned. The contrast computed in the evolving visual basis is signed but does not measure the true drive. Neither validates a bound on the error integral.

\sub{Scope of the decision statement}
For a finite action bank, take an optimal late policy, simulate its signal from the early channel, and use that policy. If this joint law is within $\varepsilon$ in total variation, its expected reward is at least $V_L^*-\varepsilon$ by integrating reward level sets. Thus $V_E^{\rm fit}\ge V_E^*-\delta_E\ge V_L^{\rm fit}-\varepsilon-\delta_E$. The visual study does not know either approximation constant. It tests the downstream prediction empirically with a fixed fitting procedure and a separate frozen-weight comparison.
\end{document}
"""
(D / "proofs.tex").write_text(p)
