# Mathematical audit

Let S_delta = E[y x^T + x y^T], N_delta = E[x x^T + y y^T],
Q_delta = (N_delta + lambda_delta I)^(-1), and P_delta = S_delta Q_delta.
All moments here are **uncentered second moments**, as in the proposal.
The direct energy is the weighted sum of

    E_delta = -1/2 tr(S_delta Q_delta) + lambda_delta/2 tr(N_delta).

Since dQ = -Q dN Q and S,N,Q are symmetric,

    dE_delta = -1/2 tr(Q dS)
             +1/2 tr(Q S Q dN) + lambda_delta/2 tr(dN).

Holding Q and Q S Q fixed at the current exact moments therefore gives
the same first derivative through the auxiliary objective. This identity
does not equate the surrogate Hessian with the direct-energy Hessian.
EMA moments instead give a stochastic compositional approximation: their
gradient is not generally the gradient of the current batch's direct energy.
The first training batch initializes moments exactly; subsequent updates use
eta(t)=0.05+(0.5-0.05)(1+cos(pi*t/total_steps))/2.

## Independent-mode control

For an absent independent scalar mode of variance v and lag correlation
rho_delta entering an unused latent coordinate with amplitude epsilon,

    E_delta(epsilon) = -rho_delta*v*epsilon^2/(2*v*epsilon^2+lambda_delta)
                      +lambda_delta*v*epsilon^2.

Its second derivative at zero is

    h = 2*v*sum_delta gamma_delta*(lambda_delta-rho_delta/lambda_delta).

For an independent stationary AR(1) mode, rho_delta=phi^delta. Negative h
is a missing-mode descent direction under these assumptions. Correlation
is signed for a shared temporal encoder; an oscillatory mode instead has
rho_delta=cos(omega*delta), which need not favor large horizons.

For overlapping/occupied latent coordinates the inverse couples modes;
the scalar expression does not establish the full landscape. Contact
dynamics couple arm and object, so this calculation is a control, not a
proof for the contact benchmark. Repeated spectra and the shared-encoder
restriction also need their own treatment.

## Joint objective

For prediction + alpha*E + lambda_v*SVReg, curvature contributions add
at a common stationary point. A negative PEIRA contribution alone does
not establish negative curvature of the joint objective. Verify gradients
of **all trainable parameters** before calling a candidate an equilibrium;
then a negative encoder object-subspace restriction implies a negative
direction of the full Hessian. Compute the joint loss using the direct
energy, never an EMA surrogate. Freeze random SVReg directions while
differentiating and report the standard-deviation epsilon and active hinges.
SG updates are a vector field, not in general gradients of a single fixed
scalar objective; report SG recovery/growth rather than an SG saddle theorem.

Numerical curvature and finite perturbations are evidence for the measured
configuration. They are not a proof for nonlinear visual encoders or EMA
training. A failure to reproduce lock-in or a positive Hessian is a result
to report, not a reason to discard a seed.

## Sources

- PEIRA v2: https://arxiv.org/html/2605.17671v2 (Sections 4–5, Appendix B.6).
- Content–geometry tradeoff: https://arxiv.org/html/2611.35007v1
  (Section 3, Appendix A.5 and B).
- User proposal: /Users/christianlin/Desktop/MH-PEIRA-SVReg/proposal.md.
