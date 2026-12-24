# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## PushT frozen-host decision

**Stop this version before Cube.** The pre-projector extension lost four successes and rescued none on 60 held-out natural starts. Code-only conditioning achieved the same aggregate score. The most useful positive finding is narrower. Replacing the forecast with the measured future code improved the observed choice on five failures at the cost of one success. That substitution requires simulator access. No deployable improvement or natural lock-in reversal was demonstrated.

[Original plan](PLAN.md) · [Implementation and reproduction](../../../../../experiments/cpa_choice/README.md) · [Earlier native baseline comparison](../RESULTS.md) · [Prior work](../CONTROL_PRIOR_ART.md)

## 1. Test the representation claim

We evaluated all three previously trained INTACT + SADL hosts at 0, 2, 5, 10, 20, 40, 60, 80 and 100% of training. Each linear probe used 934 fitting and 935 evaluation episodes with one common sampled window per episode. The block target combines translation and sine/cosine angle. The nuisance baseline includes pusher, phase and prior commands. Pusher readout reverses the factors. Scores are fractional held-out squared-error reductions relative to these nuisance regressions. Each checkpoint gets its own readout.

![Checkpoint readouts](run/latent.png)

The planning code crossed .50 block R² and stayed there in all three fits. None lost .15 after acquisition. The apparent disadvantage is across layers. Final block readout averaged .722 from normalized CLS, .605 from the planning code, .593 with teacher forcing and .551 after five free prediction blocks. Pusher readout after five blocks was .959. A random-feature probe gave mean block R² .563 on the code. Shuffling samples gave −.093. No inference about mutual information follows from these particular probes. The absence of sustained loss closed the order-path replication and encoder-recovery claims.

![Layer detail](run/map.png)

The minimum angle between the two conditional linear readout subspaces in ridge-whitened planning coordinates was 52.1–56.9°. Mean canonical correlations on evaluation episodes were .826 for block and .988 for pusher. The four-dimensional block subspace captured 1.20% of observed whitened endpoint displacement energy versus 2.00% in a fixed random subspace of equal dimension. The two-dimensional pusher subspace captured 1.40% versus 1.01%. Swapping fitted block coordinates between paired starts changed 90.2% of menu choices, compared with 50.8% for random directions matched in whitened norm. Success was 39.6% versus 46.3%. Swapping pusher coordinates also lowered success, 39.8% versus 46.9%. These off-manifold sensitivities do not isolate causal necessity.

[Per-layer data](run/geometry.csv) · [Projection checks](run/projection.csv) · [Activation swaps](run/patch.csv)

## 2. Measure decision conflicts and coverage

The new panel contains 256 episodes sampled without replacement from the validation pool after removing earlier evaluation episodes, plus 256 generated twins. The validation pool also served for earlier probes. These are fresh planning starts in a development campaign. One host was assigned per root by ID modulo three. Each physical pair shares pusher, goal and proposal menu, with only initial block translation or orientation changed. At reset there is no prior action history. Each row has 16 distinct five-primitive commands drawn from the actual returned prefix, randomized elite samples and local perturbations. A paired menu includes both poses' returned prefixes. Masking menu order does not eliminate the information conveyed by the proposals.

The native horizon is five blocks of five primitives and the receding horizon is also five blocks. We replaced only primitives 1–5, retained the host's queued 6–25 and solved again at 25 with 300 candidates × 30 rounds and 30 elites. No actor warm start. Success is any hit in 50 primitives. The first score comparison to native get_cost on six worker starts passed at absolute .001 and relative .0001 tolerance. All saved final means reconstructed the returned plans. Mean elite cost fell from 210.82 to 9.38 to 4.12 at rounds 1, 15 and 30. Only menu candidates received physical labels. The initial host prefixes on roots 84, 160 and 435 exceeded the nominal unit box. They were preserved because native CEM is unclipped and the simulator accepts them. All three roots were in fitting.

| Quantity | Observed result |
|---|---:|
| Natural host with four-row continuation batches | 213/256 (83.20%) |
| Natural host with one-row continuation | 211/256 (82.42%) |
| Natural oracle with four-row continuations | 242/256 (94.53%) |
| Additional solvable host failures | 29/256 (11.33 pp) |
| Pairs with zero, one, two solvable poses | 15, 135, 106 |
| Pairs with two solvable poses and disjoint winners | 25/256 |
| Those still in conflict with one common queued tail | 8/25 |
| Pusher-only conflicts on a separate 64 matched interventions | 8/64 |

![Shared-queue example](run/twins.png)

All 12,288 branches use one fixed search draw per root and decision, coupled within each menu. We independently replayed 2,236 complete recorded action sequences with identical states and first hits. On conflicting pairs we replayed the other pose with one queue chosen by root ID, adding 400 branches. Six of the eight surviving conflicts were translations and two rotations. The common-queue replay was restricted to the original conflicts. Eight is a demonstrated count, not an estimate of all possible common-queue conflicts. The pusher manipulation used 1,024 more branches on the first 64 constructed roots. Its sampling rule differs from conflict selection. The counts do not establish block specificity.

For fixed binary outcomes with both rows solvable and no common winner, sharing a command costs at least ½ success averaged over the two poses. Every unit of shared probability mass pays at least this cost, giving the bound ½(1−TV). If all other commands are available outside this menu the bound need not apply. Search randomness was held fixed. There is no simultaneous probability certificate for fresh solver noise. The 29 observed natural rescues available to an oracle are conditional headroom, not a learned gain.

[Root inventory](run/roots.csv) · [Replay checks](run/checks.csv) · [CEM](run/cem.csv) · [Pusher controls](run/pusher.csv)

## 3. Identify the predictive error

![Action effects and forecast repairs](run/physical.png)

We fit a single physical decoder per checkpoint on the probe-fitting split. For each root, center the measured and decoded outcomes over the same 16 commands. Report one minus aggregate squared error divided by aggregate centered outcome energy. A zero predictor of action effects scores zero. Zero-energy cells are undefined. The figure averages three fit-specific estimates. The table pools squared errors and energies across roots.

| Natural action effect | 5 steps | 15 steps | 25 steps |
|---|---:|---:|---:|
| Pusher position | .924 | .902 | .870 |
| Block translation | .280 | .485 | .529 |
| Block orientation on unit circle | −1.048 | −.344 | −.081 |

On paired starts the five-step pose difference of the centered action effect scored −.209 for block translation and −1.881 for orientation. Past step five, pose-dependent queues confound this contrast. At five steps 48 natural menus had no recorded contact and zero translation-effect energy, yet the forecast produced 4.18 simulator units of mean centered translation error. On the other 208 menus translation R² was .342. These measurements combine model and decoder error.

On the 25 observed conflict pairs, changing the checkpoint while freezing the final host menu and outcomes raised top-choice success from 16% to 46%, peaking at 48% at 60% training. Final selections differed across poses on every pair. Responsiveness alone was insufficient. These are retrospective ranks under final-host continuation.

[Motion data](run/motion.csv) · [Contact strata](run/motion_contact.csv) · [Conflict history](run/history.csv)

## 4. Test the extra distance and its limits

We froze the hosts and fit 33 auxiliary predictors over three seeds. The group split uses floor(root ID / 6) modulo four equal to three for evaluation, leaving 196 natural and 190 paired training roots. Each predictor receives current code, goal code, original endpoint forecast and proposed commands. Two additional 64-dimensional slots encode the current and goal view from either the same code, normalized pre-projector CLS or block 6. A 256/192 hidden-width MLP predicts 32 train-whitened coordinates of the pre-projector endpoint. Each fit used 400 AdamW steps at .002 and 48 sampled pose rows with all commands. No privileged state enters the predictor. The auxiliary response, ordinal and margin losses are adaptations of same-state and ranking ideas. They are not full paper reproductions.

Let d be base endpoint cost divided by its training standard deviation. The extra cost is vᵀMv for forecast-minus-goal v. With forecast error e, define B = I + ρ mean(eeᵀ) and τ = .1ρ times mean host forecast error energy in standardized cost units. Choose ρ to give the error term trace 32. Then PSD M and tr(BM) ≤ τ imply mean eᵀMe ≤ τ/ρ by dropping the nonnegative trace of M. This limits a training average. Decisions can still change.

For every solvable mixed row we choose the original command if it succeeds, otherwise the first successful shuffled menu index. Compare that winner w with every loser b. Write c = d(b)−d(w), D = v_b v_bᵀ−v_w v_wᵀ. The best worst margin equals

    min over simplex p of pᵀc + τ max(0, λmax(R (Σ pᵢ Dᵢ) Rᵀ)),   R = chol(B)⁻¹.

Indeed, the minimum of a vector is its minimum simplex average. The metric trace ball and simplex are compact convex sets and the payoff is bilinear plus a linear term, so minimax interchanges their order. After the Cholesky change of coordinates the feasible trace is τ. A positive top eigenvalue receives all available trace and otherwise the zero matrix is optimal. Each feasible metric and simplex vector therefore bracket the optimum. This also proves the upper bound directly by weak duality. For truncation at rank r, each quadratic term changes by at most λᵣ₊₁ times the squared vector norm by the spectral theorem. Summing the two errors bounds margin change.

| Host | Code-only lower to upper | Pre-projector lower to upper | Pre-projector error share |
|---|---:|---:|---:|
| 9501 | −2.437 to −1.718 | −2.492 to −1.810 | 5.12% |
| 9502 | −2.098 to −1.069 | −2.044 to −.995 | 5.41% |
| 9503 | −2.414 to −1.874 | −2.360 to −1.864 | 5.26% |

All 12 full games have negative upper bounds. The intervals remain wider than .001 after 1,500 iterations. Their signs rule out satisfying the fixed witness lists, while exact optima remain unresolved. We recomputed feasible bounds from saved players and checked 12 small restrictions against SCS. These numerical certificates apply to frozen maps and training menus under the recorded budget.

**Removing the choice of witness.** For a mixed row form the upper bound max over winners w of min over losers b of the individually optimized pairwise margin. For every feasible M each pairwise margin is bounded by its individual optimum, and both max and min preserve that inequality. Thus a strictly negative bound rules out every winning action even if the choice of winner is free. With x = Rv_b and y = Rv_w, the positive eigenvalue term is

    (‖x‖² − ‖y‖² + √((‖x‖² + ‖y‖²)² − 4(xᵀy)²)) / 2.

This follows from trace and determinant on the two-vector span, with zero included in the collinear case. Seven extended-model training rows pass this impossibility check, all generated poses. The hardest row in seed 9502 needs at least 3.37 times the current budget even before requiring a common metric. These are necessary conditions. Raising the budget has no performance guarantee. A post hoc split of the games puts 68–92% of the extended dual weights on generated pairs. Natural-only fixed-witness upper bounds are −.090, +.330 and −.963. The middle fit remains inconclusive.

[All-winner bounds](run/all_winners.csv) · [Proof checks](../../../../../experiments/cpa_choice/verify_bounds.py) · [Seed 9501](run/game0.csv) · [9502](run/game1.csv) · [9503](run/game2.csv)

## 5. Count rescues and damage

![Controller outcomes and margin bounds](run/decision.png)

Each policy picks one of the same 16 simulated prefixes. Only that choice changes, after which the original queued controls and replanning rule apply. The fitting rows yielded ten rescues and two losses for the extension. The net +4.08 points on training starts did not transfer.

| Held-out natural starts | Four-row continuation | Rescued / lost | One-row continuation |
|---|---:|---:|---:|
| Frozen host | 52/60 | — | 51/60 |
| Rerank with original cost | 52/60 | 0 / 0 | 51/60 |
| Metric on existing forecast | 52/60 | 0 / 0 | 51/60 |
| Restricted predictor + metric | 48/60 | 0 / 4 | 48/60 |
| Pre-projector predictor + metric | 48/60 | 0 / 4 | 48/60 |
| Block 6 predictor + metric | 50/60 | 1 / 3 | 50/60 |
| Pre-projector isotropic | 51/60 | 1 / 2 | 51/60 |
| Pre-projector response loss | 49/60 | 0 / 3 | 49/60 |
| Pre-projector ordinal | 51/60 | 1 / 2 | 51/60 |
| Pre-projector margin | 51/60 | 0 / 1 | 51/60 |
| Shuffled goal | 14/60 | 0 / 38 | 13/60 |
| Measured future code, diagnostic only | 56/60 | 5 / 1 | 56/60 |

The extension changed 39 of 60 choices. Its scores by seed were 17, 17 and 14 of 20 versus 18, 18 and 16. Five of the eight host failures had an available rescue. The difference of −6.67 points comes from only four discordant outcomes, with two-sided exact paired p = .125. The preplanned conservative lower bound against the host was −17.69 points. The exploratory bootstrap intervals preserve groups and stratify by frozen fit. With few discordant roots and zero observed rescues these intervals can be overconfident. There is no reliable benefit. On 66 held-out constructed pairs the extension rescued three poses and broke three, tying the host at 60/132. Only three held-out pairs had disjoint winners. The apparent change from one to two successes in their six poses is too small to interpret.

The batch audit found six changed host outcomes among 256 and ten changed command outcomes among 960 held-out natural branches. Small numerical changes can alter elite membership. The one-row sensitivity reran continuations under the same custom implementation. It did not rerun the official evaluator for each intervention. The existing 100-start public results remain separate. On that earlier matched panel the fresh host scored 80.33% Pure CEM, released INTACT + SADL and LeWM + SADL each scored 81% at 3072, and imported LeWM scored 88%. The earlier temporal PEIRA adaptation has no matched released checkpoint here. No published ranking is inferred.

**Diagnosing the hindsight signal.** Write eᵢ = measured code − forecast for command i. Split e into a within-menu mean and centered action-dependent component. Replacing only the mean gave 51/60 and replacing only the centered component gave 52/60. Their joint replacement gave 56/60. The squared cost contains a cross term and argmin is discontinuous, so separate gains need not add. Orthogonally projecting the error onto the linear decoder directions for pusher, translation, orientation or their joint span gave 52/60 in every case. This challenges a simple coordinate repair. It cannot identify a unique cause or establish that exact orientation would be useless. These diagnoses used outcomes after the primary comparison.

[All controls](run/summary.csv) · [One-row sensitivity](run/sensitivity.csv) · [Substitutions](run/attribution.csv) · [Uncertainty](run/intervals.csv) · [Per-root 9501](run/choices0.csv) · [9502](run/choices1.csv) · [9503](run/choices2.csv)

## 6. Decision and scope

For a one-switch intervention the paired success difference equals (rescues − losses) / n. A trace constraint controls average prediction error while giving no sign constraint on this difference. Under repeated replanning, telescope the frozen host value along histories reached by the new policy, paying one reward at first hit and absorbing thereafter. Each conditional expected reward plus next host value minus current host value is the host advantage of the executed command. Summation cancels intermediate values and the terminal value is zero. Thus the success difference equals summed expected advantages under the new occupancy. Neither higher probe R² nor a finite training margin supplies that premise.

The first-action test failed, as did the sustained-loss and positive-feasibility criteria. The comparison therefore stopped before full modified native CEM, matched wall-time deployment, Direct action-hash replication, easy-root certification, new encoder training, independent power-sized confirmation and Cube. Direct was untouched. Preservation of the CEM policy failed. No downstream advantage, general impossibility, natural lock-in, or state-of-the-art claim is supported.

**Research implication.** Retain the paper's original question about losing decision-relevant object information. A future method would need evidence that it forecasts the conditional distribution of consequences of shared actions and preserves useful decisions. This study provides counterexamples to using aggregate probe accuracy or average forecast constraints as that evidence. The strongest open problem here is forecasting changes in object response under contact. The experiment offers no basis for another larger encoder run on this objective.

[Device receipts](run/devices.csv) · [Reproduction](../../../../../experiments/cpa_choice/README.md)
