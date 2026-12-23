# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

**Decision — retain the release, pause this CPA objective and hold Cube.** A matched training loss improved on shuffled pairing but never demonstrated a specific advantage over ordinary return regression. The selected native policy reproduced the release by declining every intervention. The single-pass student also lost performance. These results do not support a recovery or generalization claim.

[Eight-page visual review](review.pdf) · [Proofs](THEORY.md) · [Deployment protocol](LOCK.md) · [Full reproduction guide](REPRODUCE.md) · [Implementation](../../../../experiments/cpa_return) · [Raw decision arrays](decisions.npz)

## 1. What the original problem requires

The paper asks whether an incumbent, such as the arm, can crowd out already acquired predictive information about the object and whether the learner can recover it for control. A policy that ignores a useful visual feature, a representation that has lost information and a candidate bank missing the right action require different remedies. The [proposal](../feedback/NEXT_PLAN.md) tests conditional prediction using the entire measured action table instead of a single imitated winner. This is a goal-conditioned, simulator-supervised intervention on a frozen world model.

On archived five-action data, 60 fitted readers compared four forms of access and five losses under three initializations. On the previous 256-pair panel, latent ranking scored 38.80% against 35.09% for latent CPA and 31.0% for action-only ranking. Richer input access did not win. These are choices from the **pooled** bank, including the partner’s actions. They are exploratory and cannot be compared directly with the deployable rates below. [Full archive results](archive.csv)

## 2. Main downstream test

The new bank branches at the actual first commitment, uses one 25-action intervention and then replans with the reference for 25 actions. Each paired scene supplies 16 common plans for training. At deployment only eight own plans are available. Native starts are ordinary dataset scenes, not generated pairs. All policies share matched outcomes. We selected the strongest comparison and each switching threshold on validation alone. [Selection](selection.json) · [Per-fit results](scores.csv) · [Aggregates](summary.csv) · [Paired contrasts](intervals.csv)

| Panel | Released | CPA selected | CPA raw | Strongest matched validation control | Own-bank oracle |
|---|---:|---:|---:|---:|---:|
| 256 shifted pairs | 25.98% | 27.60% | 27.60% | MSE 29.69% | 42.38% |
| 512 new native starts | 86.07% | 86.07% | 79.04% | Set loss 85.16% | 94.01% |

![Deployment results](downstream.png)

- On shifted pairs CPA gained 1.63 percentage points over the release, with a descriptive 95% interval of [−1.69, +5.01]. It trailed MSE by 2.08 [−4.82, +0.78]. The difference versus frozen CPA was −0.07 [−1.76, +1.43]. The matched shuffle contrast was +2.28 [+0.20, +4.62]. This last comparison is exploratory and does not establish superiority over a strong learner. The smooth interaction sensitivity scored 29.62%, effectively tied with MSE.
- On native starts the selected CPA rule made zero switches. It was +0.91 points [−0.07, +2.28] over the selected set loss because that controller lost 17 wins and gained three. This fails the +3 point target. Unfiltered CPA switched 1,245 times across 1,536 checkpoint-start slots, gained 63 successes and lost 171. Its change versus release was −7.03 points [−9.96, −4.10]. Of 214 baseline failures, only 122 were solvable by the available alternatives. These include all 63 rescues.
- On 398 starts won by every checkpoint, raw CPA lost 10.89 points. That outcome-defined slice is descriptive. The fallback was identical by construction. There is no prospective easy-start preservation certificate for an active policy.
- The three paired fits use the same 3072 response table. Native starts share episode IDs across checkpoints. Intervals use 10,000 crossed draws of fit and root, retaining both poses and all actions. Only three training seeds and 11 shifted conflicts make these intervals fragile. The one-sided 5%/3 bootstrap lower estimates are −0.13 points for selected native versus set loss and −30.30 for shifted conflicts versus MSE. No confirmatory coverage claim is warranted. The held-out selection criterion failed before expansion.

## 3. Check the actual controller

The original PushT evaluator ran four policies on identical archived slots, 100 episodes for each of three evaluation seeds at each of three checkpoints. The release row is the previous evaluation. All checkpoint weights match the historical digests. These 300 starts per checkpoint were used earlier and may overlap adaptation. They are a protocol check separate from the new 512-start replay panel.

| Policy | Wins / 900 | Success | Rescued | Lost |
|---|---:|---:|---:|---:|
| Release | 766 | 85.11% | 0 | 0 |
| Selected set loss with search | 761 | 84.56% | 3 | 8 |
| Unfiltered CPA with search | 689 | 76.56% | 36 | 113 |
| Distilled CPA, single pass | 615 | 68.33% | 17 | 168 |
| Distilled set loss, single pass | 581 | 64.56% | 18 | 203 |

The raw CPA search was worse than the release at all three checkpoints. Online choices differed from cached choices in 2/3,600 decisions. Given the actual online choice, same-action replay differed on 21/3,600 outcomes. The separate release audit disagreed on 4/900. No replay values were substituted for official results. Search used eight hypothetical plans even though the evaluator calls the model through its Direct interface. Median extra time per first 100-scene batch was 137 ms for CPA search and 76 ms for its single-pass head, including feature computation but excluding head initialization. The previous Pure CEM result remains 249/300. No new CEM gain is claimed. [Online table](official.csv) · [All slots](slots.csv) · [Replay audit](replay.csv) · [Online chart](online.png)

## 4. Why the objective failed its test

The interaction term B measures the largest error in the predicted change in relative action quality across two poses, divided by two. The paired regret bound is correct, yet minimizing a bound does not imply better ordering. In particular, **an additive, state-independent action ranking already passes the training constraint**. Its average B is 0.509 versus a budget of 0.55. The shifted blind reference has B = 0.451. CPA reaches 0.465 and MSE 0.563. Despite its lower B, CPA orders 51.46% of strict reversal comparisons correctly, against 69.90% for MSE. The mean predicted interaction amplitude is 0.024 for CPA and 0.207 for MSE. This is consistent with excessive shrinkage. It cannot isolate the optimizer as the cause. Reversal accuracy pools action comparisons within 27 roots. Action pairs are dependent.

![Interaction diagnostics](interaction.png)

The strongest predicted CPA changes also failed. The top fifth predicted a mean +0.126 and delivered −0.098, gaining 24 wins and losing 54. Every fixed plan transformation underperformed the release on average. The failure concerns identifying which exceptions to trust. [Quintiles](calibration.csv) · [Fixed transforms](actions.csv) · [Span diagnostics](mechanism.csv) · [Budget](budget.csv) · [Calibration chart](calibration.png)

## 5. How much is observable and actionable?

The first shifted conflict illustrates how a pooled assignment can involve choices that are unavailable to a single actor.

![Example with measured action outcomes](scene.png)

Of 256 paired roots, 158 were solvable on only one side and 51 on neither. Just 11 required different winning physical plans. Eight of those remained solvable on both sides at deployment and five required different transform indices. Across all pairs only seven required different indices. Accordingly, the oracle advantage over a per-pair shared transform was 1.37 points. That quantity bounds neither the lift over the release nor the value of learning to find a shared choice. Repeating 2,048 branches reproduced every hit, hit time and recorded endpoint exactly. [Bank coverage](support.csv) · [Interface comparison](availability.csv) · [Repeat check](repeat.csv)

Refitted ordinal readers scored 26.82% initially, 26.56% after motion pressure and 27.21% after washout, versus 26.95% and 26.69% on the ordinary path. The [previous acquisition ceiling](../feedback/README.md) failed at every initialization. The new reader offers no convincing selective-loss signature. Swapping the extra RGB input flipped 5.1% of decisions while success went from 27.60% to 27.73%. A lighting change flipped 24.5% and success fell to 26.30%. The frozen-feature control scored 27.67%. Restricting the score to predicted endpoint minus goal yielded 25.33% for CPA versus 29.04% for MSE, with respective raw native rates of 74.41% and 80.79%. These diagnostics do not isolate an encoder benefit. [Reader data](readers.csv) · [Visual chart](visual.png) · [Robustness](robustness.csv) · [Endpoint-only readout](endpoint.csv)

Unrelated donor commands reduced the shifted oracle to 13.7% and CPA to 8.3%. This isolates proposal dependence. The donor comparison changes both action coverage and distribution.

**Learned proposal test.** In a separate diagnostic, the release and seven historical 3072 actors each proposed one complete block. The raw scorer, 512 rows per domain and 3072 continuation were fixed. This changed the alternatives, with no fit or threshold updates. On shifted pairs CPA scored 30.60%, above the best fixed actor by 2.28 points. Set loss reached 31.18%, MSE 30.99% and frozen CPA 30.34%. On native starts, release 3072 scored 86.52%, raw CPA 86.59%, MSE and frozen CPA 87.43% each. CPA rescued 41 and lost 40 across its three score fits. The selected CPA rule still always abstained. This is evidence for testing learned proposal diversity with strong generic scorers. It supplies no CPA-specific downstream advantage. The eight-actor bank requires more inference compute than transforming one reference. These are exploratory matched replays, with a single generator family and no independent confirmation. [Learned proposals](learned.csv) · [Individual actors](fixed_actors.csv) · [Comparison](learned.png)

## 6. What transfers and what should change

Across 896 synthetic fits, access to the object helped over an imposed input mask on the linear problem. CPA regret was 0.100 versus 0.343 masked and 0.083 for MSE. On multiple winners the gap was much larger, with CPA at 0.351 versus 0.040 for MSE. MSE had lower average regret on every object-informative surface, including contact, four contexts, noisy observations and history. The masked control imposes missing information. No synthetic result here demonstrates spontaneous lock-in followed by recovery. [All fits](synthetic.csv) · [Case means](surfaces.csv) · [Regret matrix](synthetic.png)

**Recommendation.** End this loss variant. Preserve the distinction between the value of additional information and the value of better proposals. The next candidate should estimate the advantage of switching relative to the actual incumbent on deployable actions, with paired rescue and harm measured separately. Require improvement over ordinary return regression, a measurable benefit from correct visual pairing and a positive bound on native gains before spending the larger training budget. The [theory note](THEORY.md) gives a population argument and the conditions it needs. Regression on differences alone would not warrant a priority claim. No eight-seed confirmation, Cube or other environment transfer was launched.

The analysis uses the [prior source review](../feedback/NEXT_SOURCES.md) to motivate same-state action effects, ordinal comparisons, and decision-preserving tests. These are matched diagnostics inspired by the literature. They are not new full-scale reproductions of SADL, PEIRA, INTACT, D-JEPA or Fork-JEPA. The [reproduction guide](REPRODUCE.md) records the single-intervention restriction, frozen backbone, history limitations, calibration split, implementation changes and compute cost.
