# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Eight-page review](review.pdf) · [Analytical figures](figures.pdf) · [Derivations and proofs](THEORY.md) · [Reproduction guide](REPRODUCE.md) · [Code](../../../../experiments/cpa_feedback)

**Hold Cube.** On 256 fresh PushT pose pairs, the conditional objective improved success over the released policy. Ordinary imitation of the same conflict targets scored slightly higher. Neither the acquisition test nor the swaps support a claim that CPA recovered a representation lost to incumbent pressure. The appropriate interpretation is a narrow action-learning result and an informative failure of the proposed mechanism.

## Main results

| Method | Direct | Pure CEM | Fresh poses | Both poses | Conflict poses | Expert goals | Cross-goals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Released INTACT + SADL | 85.11 | 83.00 | 30.34 | 8.98 | 17.54 | 90.36 | 2.34 |
| Continuation | 82.89 | 75.00 | 32.16 | 10.42 | 21.93 | 89.32 | 2.34 |
| Actor-only extra loss | 82.89 | 73.00 | 33.59 | 11.07 | 24.56 | 89.58 | 1.95 |
| Conflict-weighted imitation | 83.22 | 73.67 | 36.33 | 12.11 | 28.95 | 88.02 | 2.08 |
| CPA | 82.67 | 73.33 | 35.22 | 11.72 | 28.95 | 88.54 | 2.34 |

Three starting checkpoints share the same 3072 reference labels. The native evaluator replans every 25 actions. Direct uses 300 starts per checkpoint and actor-disabled CEM uses the same 100 seed-0 starts for all rows. Fresh tests replan every five actions. Every model sees identical contexts. Both poses must succeed for the joint metric. Conflict success is per pose on a subset of 19 pairs. The nominal 26-pair enriched set was reused for diagnosis and is reported separately. No per-model access to the action bank at evaluation.

![Comparisons with matched baselines](decisions.png)

All entries are percentages. CPA lost 44 earlier Direct wins and gained 22 against the release across 900 paired outcomes. It gained 8 and lost 13 against weighted imitation. Its Direct difference against imitation was −0.56 points [−2.22, +1.00]. Removing the 18 out of 300 starts whose episodes occurred in the adaptation pool gave −0.71 [−2.48, +0.95]. Its Pure CEM difference was −0.33 [−6.00, +5.67]. The fresh per-pose difference was −1.11 [−2.93, +0.72]. The conflict difference was zero [−7.89, +7.89]. Native performance deteriorated even under ordinary continuation. Assigning the full decline to the conditional term would be incorrect.

The intervals use exploratory crossed resampling of checkpoints and evaluation units. Three checkpoints are insufficient for confident claims about training-seed variation. Independent confirmation was conditional on acquired lock-in and strong downstream evidence. Neither condition passed. No powered eight-seed experiment, validation-selected winner, Cube run or deployment change followed.

## What the measurements say

1. **Start from competitive systems.** In 900 native episodes per family, the standalone INTACT exports gave 86.56%, INTACT + SADL Direct 85.11% and LeWM + SADL Pure CEM 83.44%. The original LeWM export achieved 88/100 under the common native CEM configuration. These are measurements of different trained systems. A paper leaderboard would mix training budgets, evaluator versions and action histories. See the [prior source audit](../downstream_review/SOURCES.md).
2. **Test acquired loss before calling it recovery.** Starting rotation errors were 1.055, 0.985 and 0.971. None met the predeclared 0.90 acquisition ceiling. Increasing pusher motion from 280 to 387 pixels per window changed block motion from 64 to 55. The mean excess rotation error was 0.015 after exposure and 0.008 after washout. A missing or inaccessible rotation signal at the start cannot establish subsequent loss. [Trajectories](pressure.png)
3. **Measure what conditioning could buy.** In the fresh bank the best per-pose choice reached 68.16%, the best shared first choice 64.45%, and the 3072 reference 32.62%. Only 3.71 points of the 35.55-point oracle gap concern breaking a shared first decision. In 17 of the 19 conflicts the teacher's command separation was below the minimum required by its winning sets. Both oracle choices have full pose-dependent feedback after five actions. The result is restricted to the tested bank. [An actual pair](example.png) · [Coverage by deadline](support.png)
4. **Compare training mechanisms under matched interventions.** CPA differs from conflict imitation by the weighting of the midpoint and action difference. The first and last eight training batches show lower difference error for CPA on all three seeds. Yet on fresh conflicts the mean squared difference error was 1.136 for CPA, 1.117 for weighted imitation and 1.106 for the release. A mean of 95.97% of the squared CPA update to the first command moved the two poses together. Gradient norms were nonzero at all nine logged checkpoints. A gradient path alone does not establish improved use of pose. [Command decomposition](allocation.png)
5. **Localize the return.** Substituting CPA's initial command and resuming the reference gave 35.03%, versus 33.85% with the same seeds' original prefixes and 35.42% with weighted imitation. The full policies reached 35.22%, 30.34% and 36.33%. Swapping only CPA's encoder and projector into continuation gave 33.72%, replacing all other tensors gave 34.96%. Fresh conflict success tied weighted imitation at 28.95%. On unrelated goals, CPA and the original both achieved 2.34%, with unknown goal feasibility. [Feedback intervention](switch.png)
6. **Test the forward model independently.** On the pilot, a nearest-mean bank rule achieved 38.87%. Predicted and encoded realized first-endpoint distance gave 35.16% and 34.77%. Their difference reversed sign on the fresh bank, with both intervals including zero. The nearest-mean diagnostic has access to the candidate set and is not a deployable comparison. The Fork-inspired arm improved centered effect R² for 3072 from 0.805 to 0.818 while selected success went from 35.16 to 34.18%. The matched 256-update SIGReg, SVReg, early H1 and Slow SVReg controls all underfit. They cannot rank the original full methods. [Endpoint intervention](forward.png)

## Evidence index

- [Native totals](native.csv), [native by evaluation seed](native_runs.csv), [all native starts](native_trials.csv), [paired differences](contrasts.csv)
- [Exposure and washout](exposure.csv), [gradient records and training losses](training.csv), [feedback results](feedback.csv), [per-pose hits](feedback_hits.npz)
- [Pilot](pilot.csv), [training roots](fit.csv), [fresh roots](fresh.csv), [bank contrasts](bank_contrasts.csv), [prefix interventions](prefix.csv), [conditional error](conditional.csv), [forward models](forward.csv)
- [Pilot commands and hits](pilot_hits.npz), [training commands and hits](fit_hits.npz), [fresh commands and hits](fresh_hits.npz), [local archive manifest](archive.csv)
- [Original protocol](PROTOCOL.md), [diagnostic adaptation plan](PILOT.md), [limitations and software details](REPRODUCE.md)

The 1,024 simulated paired roots required 32,768 branches and 1,638,400 primitive actions, excluding goal generation and subsequent evaluation. All 512 fresh reference successes and failures matched independent replay. All 36 forward evaluations used the same pilot actions. The 46 diagnostic policies were tested on 1,076 starts apiece. This is a development study, with no claim of state-of-the-art performance.
