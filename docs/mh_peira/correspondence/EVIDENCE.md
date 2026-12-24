# Appendix B · Claims, alternative explanations and failures

[Manuscript](PAPER.md) · [Analysis protocol](PROTOCOL.md) · [Reproduction](REPRODUCE.md) · [Original cross-study analysis](../cross_study/RESULTS.md)

## B1. What the evidence warrants

| Claim | Evidence and status | Remaining alternative |
|---|---|---|
| A persistent independent mode can lower energy | [Proposition and numerical check](THEORY.md), conditional | Occupied coordinates and correlated contact break the scalar reduction |
| Alignment recovered readable state after loss | [Synthetic donor results](../final_gate_evidence/RESULTS.md), supported on this bank | 25 natural returns, only 62 of 68 donors also deficient on test |
| Multiple horizons add meaningful value | [Adjusted contrasts](../final_gate_evidence/final_statistics.json), criterion failed | Ceiling and limited time resolution |
| The combined loss escapes a strict saddle | [Full gradient search](../rescue_evidence/RESULTS.md), unestablished | No object-deficient stationary candidate |
| Alignment protects a visual object from incumbent lock-in | [PushT events](../gate2a4/events.csv) and [Cube cohorts](../cube/cohorts.json), unestablished | Pusher loss in PushT, height non-acquisition in Cube |
| Earlier H1 improves Cube height acquisition | [Original primary decision](../cube/decision.json), passed | Readout includes predictable demonstration phase |
| Delayed H1 adds information beyond controls | [L versus A](effects.csv), favorable paired estimates | The same-time control recovers much of this gain |
| Correct pairing explains the delayed benefit | [L versus C](decision.json), criterion failed | Phase survives. Motion changes. Sample uncertainty remains |
| Control improves in a specified outcome | [PushT block pose](../gate2a4/crossed.csv), supported | Binary success uncertain. Cube movement and lift intervals span zero |
| Retrieval initialization improves H1 | [Planner decision](utility.json), harmful here | Scale and initialization changed together |

All H1 versus baseline claims use a fixed training recipe. There is no general claim that increasing rank improves control. The original four-task scope, visual MH comparison, action augmentation and a fully crossed ablation of all losses remain open.

## B2. Exposure and optimization

We audited the frozen order before training and paired every one of the 12 parents without outcome selection. Every occupied source time retained some rows. Across 192 occupied times the smallest pooled time-bin coverage was 78.97% at the boundary. The minimum seed coverage was 99.71%, above the 95% pooled-per-seed requirement. Mean contact-proxy prevalence at source and future was 51.91% and 51.21% for both arms. Switch rates were 11.70% L and 11.71% C. These use the force proxy. Test contact AUROC uses simulated collision labels.

| Metric | L | C |
|---|---:|---:|
| Updates across 12 suffixes | 30,372 | 30,372 |
| Retained H1 pairs | 54,270,322 | 54,270,322 |
| Mean seconds per suffix | 997 | 995 |
| Peak allocated MiB | 50,328 | 50,625 |
| Fraction clipped | .266 | .168 |
| Mean of seed median weighted auxiliary / base code-gradient norms | .481 | .332 |
| Largest sampled ratio | .941 | .867 |
| Largest pre-clip norm | 244 | 143 |
| Solve stabilization events | 0 | 0 |

We sampled 52 gradient ratios per suffix. The larger L gradient ratio and clipping rate matter for interpretation. Equal coefficients do not guarantee equal optimization pressure. Matched starting prediction loss, SVReg, schedule, fresh EMA and parent hashes passed. The new continuations account for 6.64 summed worker hours. The 144 new planning jobs account for 13.80 summed worker hours including overlapping jobs. Timing excludes interrupted attempts and preprocessing. Runtime differences also reflect contention and early stops. The earlier Early H1 run at seed 4305 reached a pre-clip norm of 7.60 million. It remains in all analyses.

**Operational exceptions.** Two initial endpoints stopped before scoring because bfloat16 rounded the reported pair counts. The code verified that the rounded logs match the exact index counts after the same cast at every step. It preserved both values, restored the last two checkpoints and replayed the final 62 updates. Across each arm, 28,159 of 30,372 telemetry values required exact integer replacement. Moment computation and optimization used the actual paired tensors. The [counting amendment](../../../experiments/correspondence/counted.py) leaves the original training module frozen.

All training completed before the device change. During planning we stopped the three GPU 1 workers on request. The [switch manifest](switch.json) fixes 65 already completed jobs. The remaining 79 ran on GPU 0, including restarts of three unfinished jobs. The first dispatcher's nonzero return records those deliberate stops. The final verifier checked all GPU UUIDs and every completed file. Some comparisons span physical cards of the same model. A two-goal excluded development replay matched the original standard trajectories exactly. We did not run a cross-device equivalence study.

## B3. Probe sensitivity and physical geometry

| Method | Ridge .001 | Ridge 1 | Ridge 100 | CLS ridge 1 | RBF | Time-residual code alone | Incremental XYZ | Matched-height error ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVReg | .555 | .445 | .288 | .522 | .299 | .318 | .0281 | .888 |
| Early | .562 | .555 | .448 | .505 | .396 | .241 | .0366 | .679 |
| Late | .605 | .599 | .531 | .596 | .550 | .395 | .0427 | .696 |
| Shuffled | .603 | .550 | .427 | .552 | .437 | .385 | .0375 | .777 |
| Slow | .744 | .668 | .322 | .685 | .359 | .118 | .0619 | .491 |

The first five columns concern raw height. At ridge .001 the raw L and C scores nearly coincide. At the frozen ridge they differ. The RBF probe uses 512 centers. Time-residual code alone predicts deviations from the time template without the additional controls. Incremental XYZ measures the additional mean coordinate R² over gripper and commands without time centering. Matching uses 34,230 observational queries with a different episode, gripper distance ≤1 cm and height gap ≥4 cm. The improved height-difference readout is suggestive, but matched frames need not agree in phase, pose or release dynamics. The controlled tabletop route isolates XY. Neither test supplies an independently randomized vertical movement.

| Method | Direct H1 energy | Rank | Excitation | Transmission | Joint ρ | Cube route jaggedness | Gripper route jaggedness |
|---|---:|---:|---:|---:|---:|---:|---:|
| SVReg | 88.69 | 3.38 | .0222 | .0859 | .724 | 1.978 | 1.230 |
| Early | 34.21 | 6.01 | .0284 | .2036 | .569 | 2.031 | 1.478 |
| Late | 4.65 | 9.98 | .0309 | .2629 | .567 | 2.534 | 1.410 |
| Shuffled | 13.99 | 7.58 | .0182 | .1340 | .587 | 2.176 | 1.270 |
| Slow | 145.66 | 2.69 | .0216 | .0651 | .845 | 1.398 | 1.080 |

Excitation summarizes effective variation at CLS. Transmission summarizes its accessibility through the projection using the same SADL diagnostic settings throughout. The [original measurement code](../../../experiments/cube/measure.py) specifies normalization. The scripted route scores use all 24 scenes per factor. No sampled trajectory supported the stipulated pre-contact jaggedness window at either site. Those values are undefined. L increased scripted cube jaggedness by 28% and gripper jaggedness by 15% relative to A.

The original full-support late arm achieved B = .03068, conditional RMSE 10.075 mm, and cube displacement error .735. The matched replay gave .03016, 10.080 mm and .739. The original arm does not add an independent seed. L improved B versus C in eight pairs and regressed in 4302, 4303, 4306 and 4311. All leave-one-seed-out mean differences were positive (.00141 to .00271), while the paired bootstrap interval still crossed zero. Eleven seeds lost joint-distance fidelity relative to C. Against A, nine seeds improved both B and controlled cube error.

## B4. Full planning comparison

![Task-by-task hit counts across twelve seeds](figures/S1_goals.png)

*Figure S1. White gaps inside the grid indicate method boundaries. Pale cells with no number had zero hits.* Of 35 movement goals, late H1 under ordinary CEM solved 19 at least once and none in all twelve seeds. SVReg solved 18 at least once. Guided late H1 solved 12 at least once. All three near-goal failures occurred in the original or matched standard CEM conditions, one shuffled and two early. Near-goal success can inflate the headline rate.

| Planner | Encoder | All | Move | Lift | 3D | Vertical | First hit | Seconds | M sequences |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CEM | SVReg | 262 | 82 | 6 | 11.99 | 8.82 | 14.1 | 466 | 34.35 |
| CEM | Early | 275 | 97 | 9 | 11.60 | 8.71 | 14.2 | 460 | 33.68 |
| CEM | Late | 278 | 98 | 11 | 12.14 | 8.74 | 13.6 | 488 | 33.35 |
| CEM | Shuffled | 267 | 88 | 7 | 12.50 | 8.88 | 15.1 | 501 | 34.27 |
| CEM | Slow | 242 | 62 | 1 | 11.95 | 8.88 | 12.9 | 482 | 35.50 |
| Retrieval | SVReg | 209 | 29 | 1 | 14.65 | 12.86 | 10.8 | 88 | 0.00 |
| Retrieval | Early | 220 | 40 | 1 | 14.84 | 13.42 | 19.0 | 89 | 0.00 |
| Retrieval | Late | 209 | 29 | 1 | 14.69 | 12.97 | 8.8 | 87 | 0.00 |
| Retrieval | Shuffled | 214 | 34 | 1 | 14.79 | 13.31 | 12.5 | 90 | 0.00 |
| Retrieval | Slow | 218 | 38 | 11 | 14.30 | 12.94 | 20.1 | 88 | 0.00 |
| Guided | SVReg | 217 | 37 | 0 | 14.09 | 12.36 | 16.1 | 552 | 37.29 |
| Guided | Early | 221 | 41 | 0 | 14.35 | 12.73 | 17.6 | 547 | 37.17 |
| Guided | Late | 220 | 40 | 1 | 14.36 | 13.08 | 15.3 | 546 | 37.08 |
| Guided | Shuffled | 219 | 39 | 1 | 14.49 | 12.85 | 13.8 | 546 | 37.03 |
| Guided | Slow | 260 | 80 | 12 | 12.07 | 10.19 | 22.9 | 521 | 35.80 |

The three count columns use denominators 600, 420 and 216. Error and vertical error are terminal centimeters over movement goals. First hit averages successful movement trials only. Earlier stopping among successful cases can reflect a different mix of tasks. Wall seconds are per 50-goal job. The last column counts millions of candidate sequences over the twelve jobs. Retrieval alone uses no model rollouts.

Each standard or guided live solve used 9,000 candidates and 45,000 predicted action blocks. In total we checked 1,800 vector solve records, 1,185,060 cost calls, 355,518,000 candidate sequences, 288,965 executed steps and 41,248 visual retrieval queries. The audit independently checked the 4 cm threshold, first-hit termination, frozen task order, goal and start positions, weights, training-neighbor indices and hidden action history. The 9,000 trials include 1,800 reused standard trials. Three thousand guided and three thousand retrieval-only trials share identical first neighbor lists for each matched model and goal. The other 1,200 new trials are standard L and C.

The bank used a coordinate-wise variance floor of 0.1 times the mean feature variance **added** to each variance. Distance was the sum of standardized squared differences for the current and goal images. Mean build and lookup time for guided late H1 were 11.70 and .365 seconds per 50-goal job. The guided planner spent more total rollout work because more goals remained unsolved. Among movement trials it won 25 and lost 83 against standard L. It won 17 and lost 14 against guided A, +.71 points [−3.57, 5.24]. Against retrieval alone the difference was +2.62 points [−.24, 6.43].

In ordinary CEM late H1 gained 55 movement trials and lost 39 versus SVReg. Seeds 4307 and 4309 lost three and two successes respectively. Among the 18 lift goals, eight of late H1's eleven standard hits came from a single goal. The 17 remaining movement goals all had a negative vertical target difference. We discovered this directional structure after scoring. The [retrieval analysis](retrieval_summary.csv) compares requested motion with the first retrieved demonstration motions using physical labels only after evaluation. Tracking, contact and closed-loop dynamics can all change how those commands execute.

## B5. What should change in the next experiment?

Preserve standard CEM and late H1 as reference conditions. A useful next test would evaluate action ordering on a fresh validation split. Present the same feasible action sequences to each frozen model and simulator from common states. Compare terminal cost ranks, best attainable physical progress and the regret of the chosen action. Split lifts from lowering and report contact initiation and retention. This distinguishes missing candidates from a model preferring the wrong ones. It would motivate an intervention only if one failure dominates. This proposal has not been run.
