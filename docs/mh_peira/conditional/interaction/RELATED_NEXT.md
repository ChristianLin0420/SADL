# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## Closest comparisons for a follow-up

The [PushT pilot](https://github.com/ChristianLin0420/SADL/blob/6c102183b3cbc398165c73eee29fe33b9206adf5/docs/mh_peira/conditional/dynamic/report.pdf) accepted zero conditional blocks. Its [guard records](https://github.com/ChristianLin0420/SADL/blob/6c102183b3cbc398165c73eee29fe33b9206adf5/docs/mh_peira/conditional/dynamic/guards.csv) and [same-parent contrasts](https://github.com/ChristianLin0420/SADL/blob/6c102183b3cbc398165c73eee29fe33b9206adf5/docs/mh_peira/conditional/dynamic/contrasts.csv) motivate a narrower question. When actions move both the pusher and the object, can a model learn the part of the response that changes with object pose while retaining the useful pusher signal?

| Primary source | What the authors already establish | Implication for CPA |
|---|---|---|
| [The Content-Geometry Tradeoff in World Models](https://arxiv.org/abs/2611.35007) | SVReg can yield smooth agent representations while discarding manipulated-object pose. Slow SVReg adds slowness and a gated residual predictor. | Compare with Slow SVReg under matched data. Show orientation acquisition before claiming selective loss or recovery. |
| [Fork-JEPA, §§3.3–3.4 and 4.4](https://arxiv.org/html/2611.28350v1) | The authors match predicted and measured successor differences from a common state. Under local linearity, conditional mean-zero residuals and excitation on a sampled span, their Proposition 2 identifies the action response on that span. Their analysis also explains why a common offset matters for goal ranking. | The closest control is a first-difference loss on the identical rollouts with the same absolute prediction anchor. Allow the same backward prediction head in both arms or declare a loss-only comparison. |
| [Do-JEPA](https://arxiv.org/html/2609.37378v1) | Paired physical action and reference rollouts supervise effects. Additional terms concern support, propagation and invariance. Its context twins vary appearance while holding physics fixed. | Separate a change to object physics from a rendering change. Give all methods the same intervention data and report any object-specific target supervision. |
| [On the Identifiability of Controlled World Models](https://arxiv.org/abs/2607.22430) | The stated Gaussian setting needs spectral separation for representation recovery and conditional action variation for transition recovery, with orthogonal ambiguity. | Measure excitation conditional on the physical context. These assumptions do not establish that a recovered direction corresponds to orientation in PushT. |
| [Invariance Is Not Enough](https://arxiv.org/abs/2612.07779) | CALI combines predictive equivalence across distractor views with inverse dynamics on latent changes. Its simulator tests expose poor PushT plan ranking even when control state remains decodable. | Pair pose probes with candidate ranking and physical regret. Probe–ranking disagreement is already documented. |

## A falsifiable distinction worth testing

Cross two object poses and two command sequences while fixing the initial pusher, rendering and relevant history. For an independently measured future feature $Y$, train on the mixed difference

$$
[Y(o_1,a_1)-Y(o_1,a_0)]-[Y(o_0,a_1)-Y(o_0,a_0)].
$$

An additive response $u(o)+v(a)$ cancels by direct expansion. A contact-dependent pusher response can remain in the contrast, so an object-specific interpretation requires an independently validated feature or a bound on that contamination. A collapsed encoder can make a self-generated target identically zero. Check the target's sensitivity to orientation before training and retain an absolute state anchor.

Compare four matched rollouts grouped as two ordinary forks against exactly the same four grouped as one crossed experiment. Include a shuffled-pair control and stratify by physical changes in preferred action on held-out starts. The research claim would require both a derivation of when object distinctions become necessary for a low loss and a measured gain beyond the ordinary fork control. This targeted literature comparison does not establish priority.
