# GPU research prompt — Does a Brownian boundary probe measure learning?

**Task for Codex.** Build and run a reproducible, offline experiment in this checkout. Test whether the first-hit distribution on a ReLU boundary helps predict how quickly a representation becomes useful. A negative result is informative. Keep model training, probe fitting and final evaluation separate.

## Research question

Can a cheap summary of harmonic measure at checkpoint $t$ predict the **next** improvement in held-out linear-probe accuracy beyond current accuracy, ordinary margins and training progress? The optimizer step size is a separate variable. Use labels as side information on a dedicated calibration split only when constructing the diagnostic. Keep final test labels out of feature selection, tuning and early stopping.

The motivation is [Bingyang Cheng's HKU seminar](https://ece.hku.hk/events/20270108-1/) and [Cheng et al., Appendix F and §H.4](https://arxiv.org/abs/2612.32051). They analyze representation quality and dependence across iterations of tensor message passing. The Brownian probe below is a proposed experiment. Their state-evolution theorem does not establish its validity for neural networks.

## 1. Establish the analytical reference

Start standard isotropic planar Brownian motion at $(a,b)$ with $b>0$. Stop at the first hit of the **entire** horizontal axis. The hit coordinate $H$ has density

$$
p(h)=\frac{b}{\pi((h-a)^2+b^2)},\qquad
P(H>0)=\frac12+\frac1\pi\arctan(a/b).
$$

Rotate and translate to handle any fixed line. A ReLU supplies the boundary. The stochastic perturbation is an extra operation. The ReLU value at the hit is always zero, so record the location **along** the line. The formula concerns one chosen boundary at a time. Racing to the first of several boundaries changes the law.

- Validate the formula in float64 against independent first-passage simulations. Draw independent standard normals $Z_1,Z_2$, set $\tau=b^2/Z_1^2$ and $H=a+\sqrt{\tau}Z_2$. This samples the hitting time and subsequent conditional tangential displacement without discretizing a path. Cross-check a smaller set with actual planar walks at decreasing step sizes. Estimate missed crossings via Brownian bridges. Log overshoot and paths censored by a finite horizon. Never treat the retained finite-horizon sample as an unbiased Cauchy sample.
- Check the median, half the interquartile range, empirical CDF and tail probabilities. Avoid raw means and variances. Plot the probability integral transform conditional on starting geometry. Pooling different starts generally produces a mixture. A good Cauchy fit validates the sampler alone.
- For balanced $S\in\{-1,+1\}$ and $H\mid S=s\sim\mathrm{Cauchy}(s\mu,b)$ with $\mu\ge0$, recover the optimal sign accuracy $1/2+\arctan(\mu/b)/\pi$. Test $\mu/b$ in $\{0,0.5,1,2,5,10\}$. At ratio one expect 75%. Do not assume these conditional laws hold for trained representations.

## 2. Measure a learned representation

Train a small MLP with a two-dimensional linear bottleneck $z$ immediately before a bank of affine ReLUs. Start with seeded two-moons and concentric circles, then repeat with a wider hidden representation and a gate-specific two-dimensional projection as a separate robustness check. In the wider case choose a plane containing the selected gate normal and one reproducible tangent. Keep the projection rule fixed across checkpoints.

For gate $w^\top z+c=0$, choose $n=w/\|w\|$, a consistent unit tangent $u$ and the nearest boundary point to the origin $q=-cn/\|w\|$. For each example take $a=u^\top(z-q)$ and $b=|n^\top(z-q)|$. Keep the original signed distance as a baseline. Report zero normals, on-boundary starts (immediate hits), and any numerical exclusions. Use fixed gate IDs and identical examples across checkpoints.

Compute $P(H>0)$ analytically with `atan2(a,b)`. Use this bounded feature per gate to fit a regularized linear classifier. The classifier sees one row per example, regardless of how many Monte Carlo hits were simulated. Separately summarize geometric motion by the median over matched example–gate pairs of

$$
D_{\rm KL}(C_0\Vert C_1)=\log\!\left(1+\frac{(a_1-a_0)^2+(b_1-b_0)^2}{4b_0b_1}\right)
$$

for positive scales at consecutive checkpoints. Check zero motion and common-scale invariance. Keep the origin and tangent convention explicit because changing coordinates can change the diagnostic.

## 3. Try to falsify the meter

- Compare equally tuned probes on raw bottlenecks, signed distances, ReLU outputs, $(a,b)$ pairs, and the analytical hit probabilities. Include a matched nonlinear baseline using the same angle. The probability is a deterministic function of geometry. Any advantage over a linear baseline can arise from the feature map itself. Extra simulated hits cannot add label information conditional on $(a,b)$.
- Include frozen networks, shuffled side labels, and runs trained on permuted targets. Also rescale the bottleneck by $k>0$ while dividing the next weight matrix by $k$ and leaving its bias unchanged. Verify identical logits, unchanged hit probabilities and potentially nonzero geometric KL. Flag any claim of learning derived solely from that motion.
- Split independent examples into training, probe fitting, calibration and final test sets. Fit the reference linear probe on frozen $z_t$ using probe-fit labels. Define $A_t$ as its accuracy on the same held-out test examples at each checkpoint. Predict $(A_{t+1}-A_t)/\Delta\text{steps}$ using only information available through $t$. Use calibration accuracy as a predictor, never test accuracy.
- Compare a baseline forecast using step, optimizer step size, training loss, calibration accuracy and margin summaries against the same forecast augmented with the boundary diagnostics. Fit on development runs with their own validation trajectories as targets. Freeze the forecasters before scoring final test trajectories on disjoint seeds. Hold out one task for a transfer check. Report paired changes in forecast MAE with 95% bootstrap intervals over whole runs. Checkpoints and simulated hits are dependent within runs. If the gain disappears against the angle baseline, say so.

## 4. Execute and report

Keep optional PyTorch code and dependencies under `experiments/harmonic_measure/`. Preserve the existing offline retrieval and review commands. Use synthetic data, local GPUs and no external model services. Start with a CPU smoke test, then detect available CUDA devices and distribute independent seeds across them. Use at least 20 seeds per task for the full comparison, fixed checkpoint spacing and a separate seed stream for sampling. Batch Monte Carlo checks on GPU. Use exact probabilities for the main sweep.

Provide a CLI with smoke, full and resume modes, unit tests for the formulas and controls, a run manifest with commit, hardware, versions and seeds, per-run metrics, and a short Markdown report with calibration, learning curves, and forecast ablations. Record exact reproduction commands. Keep raw checkpoints and bulky traces local. If GPU execution is unavailable, report precisely what ran and leave a runnable command for the remaining jobs.

Finish with an evidence table separating sampler calibration, geometric change, recoverable label information and prediction of future improvement. State which claims survived the controls. Do not infer runtime safety from a representation score.
