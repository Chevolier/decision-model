# Metrics and the training loss

## OpenDecisions: Capability, Intelligence, Calibration

These come from the dataset's official `score.py`, which reimplements JevBench v1.6. Each item has a type (choice, yes/no, score) and a difficulty tier (easy, standard, judge, hard).

**Capability = (Intelligence + Calibration) / 2.**

**Intelligence** is chance-corrected accuracy, from 0 (chance) to 100 (perfect):

| Type | Prediction | Competence per tier |
|---|---|---|
| choice | the most likely option (ties: the smallest label) | 100 · (accuracy − c) / (1 − c), where c is the mean of 1/K over the tier's items |
| yes/no | "yes" if P(yes) ≥ 0.5 | 100 · (accuracy − 0.5) / 0.5 |
| score | the expected level E = Σ ℓ·p(ℓ) | 100 · (1 − mean nMAE / mean nMAE of the mid-scale guess), where nMAE = \|E − gold\| / (K − 1) and the mid-scale guess is (K − 1)/2 |

The tiers are weighted easy 0.1, standard 0.2, judge 0.3, hard 0.4. Each type's value is clipped at 0. Intelligence is the mean over the three types, clipped to [0, 100].

**Calibration** is based on ECE (10 equal-width bins of confidence; ECE is the bin-weighted average of \|mean confidence − accuracy\|). Each ECE becomes a score, 100 · (1 − ECE / 0.5), clipped at 0:

| Type | What is calibrated |
|---|---|
| choice | the top answer's probability against whether it was right, **on hard-tier items only** |
| yes/no | P(yes) against the outcome |
| score | the mean of (a) the ECE score of the top level's probability and (b) 100 · (1 − mean nRPS), where nRPS is the ranked probability score below |

Calibration is the mean over the three types. A model that is always right with confidence 1.0 gets 100. ECE = 0.05 gives 90, and ECE ≥ 0.5 gives 0.

**TVD** is reported but is not part of Capability. On the 129 calibration items the state fixes the true option distribution exactly, and TVD = ½ Σ \|p − target\| (0 = exact, 1 = disjoint).

**Differences from the official JevBench board:**
- On JevBench, a yes/no answer with 0.2 < P(yes) < 0.8 counts as an abstention (wrong); OpenDecisions uses the 0.5 threshold.
- JevBench blends public and sealed items and penalises a large public-to-sealed gap.
- JevBench ranks only systems under its cost and latency caps (2× Jev's).

## decider validation and held-out tasks

- **Accuracy:** the share of questions whose most likely option is the gold one.
- **ECE:** the same 10-bin ECE of the top answer's probability, over all questions.
- **Brier and NLL:** ms-swift's temperature-calibration log reports these on the validation set, with 2-fold cross-validated temperatures.

## Training loss: `distill_rps`

`--loss_type distill_rps` is ms-swift's `DistillRPSLoss` (`ms-swift/swift/loss/decision.py`). For each question, p is the model's distribution over the question's own options and t is the target (one-hot from the label, or a soft distribution):

```
loss = mean over questions of  CE(t, p)  +  0.5 · mean over questions of  RPS(t, p) · [question is a score question]

CE(t, p)  = − Σ_k t_k · log p_k                              (= KL(t ‖ p) + H(t): soft-target cross-entropy)
RPS(t, p) = Σ_{ℓ=0}^{K−2} (P_ℓ − T_ℓ)² / (K − 1)            P_ℓ = p_0 + … + p_ℓ, T_ℓ = t_0 + … + t_ℓ (cumulative)
```

- **CE** is the main, strictly proper term. Its only minimum is p = t (see the Notion analysis "Comparison of SFT and RL on this task").
- **RPS** compares *cumulative* distributions, so it cares how far the probability is from the right level, not only how much is on it. Example: a 0–4 scale with gold level 3, and 0.2 on level 3 in both cases:
  - 0.8 on the neighbouring level 2 gives RPS 0.16;
  - 0.8 on the far level 0 gives RPS 0.48;
  - both have the same CE (1.609).

  RPS is also strictly proper. Its normalised form is the nRPS in OpenDecisions' score calibration.
- Related ms-swift losses: `scoring` (CE only), `ce_rps` (CE + 0.5 · RPS without the 1/(K − 1) normalisation) and `smooth_brier` (label smoothing + Brier).
- After training, ms-swift fits a global temperature and a per-type temperature on the validation set by minimising Brier. That changes the probabilities but never the top answer.
