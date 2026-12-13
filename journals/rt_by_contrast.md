# RT and prior use by contrast (model vs data)

**Goal.** Explain why the Figure 5 model's act-prior behaviour is wrong at low
contrast, and decide what to make contrast-dependent in the next fit.
Behaviour stays held out of the fit loss.

Related: [prior/RT gaps](modeling_details_prior_rt_gaps.md) (09-09 – 09-17,
incongruent RT shape on regular s101/s12), [Stage B variants](stage_b_fit_variants.md)
2026-11-17 (Figure 5 model), [integ opt2](integ_opt2_prior_sensory_fit.md) 10-29h
(steep RT vs contrast at the 2.083 ms step).

## Key issues (compact)

1. **Model RT vs contrast is too steep.** The model is too slow at |c| ≤ 0.0625 and
   too fast at c = 1. Seen on every fit since 09-09.
2. **c = 0 mean RT +75 ms. The cause is the missing fast responses, not the tail.**
   - The data's median is 0.20 s; the model's is 0.34 s.
   - About half of the data's c = 0 trials go by 0.2 s; about 11% of the model's do.
   - The model never responds before about 0.12 s.
3. **The tail is the same in model and data.** After about 0.3 s both commit at a
   roughly constant rate (model 1.5–1.9 /s, data 1.1–1.4 /s), which gives an
   exponential tail. Far quantiles: data q95 1.52 s, model 1.37 s.
4. **Model tail mechanism.**
   - At c = 0, stimulus noise alone drives the decision value.
   - Adaptation turns the onset burst into a steady low-noise state. The spread of
     S_L − S_R is 0.40 at 80 ms and 0.17 from about 150 ms.
   - The decision value then wanders between ±0.3 and ±0.5.
   - A trial commits when an excursion past θ_d = 0.48 coincides with S pointing
     against the prior: 97% of c = 0 commits happen at θ_d, in every RT bin.
   - The prior start bias does not set the timing: |P_L − P_R| ≈ 0.002 at onset,
     the same in every RT quintile.
5. **The model uses the prior a little too much at c = 0.**
   - With labels matched (α = 0.2 kernel on model choices), 77% of model choices go
     to the prior side, against 72% in the data. Incongruent % correct: model 25,
     data 32.
   - Of the plotted 10-point incongruent gap, 3 points come from Figure 5 labelling
     model trials by the sign of the internal P.
   - Prior-following is flat across RT quintiles (74–82%), so it is not tied to slow
     trials.
6. **The 09-11e explanation doesn't hold for s89.** That entry said S ≈ 0 at c = 0,
   so every c = 0 trial uses θ_c. In s89, θ_c is active on only 71% of steps and
   almost no commit goes through it. s101 is unchecked.
7. **The data's fast responses look contrast-independent.** The data q10 is
   0.102–0.106 s at every contrast. That points to responses set off by stimulus
   onset, or anticipatory moves, which no model parameter produces at c = 0.

8. **In the data the prior effect depends on time, not contrast (12-13c).** The
   fastest trials carry the most prior (log-odds 1.1–1.2 at every contrast); slower
   trials 0.6–0.85. The prior hardly moves RT (≤ 13 ms). So contrast-dependent prior
   modulation is not supported; the model's θ_c ≠ θ_d slowing (±60 ms) is too large.

## 2026-12-13 — c = 0 RT distribution, labels, mechanism (Figure 5 s89)

**Model.** `stageB_hold_newSbin56_mpre3_meancell_integ_opt3_latemean_gs0dm0di0` s89
(Figure 5 since 11-17):
- prior parameters: g_i 19, d_s 5.3, d_i = d_m = g_s = 0, θ_c 0.770, θ_d 0.477;
- dynamics: linear, `internal_noise` 1.0 on the stimulus only, no `m_sigma`,
  no `thr_temp`; dt 2.0 ms (step = 2.083 ms of data).

Behaviour cache: the run's `psychometric_model_vs_data_actprior/combined_results.npy`
(10 × 20 blocks, seed 12345). Traces: 6 fresh sessions (seeds 12345–12350, numba).
Data: `bwm_tables/trials.pqt`, `bwm_include`, BWM mask (RT 0.08–2 s), 0.5 blocks
dropped. Act-prior table: `behavior_actprior.npy` (08-29; kernel after the mask
and the 0.5 drop, not on the full session).

**RT quantiles (s).**

| \|c\| | source | n | q10 | q25 | median | q75 | q90 | q95 | mean | share > 0.6 s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | data | 17,897 | 0.106 | 0.135 | 0.203 | 0.502 | 1.162 | 1.521 | 0.417 | 0.22 |
| 0 | model | 1,070 | 0.154 | 0.190 | 0.335 | 0.694 | 1.065 | 1.373 | 0.492 | 0.29 |
| 0.0625 | data | 35,203 | 0.106 | 0.135 | 0.195 | 0.354 | 0.839 | 1.294 | 0.345 | 0.15 |
| 0.0625 | model | 2,266 | 0.148 | 0.181 | 0.296 | 0.560 | 0.876 | 1.105 | 0.425 | 0.22 |
| 0.125 | data | 36,890 | 0.106 | 0.135 | 0.180 | 0.260 | 0.549 | 0.958 | 0.280 | 0.09 |
| 0.125 | model | 2,138 | 0.144 | 0.173 | 0.235 | 0.402 | 0.609 | 0.805 | 0.328 | 0.10 |
| 0.25 | data | 38,370 | 0.106 | 0.130 | 0.164 | 0.213 | 0.375 | 0.668 | 0.235 | 0.06 |
| 0.25 | model | 2,255 | 0.140 | 0.158 | 0.196 | 0.271 | 0.372 | 0.434 | 0.231 | 0.01 |
| 1 | data | 40,550 | 0.102 | 0.121 | 0.146 | 0.182 | 0.250 | 0.383 | 0.186 | 0.03 |
| 1 | model | 2,271 | 0.104 | 0.118 | 0.133 | 0.152 | 0.175 | 0.194 | 0.138 | 0.00 |

**c = 0 by prior label.** "Follow" = the choice is on the prior side.

| label | % correct, congruent | % correct, incongruent | % follow | RT, follow | RT, against |
|---|---|---|---|---|---|
| data, α = 0.2 kernel | 74.1 | 31.8 | 72.2 | 0.405 | 0.449 |
| model, internal P sign (as in Figure 5) | 79.2 | 21.6 | 78.9 | 0.481 | 0.533 |
| model, α = 0.2 kernel on model choices | 78.3 | 24.8 | 77.4 | — | — |
| model, true block | 73.6 | 22.8 | 74.4 | — | — |

Label agreement on model trials: P sign vs kernel 94%, either vs true block 86%.

**Commit rate at c = 0** (commits per second per undecided trial):

| window (s) | 0.08–0.12 | 0.12–0.16 | 0.16–0.20 | 0.2–0.3 | 0.3–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1.0 | 1.0–1.4 |
|---|---|---|---|---|---|---|---|---|---|
| data | 4.3 | 5.9 | 4.9 | 2.8 | 1.9 | 1.4 | 1.2 | 1.1 | 1.2 |
| model | 0 | 2.9 | 4.6 | 2.5 | 2.0 | 1.8 | 1.5 | 1.9 | 1.6 |

**Mechanism checks (model, 671 c = 0 trials).**
- **RT quintiles:** median RT 0.15 / 0.21 / 0.33 / 0.57 / 1.08 s. Across them, at onset
  |ΔP| = 0.002 and the prior-signed decision value is 0.04, the same in every
  quintile (Spearman with RT 0.015).
- **Threshold in use:** the share of pre-commit steps with S·P ≥ 0 (θ_c in use) is
  0.85 → 0.55 from fastest to slowest quintile; mean 0.71 at c = 0, 0.81 at c = 1.
- **Which threshold commits:** 97% of c = 0 commits happen at θ_d (|action| < θ_c).
  Every commit at θ_c goes to the prior side; 76% of θ_d commits do.

**Figures** (s89 run dir `psychometric_model_vs_data_actprior/`):
- `c0_prior_label_rt_check.{png,svg}`: % correct under each labelling, RT by follow /
  against, follow rate by RT quintile;
- `rt_hist_by_contrast.{png,svg}`: RT histograms model vs data at |c| = 0, 0.0625, 1;
- `c0_rt_tail_mechanism.{png,svg}`: commit rate, spread of S_L − S_R over time,
  8 slow trials against θ_c / θ_d.

Scratch scripts: `c0_labels.py`, `rt_dist.py`, `sim_traces.py`, `tail_fig.py`
(session scratchpad; not kept).

**Caveats.** One fit, 6–10 sessions. The data pools mice with different speeds, and
that mixing alone lengthens a tail. The data kernel is not on the full session.

## 2026-12-13b — plan: contrast-dependent fit (not set up)

**Question.** Which parameters should depend on contrast: the prior modulation
(g / d), the commit thresholds (θ_c, θ_d), or neither? The data must decide this
first. The fit loss stays neural only (traj + prior + `L_S`); behaviour is a
held-out check.

**What each option predicts.**

| change | what it does in the model | behaviour signature | neural signature |
|---|---|---|---|
| θ_c(c), θ_d(c) | moves the commit point per contrast; speed vs accuracy per contrast | RT quantiles stretch or shrink by contrast, with % correct moving the other way at fixed drift. The con / inc RT gap depends on θ_c − θ_d per contrast | M distance at movement onset changes with contrast; stim-aligned trajectories are unchanged until commit |
| prior mod g(c) / d(c) | changes how much P enters S / I / M per contrast | prior bias in choice (follow rate, con − inc % correct) changes with contrast beyond what a fixed offset predicts | prior distance (S / I / M) depends on contrast at fixed time |
| neither, add a fast onset-triggered component | — | a contrast-independent leading edge (data q10 ≈ 0.105 s at every c) | — (behaviour only) |

**Simulator status.**
- **Thresholds:** already looked up per contrast (`action_thresholds['concordant'][c]`,
  numba `theta_c_tr`). Only the fit packing ties them (`fit_weights._unpack_log_params_weights_v2`,
  2 θ in the `joint21` layout). A per-contrast θ needs a new layout:
  - full: +8 parameters (5 contrasts × 2);
  - parametric: θ(c) = θ₀ + θ₁·h(c), +2.
- **Prior gains / offsets:** scalars in `set_model_parameters` and the numba kernel.
  Per-contrast g / d need a per-trial array in the kernel, the numpy and torch paths,
  and a parity check (`fit-speedups` rule).

**Data checks first** (behaviour from `trials.pqt`, plus the existing neural tables;
no new splits). Each is set against the Figure 5 model's cached trials with matched
α = 0.2 labels.
1. **Prior bias by contrast.** For each |c|: follow rate, con − inc % correct, and a
   per-contrast logistic choice bias (prior term) vs contrast. A fixed offset predicts
   a bias that shrinks as stimulus drift grows. A contrast-dependent gain predicts a
   different curve.
2. **RT shape by contrast.** Quantiles q10–q90 and commit rates per |c|, split
   con / inc and correct / error.
   - Threshold changes scale the body and the tail together.
   - A contrast-independent leading edge points to a separate fast process.
3. **Speed vs accuracy within each contrast.** % correct by RT quintile per |c|.
   Opposite slopes at low vs high c are the usual sign of contrast-dependent
   urgency or threshold.
4. **Neural end-of-decision level.** Movement-aligned I / M at −0 ms by contrast,
   from the 09-09g insertion-cache I / M RMS (`build_mean_data_im_from_cache.py`,
   already by contrast). A contrast-independent level supports a fixed bound. The
   09-11 residuals already hint that M at movement grows with contrast (data choice
   residual c = 1 1.25 vs c = 0.0625 0.98 of model): check with the right
   baseline.
5. **Neural prior by contrast.** Not available: the standard prior splits pool
   contrasts (contrast-matched null), and `manifold/res/stim_<c>` contrasts stimulus
   side, not prior. A prior split with a contrast stratum would be a new ORCD split.
   Only if checks 1–4 point to prior modulation.

**Risks.**
- **Identifiability:** with behaviour out of the loss, θ(c) is seen only through
  commit truncation of the trajectories. It may not be identifiable from the neural
  targets. Check on a smoke fit (does θ(c) move from its start?) before any campaign.
- **Earlier evidence against two moves:**
  - 09-09e: a higher θ_d at low c makes the mid-contrast overshoot worse; the data
    want the opposite slope.
  - 09-11d: boosting low-c M flattens RT and hurts incongruent RT.
- **Missing fast responses:** neither change creates fast c = 0 commits without a
  fast drive at onset.

**Decision needed.** Run checks 1–3 (laptop, behaviour only) and 4 (existing
tables), then pick θ(c), g(c) / d(c), or a fast-component change.

## 2026-12-13c — data checks 1–4 (behaviour and existing neural tables)

**Inputs.**
- **Data:** `bwm_tables/trials.pqt`, `bwm_include`, 459 sessions, 168,840 trials.
  The α = 0.2 kernel is computed on the **full session**, then the BWM mask
  (RT 0.08–2 s), then the 0.5 blocks are dropped (standard-splits order).
- **Model:** Figure 5 s89 behaviour cache (10,000 trials), kernel on model choices.
- **Prior weight:** the log-odds coefficient of the prior label in
  logit P(left) = a + b_stim·stim side + b_prior·prior side, fit per |c|
  (stim term absent at c = 0; c = 1 not fit, because the model is 100% correct there).
- **CIs:** bootstrap over sessions for data, over trials for model.
- Figure: s89 run dir `psychometric_model_vs_data_actprior/contrast_dependence_checks.{png,svg}`.

**Check 1 — prior bias by contrast.**

| \|c\| | data: prior weight, pooled [95% CI] | data: with session intercepts | model: prior weight [95% CI] | con − inc % correct, data / model |
|---|---|---|---|---|
| 0 | 0.97 [0.93, 1.01] | 0.95 | 1.24 [1.11, 1.37] | 42.7 / 53.9 |
| 0.0625 | 0.83 [0.79, 0.87] | 0.76 | 1.18 [1.06, 1.31] | 33.3 / 35.2 |
| 0.125 | 0.81 [0.77, 0.85] | 0.71 | 0.89 [0.73, 1.08] | 20.0 / 12.9 |
| 0.25 | 0.84 [0.77, 0.90] | 0.71 | 0.91 [0.59, 1.32] | 9.6 / 3.4 |
| 1 | — | — | — | 2.8 / 0.0 |

- **Data:** the prior weight is nearly constant across contrast (0.71–0.84 for
  c > 0) and about 0.15–0.25 higher at c = 0.
- **Model:** too much prior at c = 0 and 0.0625 (1.2 vs 0.8–1.0); about right
  from 0.125.
- **At c = 1:** the data keeps a small prior effect from lapses (incongruent 96.6%
  correct); the model has none.

**Check 2 — RT by contrast × congruence × outcome.**
- **Data leading edge:** q10 is 0.096–0.113 s in every contrast and every
  congruent/incongruent × correct/error cell.
- **Prior effect on RT:** almost none in the data. Median incongruent minus
  congruent: −1, +7, +11, +13, +13 ms at |c| = 0 … 1. Model: −13, **+62**, **+58**,
  +15, −17 ms.
- **Error vs correct medians:** data errors are as slow or slower (−5 to +29 ms),
  with long tails at every contrast (error q90 1.0–1.2 s even at c = 1). Model
  errors at 0.0625–0.25 are fast (−49 to −74 ms vs correct).
- **Tail:** in the data, the correct-trial tail shrinks with contrast (q90 1.10 →
  0.24 s); the error tail does not.

**Check 3 — prior and stimulus weight by RT quintile within each contrast.**

| prior weight, RT quintile 1 → 5 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| data c = 0 | 1.22 | 1.08 | 0.89 | 0.82 | 0.85 |
| data c = 0.0625 | 1.14 | 0.96 | 0.74 | 0.61 | 0.73 |
| data c = 0.125 | 1.10 | 0.88 | 0.68 | 0.63 | 0.74 |
| data c = 0.25 | 1.13 | 0.90 | 0.64 | 0.81 | 0.71 |
| model c = 0 | 1.26 | 1.32 | 1.59 | 1.03 | 1.10 |
| model c = 0.0625 | 1.05 | 1.23 | 1.20 | 1.76 | 1.09 |
| model c = 0.125 | 1.14 | 0.57 | 0.77 | 1.24 | 1.55 |

Data SE ≈ 0.03–0.07; model SE 0.12–0.5 (c = 0.25 not shown; the model separates
perfectly there).
- **Data:** the fastest trials carry the most prior, at the same level at every
  contrast (1.10–1.22). The prior weight falls to 0.6–0.85 by quintile 3 and
  stays there.
- **Data stimulus weight:** rises from fast to mid quintiles, then drops in the
  slowest quintile (e.g. c = 0.25: 2.62, 3.09, 3.54, 3.48, 2.06). The slowest
  trials look partly disengaged.
- **Model:** the prior weight does not fall with RT, and the stimulus weight
  rises all the way through the slowest quintile.

**Check 4 — I/M at movement by contrast.**
- **Source:** `alyx/manifold/mean_data_im_from_cache/mean_data_results_by_contrast.npy`
  (09-10, 594 insertions; Sept I 60 / M 23 lists, not opt3; RMS of choice-L/R cell
  means, not a choice distance).

  | | c = 0 | 0.0625 | 0.125 | 0.25 | 1 |
  |---|---|---|---|---|---|
  | I rise, −150 → 0 ms | 0.34 | 0.36 | 0.40 | 0.44 | 0.54 |
  | M rise, −150 → 0 ms | 0.66 | 0.70 | 0.72 | 0.80 | 0.96 |
  | M at movement | 3.85 | 3.78 | 3.80 | 3.88 | 4.00 |

  c = 0 sits about +0.09 higher already at stimulus onset (noise from fewer trials).
- **Inconclusive.** At c = 1 the median RT is 0.146 s, so the −150 ms window
  starts at stimulus onset and the rise includes the stimulus response. RMS is not
  a decision variable. A fair test needs a choice L − R distance aligned to
  movement, by contrast and RT-matched: a new split.

**What this says about the fitting plan.**
- **Prior modulation:** the data's prior effect depends on **time in the trial**
  (strongest on the fastest trials, the same at every contrast), not on contrast.
  Within each RT quintile the prior weight is about the same at every contrast.
  Contrast-dependent g / d is not supported. The model's excess at low contrast
  is a dynamics problem (its prior keeps acting late), not a missing contrast
  term.
- **Concordant/discordant thresholds:** the data show almost no prior effect on RT
  (≤ 13 ms). The model's θ_c ≠ θ_d produces ±60 ms and fast prior-driven errors.
  This argues for a smaller θ_c − θ_d gap, not a contrast-dependent one. Test 4
  kept two thresholds on neural-loss grounds.
- **θ(c):** not ruled in or out by checks 1–3; check 4 needs a new split. The
  contrast-independent leading edge and the slow-error tails point to
  components a θ(c) cannot produce:
  - a fast response set off by stimulus onset (or anticipatory), which carries
    the strongest prior weight;
  - slow, partly disengaged trials.
- **Caveat:** the model is one fit, with few trials per quintile at c ≥ 0.125.
  The data pool sessions; with session intercepts the data prior weight drops by
  0.0–0.13 and keeps its shape.

## 2026-12-13d — check 4 set up: choice L − R distance by contrast in the fit's I / M sets (wired, not run)

**Aim.** Test for a contrast-independent bound in the neural data. If I/M
commit at a fixed bound, their choice L − R distance at movement onset should
be the same at every |c|.

**What the fit uses** (for comparison; the new split is not a fit target).
- Region sets: I (84 regions) and M (31) from
  `fit_targets_integ/opt3_latemean/regions.json`, the set s89 was fit on.
- Quantity: the RMS over all cells of the set, **per choice**, not an L − R
  distance (`build_fit_traj_targets_from_cache.py`).
- Keys: stim side × act prior × choice. The loss averages the 4 stim × prior
  keys at each choice (`model_functions._data_mean_and_baseline`).
- Windows: 0–200 ms after stimOn, and 150 ms before firstMovement (72 bins).
- Rows: the standard rows (full-session α = 0.2 kernel, mask, true 0.5 dropped).

**New splits** (`choice_unsplit_duringchoice_{c}`, preset
`choice_unsplit_bycontrast`, 5 splits). Catalog entry in
[standard splits](standard_splits.md) 2026-12-13.

| Setting | Value |
|---|---|
| Contrasted | choice L (1) vs choice R (−1) |
| Contrast | one \|c\| per split (1, 0.25, 0.125, 0.0625, 0); \|c\| = the shown side's contrast; at 0 both nominal sides pool |
| Stratum | none (stim side, act prior and feedback pooled) |
| Window | firstMovement, 150 ms before (the fit's choice window) |
| Rows | standard: move-saturation mask, true 0.5 dropped, ≥ 5 trials per side per insertion |
| Null | plain permutation of the choice labels within that \|c\|, nrand 2000 |

**Set curve.** `scripts/plot_choice_unsplit_bycontrast_im.py` pools the
per-region `regde` over each set, weighting by cell count:
D(t) = sqrt(Σ nclus · regde² / Σ nclus). The noise-corrected curve is the
signed sqrt of D_real² − mean_null D². The class counts are fixed under the
shuffle, so the null mean is the noise floor for that contrast's trial counts.
Readouts per set × |c|:
- the corrected value in the last 10 ms (onset) and the first 10 ms;
- the window mean, with p on the window mean.

Outputs go to `res_standard/choice_unsplit_bycontrast/` (CSV, PNG, SVG).

**Caveats, known before running.**
- At |c| > 0 choice follows the stimulus on most trials, so the distance also
  contains the stimulus side. At c = 0 it is pure choice.
- Not RT-matched. At c = 1 the median RT is 0.146 s, so for about half the
  trials the −150 ms window starts before stimulus onset.

**Dry run** (local scratch ONE cache, `SLURM_JOB_ID=test`, `BLOCK_ALYX=1`,
the 7 local insertions, nrand 20):
- All 5 splits ran in 58 s with **0 HTTP requests**. One c = 0 insertion was
  skipped (4 / 7 trials).
- Per-side counts match a direct recount from the cached move-mask trial
  tables after dropping 0.5 (e.g. `56956777_probe00`: 20/41, 12/35, 12/24,
  22/17, 11/6).
- The real insertion cache was unchanged (mtimes).
- The pooling script ran on the output. At 7 insertions every curve is noise,
  but the null floor already rises from 0.89 (c = 1) to 1.54 (c = 0) in I with
  the smaller trial counts, which is why the corrected curve is the readout.
- Stubbed `sbatch` (`PRESET=choice_unsplit_bycontrast`): 20 shard jobs and
  5 finalize jobs, all with `STANDARD_ACT_PRIOR=1`, the plain shuffle and
  `DEBIAS_EUC=0`. Alyx requests: 0 per job × 25 jobs = 0.

**Submit on ORCD** (after the three files are on `main` there):
`PRESET=choice_unsplit_bycontrast bash scripts/submit_standard_fig2_orcd.sh`.
Then copy `res_standard/choice_unsplit_duringchoice_*` back and run
`python scripts/plot_choice_unsplit_bycontrast_im.py`.

## 2026-12-13e — start-aligned I/M curves by contrast: the fixed-threshold model already fans out

Question: if the per-contrast I/M curves are aligned to the same start, do they show a
contrast-dependent bound, and has the fit already used that?

**The fit does not see I/M by contrast.**
- `loss_weights_core_v2` reads `mean_data_results.npy`. Its I/M keys are
  stim × act prior × choice, pooled over contrast. Only S is fit per contrast.
- s89 has one θ_c and one θ_d, shared by every contrast.
- The loss compares the data's set RMS minus its value at stimulus onset with the
  model's chosen − other unit (`_data_mean_and_baseline`, pre-action window).

**Data vs model, same alignment (minus the value at stimulus onset), value in the last
10 ms before movement / commit.**
- Data: `mean_data_results_by_contrast.npy` (September lists, 594 insertions).
- Model: s89, 6 sessions, own stimuli.

| | 0 | 0.0625 | 0.125 | 0.25 | 1 |
|---|---|---|---|---|---|
| data I | 0.37 | 0.39 | 0.42 | 0.47 | 0.55 |
| model I | 0.27 | 0.28 | 0.30 | 0.34 | 0.47 |
| data M | 0.74 | 0.76 | 0.78 | 0.85 | 0.99 |
| model M | 0.61 | 0.63 | 0.65 | 0.73 | 0.86 |
| model mean \|action\| at commit | 0.56 | 0.58 | 0.59 | 0.63 | 0.71 |

Relative to c = 0, the c = 1 end value is data 1.48 / model 1.71 for I, and
data 1.33 / model 1.41 for M. Figures:
- `alyx/manifold/mean_data_im_from_cache/im_rms_by_contrast_alignment.{png,svg}`
  (data raw, aligned to stimulus onset, aligned to the start of the window);
- s89 `psychometric_model_vs_data_actprior/im_premove_by_contrast_model_vs_data.{png,svg}`.

**Reading.**
- Aligned at stimulus onset (or at the window start), the data curves overlap until
  about −40 ms. They then fan out in contrast order.
- The fixed-θ model fans out the same way and by a similar amount. More commits
  land at the higher θ_c at high contrast (mean |action| at commit 0.56 → 0.71), and
  the stronger input pushes the units further.
- So the start-aligned fan-out is not evidence for θ(c). A model with
  contrast-independent θ_c / θ_d already produces it.
- In the raw data the end values are close (M 3.78–3.99, with c = 0 inflated
  by noise at every time point). The I list also holds visual regions (VISp, LGd,
  LP, SCs), whose stimulus response falls in the last ~50 ms on fast c = 1 trials.
- Caveats: RMS and chosen − other are different quantities; September lists, not
  opt3; 6 model sessions.
- For check 4 (12-13d), the choice L − R result should be compared with this
  model's per-contrast prediction, not with a flat line.
