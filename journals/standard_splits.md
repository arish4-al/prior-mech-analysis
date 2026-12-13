# Standard splits

This catalog exists because earlier agents kept shipping the same splits with different trial tables, different places to drop the unbiased block, different strata, and different nulls. Those mismatches were already in the code when a job was submitted. Read this file before changing a split, a null, or a prior estimate, and check the rows that estimate actually sees. An older `manifold/res` or `res/new` file is not this standard until it is listed here and rerun.

Figure 2, Figure 4 prior, and the ITI split are the shuffle set. Alternative nulls are at the end.

## Subjective priors use the full session

Every subjective-prior estimate is computed on the full session. The analysis mask and the true-`probabilityLeft==0.5` drop happen after that estimate, on the samples that enter the split. This covers:

- The fixed α=0.2 labels, observed and on a Harris donor (`act_binary` in `choice_donors_standard.npy`). Bad trials, saturation-dropped trials, and the unbiased block stay in the kernel. The donor prior is that kernel, looked up onto the kept rows. It is not a second kernel on the kept choices, and it is not `choice_donors.npy`.
- The ActionKernel θ fit, when a sticky pseudo-session needs one. The fit rows are the session-loader table with `truncate_to_pass` off. The pickle is `manifold/actkernel_fits/{eid8}_fullsess`. A pickle fit on the masked or 0.5-dropped table is a different session.

The α=0.2 kernel uses `load_trials_and_mask` with `truncate_to_pass` left on, the same table as the observed labels. The sticky θ fit turns `truncate_to_pass` off, so a tail that fails the easy-trial criterion stays in the MCMC. Changing either table changes the estimate and every output that depends on it.

Before implementing or submitting, write down the splits, what is contrasted, the stratum, the window, and which rows the prior estimate sees. If that disagrees with this file, stop. These jobs are long. A finished `res_standard` file does not show that a new arm matches.

## Pipeline

Order, for every split in this catalog:

1. Action kernel (α=0.2) on the **full session** choice sequence. Bad trials, saturation-dropped trials, and true `probabilityLeft==0.5` stay in the EMA.
2. Then the existing bad-trial and saturation mask.
3. Then drop trials whose **true** `probabilityLeft` is 0.5. The kernel has already seen them.
4. `min_trials_per_side=5` on the two sides of the split, after that drop.
5. Plain within-stratum label shuffle, `nrand=2000`, except `act_block_only`, whose null is `generate_pseudo_blocks` (0.8/0.2 runs, same length as the kept trials, no t−1 lag). That null is the Figure 2, Figure 4, and ITI sections. The alternative-null section below keeps these labels and changes the null.

Outputs go to `manifold/res_standard` (and `_stream_acc` under it). Existing `manifold/res` and `res/new` files are left in place. Alternative nulls use the same directory with a suffix, so they do not replace `{split}.npy`.

Flag: `--standard-act-prior` on `scripts/run_goal2_splits.py`, or `STANDARD_ACT_PRIOR=1`. Default off, so other campaigns keep the masked-then-kernel path. Shuffle driver: `scripts/submit_standard_fig2_orcd.sh` (preset `standard`). Alternative nulls: `scripts/submit_standard_alt_nulls_orcd.sh`.

### Dropping the unbiased block

The drop does not move any remaining trial between act-prior sides. The kernel already ran on the full sequence, including the unbiased block, so a kept trial’s 0.8/0.2 label is fixed before the drop. Figure 2 strata are that binary act prior, plus stim side or choice side. They are not a true-block contrast, so removing true-0.5 trials only changes which trials enter the pools.

The drop is not a no-op on the pools. A true-0.5 trial would otherwise be scored on whichever act side the kernel assigned. After the overwrite, `probabilityLeft` is only 0.8 or 0.2, so a filter on the overwritten column would remove nothing. The drop uses the saved true block.

A trial with no choice (`0` or NaN) stays in the sequence and does not move the prior, matching IBL `ActionKernel`. A left choice steps the left prior up; a right choice steps it down. A bad trial that does have ±1 is updated from that choice. The standard path uses this through `_standard_act_pack` → `action_kernel_priors` on the full session, before the mask.

### No-choice and the bad-trial mask (2026-10-15)

`exclude_nochoice` is off in `load_trials_and_mask`. A choice of 0 is not itself a bad trial. On the alyx BWM trials table (295920 trials) there are no NaN choices; 1148 trials have `choice==0`. Of those, 1077 already fail the mask, mostly because `firstMovement_times` is missing. 71 pass `bwm_include`. On the sessions that contain those 71, treating them as a right step instead of a hold flips 33 of 21016 kept labels.

So a mask-first run barely sees no-choice trials, and the hold does not move its labels. The gap between a full-session kernel and a mask-first kernel is the bad trials that still have a ±1 choice: those update the full-session EMA and are skipped when the kernel runs after the mask (about 8.3% of kept biased ±1 labels).

Findling’s ephys fit (`prior-localization` `fit_session_ephys`) passes the full trial table into `ActionKernel`, then applies the mask only to the decoded samples. That mask uses `exclude_nochoice=True` and `max_rt=None` (no 2 s cap). Inside the kernel, NaN choices are turned into 0 and a 0 holds the prior. No-choice trials also drop out of the likelihood (`p=1`). They are not deleted before the update. Remaining differences: we use a fixed α=0.2 and then binarize ≥0.5 to 0.8/0.2; they fit α per session (median decay 5.45 trials) and decode the continuous prior (`binarization_value` null). Our mask still caps reaction time at 2 s.

## 2026-10-14 — Figure 2 (18 splits)

Not run yet. Submit with `scripts/submit_standard_fig2_orcd.sh` (plain shuffle, `res_standard`).

| Figure use | Splits | Align / window | What is contrasted | Stratum |
|---|---|---|---|---|
| a, early stim | `stim_block_l_act`, `stim_block_r_act` | stimOn, 0–80 ms | stim L vs R | act prior |
| b, during stim | `stim_choice_{r,l}_block_{r,l}_act` (4) | stimOn, 0–150 ms | stim L vs R | choice × act prior |
| b, around move | `stim_duringchoice_{r,l}_block_{r,l}_act` (4) | firstMovement, 150 ms before | stim L vs R | choice × act prior |
| c, during stim | `choice_duringstim_{r,l}_block_{r,l}_act` (4) | stimOn, 0–150 ms | choice L vs R | stim × act prior |
| c, around move | `choice_stim_{r,l}_block_{r,l}_act` (4) | firstMovement, 150 ms before | choice L vs R | stim × act prior |

Full names, in preset order:

- `stim_block_l_act`
- `stim_block_r_act`
- `stim_choice_r_block_r_act`
- `stim_choice_l_block_l_act`
- `stim_choice_r_block_l_act`
- `stim_choice_l_block_r_act`
- `stim_duringchoice_r_block_r_act`
- `stim_duringchoice_l_block_l_act`
- `stim_duringchoice_r_block_l_act`
- `stim_duringchoice_l_block_r_act`
- `choice_duringstim_r_block_r_act`
- `choice_duringstim_l_block_l_act`
- `choice_duringstim_r_block_l_act`
- `choice_duringstim_l_block_r_act`
- `choice_stim_r_block_r_act`
- `choice_stim_l_block_l_act`
- `choice_stim_r_block_l_act`
- `choice_stim_l_block_r_act`

## 2026-10-15 — Figure 4 prior (10 splits)

Same pipeline. Not run yet. The submit preset `standard` is these plus the 18 Figure 2 splits and `act_block_only`.

`prior_80ms` in the figure is the first 80 ms of the stim-side unsplit curves. The job is the full 0–150 ms split. There is no separate 80 ms window.

| Figure use | Splits | Align / window | What is contrasted | Stratum |
|---|---|---|---|---|
| prior_stim | `act_block_duringstim_{l,r}_choice_{l,r}_{f1,f2}` (4) | stimOn, 0–150 ms | act prior L vs R | choice × feedback |
| prior_choice | `act_block_stim_{l,r}_duringchoice_{l,r}_{f1,f2}` (4) | firstMovement, 150 ms before | act prior L vs R | stim × feedback |
| prior_80ms | `act_block_duringstim_l`, `act_block_duringstim_r` | stimOn, 0–150 ms (row uses 0–80 ms) | act prior L vs R | stim side |

- `act_block_duringstim_r_choice_r_f1`
- `act_block_duringstim_l_choice_l_f1`
- `act_block_duringstim_l_choice_r_f2`
- `act_block_duringstim_r_choice_l_f2`
- `act_block_stim_r_duringchoice_r_f1`
- `act_block_stim_l_duringchoice_l_f1`
- `act_block_stim_l_duringchoice_r_f2`
- `act_block_stim_r_duringchoice_l_f2`
- `act_block_duringstim_l`
- `act_block_duringstim_r`

## 2026-10-15 — intertrial prior (`act_block_only`)

Same pipeline. One split, no stim/choice stratum. stimOn window `[0.4, −0.1]` (400 ms to 100 ms before stimulus). The label is `priors[t]`, the action kernel of choices through trial t−1. There is no extra lag.

The null is `generate_pseudo_blocks` (`first5050=0`, length equal to the kept trials). This is the only split in the standard set that uses it. The other 28 permute the observed labels inside their stratum. This is the historical `{split}.npy` null, not the action-kernel `_pseudosession`.

- `act_block_only`

## 2026-10-15 — alternative nulls

Same label pipeline as the sections above. Not run yet. Driver: `scripts/submit_standard_alt_nulls_orcd.sh` (`ARM=sticky|harris_choice|harris_prior_stim|harris_prior_none|all`). `nrand=2000`. Files land in `manifold/res_standard` with the suffix below.

### Action-kernel pseudo-session + choice stickiness

The same splits as the Harris section below: 8 choice, 2 stim-side prior, 2 fully unsplit prior. Not the Figure 4 f1/f2 prior splits. Each null draw is a new pseudo-session (option 1): ActionKernel θ fit on the full session-loader table (bad trials, saturation-dropped trials, and the unbiased block included; `truncate_to_pass` off), then simulated choices on that full pseudo schedule (the 0.5 warm-up stays in the sequence), copy-last so the post-0.5 quintile mean run matches that session. Pickles are `manifold/actkernel_fits/{eid8}_fullsess`. A pickle fit on the masked analysis table is not reused. The act-binary is the α=0.2 kernel on that full pseudo, then the 0.5 trials are dropped, then the stratum is remade on the kept trials (stim × act prior for choice; stim side for the stim-stratum prior; none for the fully unsplit prior). Pseudo length starts at 1× the real kept session and grows up to 16× if the stratum is short. Suffix `_pseudo_strat_sticky`. Preset `standard_prior_sticky`. Runs without `--standard-act-prior` still cold-start the kernel after the drop.

### Harris session transplant

Unique donor draws, suffix `_harris_unique`. The donor bank is `manifold/choice_donors_standard.npy`: the kernel runs on the donor’s full session, then that split’s saturation mask, then the true-0.5 drop. Stim-aligned splits use the stim view; movement-aligned splits use the move view. `REBUILD_DONORS=1` rewrites the bank.

| Arm | Preset | Splits | What is contrasted | Stratum |
|---|---|---|---|---|
| choice | `standard_choice_harris` | the 8 `choice_*_act` splits | choice L vs R | stim × act prior |
| prior, stim | `standard_prior_harris_stim` | `act_block_duringstim_{l,r}` | act prior L vs R | stim side |
| prior, none | `standard_prior_harris_none` | `act_block_duringstim_fully_unsplit`, `act_block_duringchoice_fully_unsplit` | act prior L vs R | none |

Choice during stim is stimOn, 0–150 ms. Choice around movement is firstMovement, 150 ms before. Prior with a stim stratum is stimOn, 0–150 ms. Prior with no stratum is the same two windows: stimOn 0–150 ms, and firstMovement 150 ms before. Sticky uses these same windows and strata. Since 2026-11-01 the Figure 4 f1/f2 prior splits also have a sticky arm (`ARM=sticky_prior_f12`, option 1 + copy-last on the same 8 splits, stim × choice cell remade on the kept pseudo trials) and a Harris arm (`ARM=harris_prior_f12`, preset `standard_prior_harris_f12`), with the donor's full-session `act_binary` in the same stim × choice cell (stim view for stimOn splits, move view for firstMovement splits); see [alternative null fixes](alternative_null_fixes.md) 11-01c and 11-01d.

## 2026-10-19 — pseudo-session θ fit

The sticky ActionKernel θ fit was on the masked, true-0.5-dropped analysis table. That is not the Findling fit. It is now the full session-loader table, and the pickle directory is `{eid8}_fullsess`. Existing `_pseudo_strat_sticky` files were simulated from the masked-table θ and have to be rerun. Harris uses the α=0.2 full-session kernel, not this θ fit.

## 2026-10-16 — alternative figures

The 28 finished splits (everything except `act_block_only`) are enough for Figure 2 and Figure 4. The figures are the `res_standard` versions in openalyx `manifold/paper_figs/fig2/res_standard` and `paper_figs/fig4/res_standard`. The 80 ms stim×choice denominator and `prior_80ms` are prefixes of the 150 ms curves. Details in [paper main figures](paper_main_figures.md) (2026-10-16).

## 2026-10-26 — run status

Checked against local alyx `manifold/res_standard/` and `res_standard/new/`. The "Not run yet" lines above are out of date.

| set | status |
|---|---|
| Figure 2, 18 shuffle splits | done (`res_standard/`, Oct 16) |
| Figure 4 prior, 10 shuffle splits | done (`res_standard/`, Oct 16) |
| `act_block_only` | **not run** |
| Harris `_harris_unique`, 12 (8 choice, 2 stim-side prior, 2 fully unsplit prior) | done (`res_standard/new/`, Oct 19) |
| Sticky prior, 4 (2 stim-side, 2 fully unsplit) | in `res_standard/new/` (Oct 19 ~17:00). Unclear whether these used the `{eid8}_fullsess` θ fit: that code was committed Oct 20 00:54 and the files carry no provenance. Check the ORCD logs. |
| Sticky choice, 8 | **rerun needed**: only the Oct 16 copies exist, from the masked-table θ (10-19). |

Figures 2 and 4 need nothing beyond the 28 finished shuffle splits.

## 2026-12-13 — choice L vs R by contrast, no stratum (5 splits; wired, not run)

For the neural bound check in [RT by contrast](rt_by_contrast.md) 12-13d.
Preset `choice_unsplit_bycontrast`; plain shuffle; output
`res_standard/{split}.npy`.

| Splits | Align / window | What is contrasted | Contrast | Stratum |
|---|---|---|---|---|
| `choice_unsplit_duringchoice_{1.0,0.25,0.125,0.0625,0.0}` | firstMovement, 150 ms before | choice L vs R | \|c\| = shown side's contrast; at 0 both nominal sides | none |

Rows: move-saturation mask, then true 0.5 dropped (the standard rows; no
prior label is used), then the |c| filter, `min_trials_per_side=5`. Null:
permutation of the choice labels inside that |c| (no stratum), nrand 2000.
At |c| > 0 the split also contains the stimulus side.

Dry run: 7 local insertions, `SLURM_JOB_ID=test`, 0 HTTP requests; counts match
the cached trial tables. Stubbed `sbatch`: 20 shards and 5 finalize jobs.

## 2026-12-13 — act prior L vs R by contrast, early stim 0–80 ms (5 splits; wired, not run)

Question: is the early-stim prior effect different at low and high contrast?
The July per-contrast prior runs ([prior modulation by contrast](prior_modulation_by_contrast.md))
were not on the standard path: they used the masked-then-kernel act prior, the
choice × feedback (f1/f2) stratum, 0–150 ms, `res/new`, and no count matching.
Nothing in this catalog split the prior by contrast before this entry.

Preset `act_prior_bycontrast`; `--standard-act-prior`; output `res_standard/{split}.npy`.

| Splits | Align / window | What is contrasted | Contrast | Stratum | Null |
|---|---|---|---|---|---|
| `act_block_duringstim80_{l,r}_lowc` | stimOn, 0–80 ms | act prior L vs R | shown side \|c\| ∈ {0.0625, 0.125} | stim side | prior labels permuted within each \|c\| |
| `act_block_duringstim80_{l,r}_highc` | stimOn, 0–80 ms | act prior L vs R | shown side \|c\| ∈ {0.25, 1} | stim side | prior labels permuted within each \|c\| |
| `act_block_duringstim80_zeroc` | stimOn, 0–80 ms | act prior L vs R | \|c\| = 0, both nominal sides | none | plain permutation |

Rows: the standard pipeline (α=0.2 kernel on the full session → mask → drop
true 0.5), then the contrast filter, then `min_trials_per_side=5`, nrand 2000.

Count matching (low/high only): per insertion, stim side and prior side, both bins are
subsampled without replacement to min(n_low, n_high). This uses one seed per
eid × stim side, so the low and high splits see the same counts and the same
insertions pass `min5`. Usually the high bin is the one cut. In
`56956777_probe00` stim L, the prior-R side is cut to 10 in both bins (low had 12).
c = 0 is not matched to anything.

The window is a real 0–80 ms window (`SHORT_DURINGSTIM_WINDOW_S`), not the
prefix of a 150 ms run, so p and amplitude come from 80 ms only.

Dry run (scratch copy of the 7 local insertions, `SLURM_JOB_ID=test`,
`BLOCK_ALYX=1`, nrand 20):
- 0 HTTP requests.
- `--list-splits` gives the 5 names, all with window [0, 0.08], and none of them parses as a trailing contrast.
- Counts match a direct recount from the cached tables. For `56956777_probe00`, prior L/R is 20/10 in stim L (both bins) and 11/32 in stim R (both bins); c = 0 is 8/9.
- The low and high splits always had equal counts, and failed `min5` together (`4364a246` stim L: 26/4).
- Each null draw kept the number of prior-L labels at every \|c\| (200 draws).
- The run stopped at the 8th insertion because its spikes are not on disk (`ALFObjectNotFound`), as designed for offline jobs.

Stubbed `sbatch` (`PRESET=act_prior_bycontrast`, `submit_standard_fig2_orcd.sh`): 20 shard jobs and 5
finalize jobs, all `mit_preemptable --requeue`, `STANDARD_ACT_PRIOR=1`.

These splits raise if `--session-shuffle-null` or an action-kernel null is set: those paths return before the contrast bins and the count matching.
Committed alone, without other sessions' uncommitted edits to `block_analysis_allsplits.py` and `run_goal2_splits.py`, and tested that way: HEAD plus these changes only, in an exported tree. The counts matched the working-tree run, there were 0 HTTP requests, and finalize pooled 6 / 7 / 6 / 7 / 5 insertions (l_lowc, r_lowc, l_highc, r_highc, zeroc). HEAD's `submit_standard_fig2_orcd.sh` with stubbed `sbatch`: 25 jobs, `--partition=mit_preemptable --requeue`.
