#!/usr/bin/env python
"""
Run Goal 2 BWM pipeline (insertion cache + stream_pool) for an explicit split list.

  python scripts/run_goal2_splits.py --preset stimOn_times_act
  python scripts/run_goal2_splits.py --preset act_block_harris_unsplit --list-splits
  python scripts/run_goal2_splits.py --preset act_block_harris_fully_unsplit --list-splits
  python scripts/run_goal2_splits.py --preset bayes_block_harris_local --list-splits
  python scripts/run_goal2_splits.py --preset stim_duringstim_bayes --list-splits
  python scripts/run_goal2_splits.py --preset choice_lr_session_null_bayes_duringstim --list-splits
  python scripts/run_goal2_splits.py --preset act_block_excl_sticky --list-splits
  python scripts/run_goal2_splits.py --preset goal3_c0_choice
  python scripts/run_goal2_splits.py --preset goal3_duringstim_act --contrasts 0.0 0.125 1.0
  python scripts/run_goal2_splits.py --preset goal3_duringstim_act --list-splits
  python scripts/run_goal2_splits.py --splits act_block_duringstim_l --shard-idx 0 --n-shards 4
  python scripts/run_goal2_splits.py --finalize-only --splits act_block_duringstim_l
  python scripts/run_goal2_splits.py --cache-only
  python scripts/run_goal2_splits.py --build-choice-donors
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import block_analysis_allsplits as ba  # noqa: E402
from one.api import ONE  # noqa: E402


RUN_ALIGN = {
    'stimOn_times': [
        'act_block_duringstim_r_choice_r_f1',
        'act_block_duringstim_l_choice_l_f1',
        'act_block_duringstim_l_choice_r_f2',
        'act_block_duringstim_r_choice_l_f2',
    ],
    'stimOn_times1': [
        'block_duringstim_r_choice_r_f1',
        'block_duringstim_l_choice_l_f1',
        'block_duringstim_l_choice_r_f2',
        'block_duringstim_r_choice_l_f2',
    ],
    'firstMovement_times': [
        'act_block_stim_r_duringchoice_r_f1',
        'act_block_stim_l_duringchoice_l_f1',
        'act_block_stim_l_duringchoice_r_f2',
        'act_block_stim_r_duringchoice_l_f2',
    ],
    'firstMovement_times1': [
        'block_stim_r_duringchoice_r_f1',
        'block_stim_l_duringchoice_l_f1',
        'block_stim_l_duringchoice_r_f2',
        'block_stim_r_duringchoice_l_f2',
    ],
}

BAYES_ALIGN = {
    'stimOn_times': [
        'bayes_block_duringstim_r_choice_r_f1',
        'bayes_block_duringstim_l_choice_l_f1',
        'bayes_block_duringstim_l_choice_r_f2',
        'bayes_block_duringstim_r_choice_l_f2',
    ],
    'firstMovement_times': [
        'bayes_block_stim_r_duringchoice_r_f1',
        'bayes_block_stim_l_duringchoice_l_f1',
        'bayes_block_stim_l_duringchoice_r_f2',
        'bayes_block_stim_r_duringchoice_l_f2',
    ],
}

# Choice L vs R under fixed stim×block (Harris session-permutation null).
CHOICE_DURINGCHOICE = [
    'choice_stim_r_block_r',
    'choice_stim_l_block_l',
    'choice_stim_r_block_l',
    'choice_stim_l_block_r',
]
CHOICE_DURINGCHOICE_ACT = [
    'choice_stim_r_block_r_act',
    'choice_stim_l_block_l_act',
    'choice_stim_r_block_l_act',
    'choice_stim_l_block_r_act',
]
CHOICE_DURINGSTIM = [
    'choice_duringstim_r_block_r',
    'choice_duringstim_l_block_l',
    'choice_duringstim_r_block_l',
    'choice_duringstim_l_block_r',
]
CHOICE_DURINGSTIM_ACT = [
    'choice_duringstim_r_block_r_act',
    'choice_duringstim_l_block_l_act',
    'choice_duringstim_r_block_l_act',
    'choice_duringstim_l_block_r_act',
]
# Figure 2 act-prior splits. Must match analysis_functions.run_align.
# stim_duringstim_short_act is not in this standard set.
FIG2_STIM_DURINGSTIM1_ACT = [
    'stim_block_l_act',
    'stim_block_r_act',
]
FIG2_STIM_DURINGSTIM_ACT = [
    'stim_choice_r_block_r_act',
    'stim_choice_l_block_l_act',
    'stim_choice_r_block_l_act',
    'stim_choice_l_block_r_act',
]
FIG2_STIM_DURINGCHOICE_ACT = [
    'stim_duringchoice_r_block_r_act',
    'stim_duringchoice_l_block_l_act',
    'stim_duringchoice_r_block_l_act',
    'stim_duringchoice_l_block_r_act',
]
FIG2_STANDARD = (
    FIG2_STIM_DURINGSTIM1_ACT
    + FIG2_STIM_DURINGSTIM_ACT
    + FIG2_STIM_DURINGCHOICE_ACT
    + CHOICE_DURINGSTIM_ACT
    + CHOICE_DURINGCHOICE_ACT
)
# Figure 4 prior rows. prior_80ms is the first 80 ms of the unsplit duringstim
# curves, not a separate window. See journals/standard_splits.md.
FIG4_PRIOR_DURINGSTIM = list(RUN_ALIGN['stimOn_times'])
FIG4_PRIOR_DURINGCHOICE = list(RUN_ALIGN['firstMovement_times'])
FIG4_PRIOR_UNSPLIT_STIM = [
    'act_block_duringstim_l',
    'act_block_duringstim_r',
]
FIG4_PRIOR = (
    FIG4_PRIOR_DURINGSTIM
    + FIG4_PRIOR_DURINGCHOICE
    + FIG4_PRIOR_UNSPLIT_STIM
)
# ITI prior L vs R, no stim/choice stratum. Window is stimOn [−400, −100] ms.
# Null is generate_pseudo_blocks (the only standard split that uses it).
ITI_ACT = ['act_block_only']
STANDARD_SPLITS = list(FIG2_STANDARD) + list(FIG4_PRIOR) + ITI_ACT
# True-block versions of the Figure 2 and Figure 4 standard splits: same
# names without the act tag, same rows, labels are the task probabilityLeft.
# The ITI split is separate (ITI_TRUE).
FIG2_STANDARD_TRUE = [s[:-len('_act')] for s in FIG2_STANDARD]
FIG4_PRIOR_TRUE = [s[len('act_'):] for s in FIG4_PRIOR]
STANDARD_TRUE_SPLITS = FIG2_STANDARD_TRUE + FIG4_PRIOR_TRUE
# True-block ITI prior L vs R: the window before stimOn[t] is labelled with
# the previous kept trial's block. Null is lagged generate_pseudo_blocks.
ITI_TRUE = ['block_only']
# Bayes-optimal versions of the Figure 4 prior splits and the ITI split, on
# the standard rows. Bayes prior on the full session's stimulus sides, then
# mask, then drop true 0.5, min5. Plain within-stratum shuffle for the 10
# prior splits. bayes_block_only's standard null is the Bayes pseudo-session
# (ARM=pseudo_prior_iti_bayes in submit_standard_alt_nulls_orcd.sh), not the
# generate_pseudo_blocks file a plain PRESET=iti_bayes run would write.
# Run with --standard-act-prior; writes res_standard.
FIG4_PRIOR_BAYES = ['bayes_' + s[len('act_'):] for s in FIG4_PRIOR]
ITI_BAYES = ['bayes_block_only']
CHOICE_DURINGCHOICE_BAYES = [
    'choice_stim_r_block_r_bayes',
    'choice_stim_l_block_l_bayes',
    'choice_stim_r_block_l_bayes',
    'choice_stim_l_block_r_bayes',
]
CHOICE_DURINGSTIM_BAYES = [
    'choice_duringstim_r_block_r_bayes',
    'choice_duringstim_l_block_l_bayes',
    'choice_duringstim_r_block_l_bayes',
    'choice_duringstim_l_block_r_bayes',
]


def _goal3_presets(contrasts=None):
    '''Contrast × duringstim/duringchoice bases (act / true-block / bayes).'''
    act_stim = [s for s in ba.GOAL3_DURINGSTIM_BASES if s.startswith('act_')]
    block_stim = [s for s in ba.GOAL3_DURINGSTIM_BASES if not s.startswith('act_')]
    act_choice = [s for s in ba.GOAL3_DURINGCHOICE_BASES if s.startswith('act_')]
    block_choice = [s for s in ba.GOAL3_DURINGCHOICE_BASES if not s.startswith('act_')]
    return {
        'goal3_duringstim': ba.expand_contrast_splits(ba.GOAL3_DURINGSTIM_BASES, contrasts),
        'goal3_duringchoice': ba.expand_contrast_splits(ba.GOAL3_DURINGCHOICE_BASES, contrasts),
        'goal3_duringstim_act': ba.expand_contrast_splits(act_stim, contrasts),
        'goal3_duringstim_block': ba.expand_contrast_splits(block_stim, contrasts),
        'goal3_duringchoice_act': ba.expand_contrast_splits(act_choice, contrasts),
        'goal3_duringchoice_block': ba.expand_contrast_splits(block_choice, contrasts),
        'goal3_duringstim_bayes': ba.expand_contrast_splits(
            ba.GOAL3_BAYES_DURINGSTIM_BASES, contrasts),
        'goal3_duringchoice_bayes': ba.expand_contrast_splits(
            ba.GOAL3_BAYES_DURINGCHOICE_BASES, contrasts),
        'goal3_bayes_all': ba.expand_contrast_splits(ba.GOAL3_BAYES_BASE_SPLITS, contrasts),
        'goal3_all': ba.expand_contrast_splits(ba.GOAL3_BASE_SPLITS, contrasts),
    }


PRESETS = {
    'stimOn_times_act': RUN_ALIGN['stimOn_times'] + [
        'act_block_duringstim_l', 'act_block_duringstim_r'],
    'stimOn_times_bayes': [
        'bayes_block_duringstim_r_choice_r_f1',
        'bayes_block_duringstim_l_choice_l_f1',
        'bayes_block_duringstim_l_choice_r_f2',
        'bayes_block_duringstim_r_choice_l_f2',
        'bayes_block_duringstim_l',
        'bayes_block_duringstim_r',
    ],
    # Stim L vs R under Bayes prior (from choicestim; cached pipeline)
    'stim_duringstim_bayes': [
        'stim_choice_r_block_r_bayes',
        'stim_choice_l_block_l_bayes',
        'stim_choice_r_block_l_bayes',
        'stim_choice_l_block_r_bayes',
    ],
    'stim_duringstim1_bayes': [
        'stim_block_l_bayes',
        'stim_block_r_bayes',
    ],
    'stim_lr_bayes_all': [
        'stim_choice_r_block_r_bayes',
        'stim_choice_l_block_l_bayes',
        'stim_choice_r_block_l_bayes',
        'stim_choice_l_block_r_bayes',
        'stim_block_l_bayes',
        'stim_block_r_bayes',
    ],
    # Choice L vs R (Harris session-permutation null)
    'choice_duringchoice': CHOICE_DURINGCHOICE,
    'choice_duringchoice_act': CHOICE_DURINGCHOICE_ACT,
    'choice_duringstim': CHOICE_DURINGSTIM,
    'choice_duringstim_act': CHOICE_DURINGSTIM_ACT,
    # Default session-null preset: act only (8 splits)
    # Choice L vs R at each |contrast|, no stratum, 150 ms before movement.
    # Run with --standard-act-prior (standard rows); plain choice shuffle.
    'choice_unsplit_bycontrast': list(ba.CHOICE_UNSPLIT_BYCONTRAST_SPLITS),
    # Act prior L vs R, stimOn 0-80 ms: low {0.0625, 0.125} vs high
    # {0.25, 1} per stim side (count-matched, null within |c|), plus |c|=0
    # with no stratum. Run with --standard-act-prior.
    'act_prior_bycontrast': list(ba.ACT_PRIOR_BYCONTRAST_SPLITS),
    'choice_lr_session_null_all': (
        CHOICE_DURINGCHOICE_ACT + CHOICE_DURINGSTIM_ACT
    ),
    # Standard pipeline: full-session act prior, then mask, min5, drop true
    # 0.5. Writes manifold/res_standard. See journals/standard_splits.md.
    'fig2_standard': list(FIG2_STANDARD),
    'fig4_prior': list(FIG4_PRIOR),
    'iti_act': list(ITI_ACT),
    'standard': list(STANDARD_SPLITS),
    # True-block labels on the standard rows (mask, drop true 0.5, min5,
    # plain shuffle). Run with --standard-act-prior; writes res_standard.
    'fig2_standard_true': list(FIG2_STANDARD_TRUE),
    'fig4_prior_true': list(FIG4_PRIOR_TRUE),
    'standard_true': list(STANDARD_TRUE_SPLITS),
    'iti_true': list(ITI_TRUE),
    'iti_standard': list(ITI_ACT) + list(ITI_TRUE),
    # Bayes-optimal prior on the standard rows (see FIG4_PRIOR_BAYES).
    'fig4_prior_bayes': list(FIG4_PRIOR_BAYES),
    'iti_bayes': list(ITI_BAYES),
    # Same labels as ``standard``. Alternative nulls: see
    # journals/standard_splits.md. Sticky is option-1 AK pseudo-session
    # plus copy-last on the same splits as Harris: 8 choice, 2 stim-side
    # prior, 2 fully unsplit prior. Harris is the unique-null transplant
    # of those splits.
    'standard_prior_sticky': (
        list(CHOICE_DURINGSTIM_ACT) + list(CHOICE_DURINGCHOICE_ACT)
        + list(FIG4_PRIOR_UNSPLIT_STIM)
        + list(ba.ACT_BLOCK_FULLY_UNSPLIT_SPLITS)
    ),
    'standard_choice_harris': (
        list(CHOICE_DURINGSTIM_ACT) + list(CHOICE_DURINGCHOICE_ACT)
    ),
    'standard_prior_harris_stim': list(FIG4_PRIOR_UNSPLIT_STIM),
    'standard_prior_harris_none': list(ba.ACT_BLOCK_FULLY_UNSPLIT_SPLITS),
    # Figure 4 prior splits, act prior L vs R inside stim × choice (f1/f2).
    'standard_prior_harris_f12': (
        list(FIG4_PRIOR_DURINGSTIM) + list(FIG4_PRIOR_DURINGCHOICE)
    ),
    'choice_lr_session_null_true': (
        CHOICE_DURINGCHOICE + CHOICE_DURINGSTIM
    ),
    'choice_lr_session_null_bayes': (
        CHOICE_DURINGCHOICE_BAYES + CHOICE_DURINGSTIM_BAYES
    ),
    'choice_lr_session_null_bayes_duringstim': list(CHOICE_DURINGSTIM_BAYES),
    'choice_lr_session_null_bayes_duringchoice': list(CHOICE_DURINGCHOICE_BAYES),
    # Fitted AK + copy-last on option-1 *pseudo-sessions* (strat + late_sticky).
    # Choice: remake stim×act-prior on the pseudo. Act_block: remake stim×choice.
    'choice_lr_ak_sticky': (
        CHOICE_DURINGCHOICE_ACT + CHOICE_DURINGSTIM_ACT
    ),
    'choice_lr_ak_sticky_duringstim': list(CHOICE_DURINGSTIM_ACT),
    'choice_lr_ak_sticky_duringchoice': list(CHOICE_DURINGCHOICE_ACT),
    # Act_block prior L–R (Harris unique-null via --session-shuffle-null)
    # Default set: 4 duringstim choice×f + 4 duringchoice + act_block_only
    # (no unconditioned duringstim_l/r; those stay in stimOn_times_act only).
    'act_block_duringstim': list(RUN_ALIGN['stimOn_times']),
    'act_block_duringchoice': list(RUN_ALIGN['firstMovement_times']),
    'act_block_harris_all': (
        list(RUN_ALIGN['stimOn_times'])
        + list(RUN_ALIGN['firstMovement_times'])
        + ['act_block_only']
    ),
    'act_block_only': ['act_block_only'],
    'block_only': ['block_only'],
    'bayes_block_only': ['bayes_block_only'],
    # ITI prior L–R (stimOn [−400, −100] ms): true-block (lagged t−1), act, Bayes
    'iti_prior_all': ['block_only', 'act_block_only', 'bayes_block_only'],
    # Unsplit prior L–R (model analog): stim-side only at stimOn; choice-side
    # only at firstMovement. No f1/f2. Harris unique-null via
    # --session-shuffle-null.
    'act_block_unsplit_duringstim': list(ba.ACT_BLOCK_UNSPLIT_STIM),
    'act_block_unsplit_duringchoice': list(ba.ACT_BLOCK_UNSPLIT_CHOICE),
    'act_block_harris_unsplit': list(ba.ACT_BLOCK_UNSPLIT_SPLITS),
    # Bayes prior L–R Harris unique-null (donor priors = Bayes-binary from stim).
    # Stim×choice (8): not unsplit, not bayes_block_only.
    'bayes_block_duringstim': list(BAYES_ALIGN['stimOn_times']),
    'bayes_block_duringchoice': list(BAYES_ALIGN['firstMovement_times']),
    'bayes_block_harris': (
        list(BAYES_ALIGN['stimOn_times'])
        + list(BAYES_ALIGN['firstMovement_times'])
    ),
    # Local alyx shuffle maps (08-27): duringstim 4-split + stim-side 2. No duringchoice.
    'bayes_block_harris_local': (
        list(BAYES_ALIGN['stimOn_times'])
        + list(ba.BAYES_BLOCK_UNSPLIT_STIM)
    ),
    # Stim-side only (no choice / f1/f2). Not choice-side duringchoice unsplit.
    'bayes_block_unsplit_duringstim': list(ba.BAYES_BLOCK_UNSPLIT_STIM),
    'bayes_block_harris_unsplit': list(ba.BAYES_BLOCK_UNSPLIT_STIM),
    # Fully unsplit: one split per timeframe, no stim/choice/f1/f2 in data or null.
    'act_block_fully_unsplit': list(ba.ACT_BLOCK_FULLY_UNSPLIT_SPLITS),
    'act_block_fully_unsplit_duringstim': [ba.ACT_BLOCK_FULLY_UNSPLIT_STIM],
    'act_block_fully_unsplit_duringchoice': [ba.ACT_BLOCK_FULLY_UNSPLIT_CHOICE],
    'act_block_harris_fully_unsplit': list(ba.ACT_BLOCK_FULLY_UNSPLIT_SPLITS),
    'act_block_ak_sticky': (
        list(RUN_ALIGN['stimOn_times'])
        + list(RUN_ALIGN['firstMovement_times'])
        + list(ba.ACT_BLOCK_UNSPLIT_SPLITS)
    ),
    'act_block_ak_sticky_duringstim': (
        list(RUN_ALIGN['stimOn_times']) + list(ba.ACT_BLOCK_UNSPLIT_STIM)
    ),
    'act_block_ak_sticky_duringchoice': (
        list(RUN_ALIGN['firstMovement_times']) + list(ba.ACT_BLOCK_UNSPLIT_CHOICE)
    ),
    # Unsplit prior L–R + fitted AK + copy-last (stim-side / choice-side only)
    'act_block_ak_sticky_unsplit': list(ba.ACT_BLOCK_UNSPLIT_SPLITS),
    # Fully unsplit + fitted AK + copy-last (no stim/choice/f1/f2)
    'act_block_ak_sticky_fully_unsplit': list(ba.ACT_BLOCK_FULLY_UNSPLIT_SPLITS),
    # Bayes *mouse* + copy-last (not fitted AK). Same remake as option 1:
    # Choice: remake stim×Bayes-prior; labels = sticky OptimalBayesian choices.
    # Bayes_block: remake stim×choice; labels = that draw's Bayes-binary.
    'choice_lr_ak_sticky_bayes': (
        CHOICE_DURINGCHOICE_BAYES + CHOICE_DURINGSTIM_BAYES
    ),
    'bayes_block_ak_sticky_f1': [
        'bayes_block_duringstim_r_choice_r_f1',
        'bayes_block_duringstim_l_choice_l_f1',
        'bayes_block_stim_r_duringchoice_r_f1',
        'bayes_block_stim_l_duringchoice_l_f1',
    ],
    'bayes_block_ak_sticky_f2': [
        'bayes_block_duringstim_l_choice_r_f2',
        'bayes_block_duringstim_r_choice_l_f2',
        'bayes_block_stim_l_duringchoice_r_f2',
        'bayes_block_stim_r_duringchoice_l_f2',
    ],
    'bayes_block_ak_sticky_unsplit': list(ba.BAYES_BLOCK_UNSPLIT_SPLITS),
    'bayes_block_ak_sticky': (
        list(BAYES_ALIGN['stimOn_times'])
        + list(BAYES_ALIGN['firstMovement_times'])
        + list(ba.BAYES_BLOCK_UNSPLIT_SPLITS)
    ),
    'act_block_ak_sticky_unsplit_duringstim': list(ba.ACT_BLOCK_UNSPLIT_STIM),
    'act_block_ak_sticky_unsplit_duringchoice': list(ba.ACT_BLOCK_UNSPLIT_CHOICE),
    # Late+perseveration exclusion + label-shuffle null (stim×block splits)
    'choice_lr_excl_sticky_act': (
        CHOICE_DURINGCHOICE_ACT + CHOICE_DURINGSTIM_ACT
    ),
    'choice_lr_excl_sticky_true': (
        CHOICE_DURINGCHOICE + CHOICE_DURINGSTIM
    ),
    'choice_lr_excl_sticky_bayes': (
        CHOICE_DURINGCHOICE_BAYES + CHOICE_DURINGSTIM_BAYES
    ),
    # Same trim on act-prior L–R (split-conditioned 8 + unsplit duringstim 2).
    # No unsplit duringchoice / act_block_only. Writes res_excl_sticky/.
    'act_block_excl_sticky': (
        list(RUN_ALIGN['stimOn_times'])
        + list(RUN_ALIGN['firstMovement_times'])
        + list(ba.ACT_BLOCK_UNSPLIT_STIM)
    ),
    'act_block_excl_sticky_duringstim': list(RUN_ALIGN['stimOn_times']),
    'act_block_excl_sticky_duringchoice': list(RUN_ALIGN['firstMovement_times']),
    'act_block_excl_sticky_unsplit_duringstim': list(ba.ACT_BLOCK_UNSPLIT_STIM),
    # Revised Goal 3: true block L vs R at 0% contrast, separately by choice.
    'goal3_c0_choice': ba.GOAL3_C0_CHOICE_SPLITS,
    **_goal3_presets(),
}


def _fit_pickles_ok(fit_dir):
    """True when ``fit_dir`` holds a fit pickle that loads.

    behavior_models writes the pickle in place, so a job killed mid-write
    (preemption) leaves a truncated file that ``load_or_train`` would load
    and fail on. Such a file is removed so the session is fit again.
    """
    import pickle
    pkls = list(fit_dir.rglob('train_*.pkl'))
    if not pkls:
        return False
    for pkl in pkls:
        try:
            with open(pkl, 'rb') as fh:
                pickle.load(fh)
        except Exception as exc:  # noqa: BLE001
            print(f'  removing unreadable fit {pkl}: {exc}')
            pkl.unlink()
            return False
    return True


def _prefit_actkernel_sessions(restart=True, full_session=False,
                               shard_idx=None, n_shards=None):
    """MCMC-fit ActionKernel once per BWM eid; cache under actkernel_fits/.

    ``full_session`` fits the session-loader table (``{eid8}_fullsess``), the
    θ the standard sticky pseudo-sessions use. Its eids are bwm_query's,
    split across ``n_shards`` jobs; a session with a pickle already
    on disk is skipped. The default fits the ``bwm_include`` rows of the
    aggregate trials table (``{eid8}``).
    """
    from pathlib import Path as _P
    import pandas as pd
    if full_session:
        eids = sorted(ba.bwm_query(ba.one)['eid'].astype(str).unique())
        df = None
    else:
        pqt = _P(ba.one.cache_dir) / 'bwm_tables' / 'trials.pqt'
        if not pqt.exists():
            raise SystemExit(f'Missing {pqt}')
        df = pd.read_parquet(pqt)
        eids = df['eid'].astype(str).unique()
    if n_shards is not None and n_shards > 1:
        eids = eids[shard_idx::n_shards]
    print(f'prefit: {len(eids)} eids  full_session={full_session}  '
          f'shard={shard_idx}/{n_shards}', flush=True)
    n_ok = 0
    n_skip = 0
    for i, eid in enumerate(eids):
        try:
            if full_session:
                tag = ba._actkernel_fit_tag(eid, full_session=True)
                done = ba._actkernel_model_dir() / tag
                if restart and _fit_pickles_ok(done):
                    n_ok += 1
                    continue
                d = ba._full_session_trials_for_ak_fit(eid)
            else:
                d = df[df['eid'] == eid]
                if 'bwm_include' in d.columns:
                    d = d[d['bwm_include'].astype(bool)]
            if len(d) < 10:
                n_skip += 1
                continue
            ba.get_actkernel_choice_fit(
                str(eid), d.reset_index(drop=True), full_session=full_session)
            n_ok += 1
        except Exception as exc:  # noqa: BLE001
            if ba.is_missing_local_data(exc, ba.one):
                raise
            print(f'  skip {eid}: {exc}')
            n_skip += 1
        if (i + 1) % 10 == 0:
            print(f'  prefit {i + 1}/{len(eids)}  ok={n_ok} skip={n_skip}',
                  flush=True)
    print(f'prefit done: ok={n_ok} skip={n_skip} / {len(eids)}')
    return n_ok


def _configure_one(cache_dir: str | None, base_url: str | None):
    kwargs = {}
    if cache_dir:
        kwargs['cache_dir'] = cache_dir
    if base_url:
        kwargs['base_url'] = base_url
    ba.one = ba.make_one(**kwargs)
    ba.pth_res = Path(ba.one.cache_dir, 'manifold', 'res')
    ba.pth_res.mkdir(parents=True, exist_ok=True)
    ba.pth_stream_acc = ba.pth_res / '_stream_acc'
    ba.pth_stream_acc.mkdir(parents=True, exist_ok=True)


def _validate_splits(splits: list[str]) -> list[str]:
    missing = [s for s in splits if s not in ba.align]
    if missing:
        raise SystemExit(
            f'Splits missing from align/pre_post: {missing}\n'
            f'Add to align_old / register_contrast_splits in '
            f'block_analysis_allsplits.py first.'
        )
    return splits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preset', choices=sorted(PRESETS), default=None)
    p.add_argument('--splits', nargs='*', default=None)
    p.add_argument('--contrasts', nargs='*', type=float, default=None,
                   help='Subset of contrasts for goal3 presets (default: all)')
    p.add_argument('--nrand', type=int, default=ba.nrand)
    p.add_argument('--restart', action='store_true', default=True)
    p.add_argument('--no-restart', dest='restart', action='store_false')
    p.add_argument('--stream-pool', action='store_true', default=True)
    p.add_argument('--no-stream-pool', dest='stream_pool', action='store_false')
    p.add_argument('--save-cache', action='store_true', default=True)
    p.add_argument('--no-save-cache', dest='save_cache', action='store_false')
    p.add_argument('--one-cache-dir', default=os.environ.get('ONE_CACHE_DIR'))
    p.add_argument('--one-base-url',
                   default=os.environ.get('ONE_BASE_URL', 'https://alyx.internationalbrainlab.org'))
    p.add_argument('--cache-only', action='store_true',
                   help='Only build manifold/insertion_cache')
    p.add_argument('--build-choice-donors', action='store_true',
                   help='Rebuild manifold/choice_donors.npy from insertion_cache '
                        '(full-session choice sequences for Harris nulls)')
    p.add_argument('--build-standard-choice-donors', action='store_true',
                   help='Build manifold/choice_donors_standard.npy: full-session '
                        'act kernel, then mask and true-0.5 drop. '
                        'REBUILD_DONORS=1 rebuilds an existing file')
    p.add_argument('--session-shuffle-null', action='store_true', default=False,
                   help='Harris unique-null session-permutation for '
                        'choice_stim*/choice_duringstim* (choice labels in '
                        'stim×prior stratum), act_block_* / bayes_block_* '
                        '(prior labels in stim×choice, stim-side, or '
                        'choice-side stratum), or true-block ITI block_only '
                        '(lagged t−1 labels, no stratum). Writes '
                        '{split}_harris_unique*.npy; does not overwrite '
                        'legacy {split}_harris*.npy')
    p.add_argument('--actkernel-choice-null', action='store_true', default=False,
                   help='Enable ActionKernel synthetic nulls for choice L–R '
                        '(labels=choices) and act_block prior L–R '
                        '(labels=α=0.2 priors from synthetic choices). '
                        'Default mode: strat. Takes precedence over Harris')
    p.add_argument('--actkernel-null-mode', default=None,
                   choices=['strat', 'fixedstim', 'unconstrained'],
                   help='AK null variant: strat=new pseudo + remade stratum '
                        '(opt 1); fixedstim=real stim, labels at the real '
                        'shuffle-stratum elig_idx (opt 2, within-stratum); '
                        'unconstrained=ITI *_block_only unstratified '
                        'pseudo-session priors (true-block / AK / Bayes); '
                        'legacy calendar index for choice L–R. '
                        'Implies AK null even without --actkernel-choice-null')
    p.add_argument('--prefit-actkernel', action='store_true',
                   help='MCMC-fit ActionKernel on all BWM sessions and cache '
                        'under manifold/actkernel_fits/ (once per eid; '
                        'splits reuse the pickle)')
    p.add_argument('--full-session', action='store_true', default=False,
                   help='With --prefit-actkernel: fit the full session-loader '
                        'table ({eid8}_fullsess, the standard sticky θ). '
                        'Honors --shard-idx / --n-shards')
    p.add_argument('--actkernel-pseudo-len-factor', type=float, default=None,
                   help='Strat only: BWM pseudo length = factor × real n_trials '
                        '(default 3, or env ACTKERNEL_PSEUDO_LEN_FACTOR). '
                        'On low accept rate doubles up to 16; always '
                        'writes _pseudo_strat outputs')
    p.add_argument('--actkernel-late-sticky', action='store_true', default=False,
                   help='On AK synthetic choices, signed copy-last so each '
                        'draw\'s post-0.5 quintile mean_run matches that real '
                        'session. Default off. Appends _sticky to the AK suffix')
    p.add_argument('--standard-act-prior', action='store_true', default=False,
                   help='Figure 2 standard labels: action kernel on the full '
                        'session (masked trials and the unbiased block kept in '
                        'the EMA), then the bad-trial mask, then drop true '
                        'pLeft==0.5. min_trials_per_side stays 5. Writes '
                        'manifold/res_standard')
    p.add_argument('--debias-euc', action='store_true', default=False,
                   help='Noise-corrected d_euc: subtract s2*(1/n0+1/n1), s2 the '
                        'pooled variance of the split, '
                        'per neuron and bin, so the null does not depend on '
                        'class counts (journals/alternative_null_fixes.md). '
                        'Appends _debias to output names. Env DEBIAS_EUC=1')
    p.add_argument('--exclude-sticky-trials', action='store_true', default=False,
                   help='Drop last 20%% of session and tails of perseveration '
                        'runs (≥10 same choice poorly explained by non-0 '
                        'contrast stim; keep first 9 of each run); outputs go '
                        'to manifold/res_excl_sticky')
    p.add_argument('--sticky-late-frac', type=float, default=0.2,
                   help='Fraction of late-session trials to drop when '
                        '--exclude-sticky-trials (default 0.2)')
    p.add_argument('--sticky-min-run', type=int, default=10,
                   help='Min same-choice run length; drop only the run tail '
                        'from this position onward (default 10)')
    p.add_argument('--shard-idx', type=int, default=None,
                   help='0-based shard index (with --n-shards)')
    p.add_argument('--n-shards', type=int, default=None,
                   help='Number of insertion shards for this split')
    p.add_argument('--finalize-only', action='store_true',
                   help='Merge stream_acc shards and write res/{split}*.npy')
    p.add_argument('--no-finalize', dest='finalize', action='store_false', default=True,
                   help='Skip finalize (shard workers should use this)')
    p.add_argument('--list-splits', action='store_true',
                   help='Print resolved split names (one per line) and exit')
    args = p.parse_args()
    if os.environ.get('ACTKERNEL_LATE_STICKY') == '1':
        args.actkernel_late_sticky = True
    if os.environ.get('STANDARD_ACT_PRIOR') == '1':
        args.standard_act_prior = True
    if os.environ.get('DEBIAS_EUC') == '1':
        args.debias_euc = True
    # Before configure_null_file_suffix, which re-appends _debias while on.
    ba.set_debias_euc(args.debias_euc)
    # Pooling compares stacks against ba.nrand (aligned sum vs product draws).
    ba.nrand = int(args.nrand)

    if (
        args.preset == 'goal3_c0_choice'
        and args.contrasts is not None
        and args.contrasts != [0.0]
    ):
        p.error('goal3_c0_choice is fixed at 0% contrast; omit --contrasts')

    presets = dict(PRESETS)
    if args.contrasts is not None:
        presets.update(_goal3_presets(args.contrasts))

    if args.preset:
        splits = presets[args.preset]
    elif args.splits:
        splits = args.splits
    else:
        splits = presets['stimOn_times_act']

    if args.list_splits:
        for sp in splits:
            print(sp)
        return

    _configure_one(args.one_cache_dir, args.one_base_url)

    if args.contrasts is not None:
        ba.register_contrast_splits(contrasts=args.contrasts)

    if args.build_choice_donors:
        print('ONE cache:', ba.one.cache_dir)
        bank = ba.build_choice_donor_bank(restart=False)
        print(f'Done. {len(bank)} donor eids ->', ba._choice_donors_path())
        return

    if args.build_standard_choice_donors:
        print('ONE cache:', ba.one.cache_dir)
        rebuild = os.environ.get('REBUILD_DONORS') == '1'
        bank = ba.build_standard_choice_donor_bank(restart=not rebuild)
        print(f'Done. {len(bank)} standard donor eids ->',
              ba._choice_donors_standard_path())
        return

    if args.cache_only:
        print('ONE cache:', ba.one.cache_dir)
        ba.cache_all_insertions(restart=args.restart)
        print('Done. Insertion cache under:',
              Path(ba.one.cache_dir, 'manifold', 'insertion_cache'))
        return

    if args.prefit_actkernel:
        print('ONE cache:', ba.one.cache_dir)
        n = _prefit_actkernel_sessions(
            restart=args.restart, full_session=args.full_session,
            shard_idx=args.shard_idx, n_shards=args.n_shards)
        print(f'Done. {n} ActionKernel fits under',
              ba._actkernel_model_dir())
        return

    splits = _validate_splits(splits)

    if args.finalize_only:
        if args.standard_act_prior and args.exclude_sticky_trials:
            raise SystemExit(
                'standard-act-prior and exclude-sticky-trials use different output dirs')
        if args.standard_act_prior:
            ba.configure_standard_output_dirs(args.one_cache_dir)
        elif args.exclude_sticky_trials:
            ba.configure_excl_sticky_output_dirs(args.one_cache_dir)
        ak_mode = args.actkernel_null_mode
        ba.configure_null_file_suffix(
            actkernel_choice_null=args.actkernel_choice_null,
            session_shuffle_null=(
                args.session_shuffle_null
                and ba._resolve_actkernel_null_mode(
                    args.actkernel_choice_null, ak_mode) is None),
            actkernel_null_mode=ak_mode,
            actkernel_pseudo_len_factor=args.actkernel_pseudo_len_factor,
            actkernel_late_sticky=args.actkernel_late_sticky,
        )
        print('ONE cache:', ba.one.cache_dir)
        print('Finalize splits:', splits, 'res=', ba.pth_res,
              'suffix=', repr(ba.RES_FILE_SUFFIX))
        for sp in splits:
            ba.finalize_stream_shards(sp)
            out = ba.output_split_name(sp)
            for name in (
                f'{out}.npy', f'{out}_regde.npy',
                f'{out}_all.npy', f'{out}_all_regde.npy',
            ):
                fp = ba.pth_res / name
                tag = 'OK' if fp.exists() else 'MISSING'
                size = f'{fp.stat().st_size/1e6:.1f} MB' if fp.exists() else ''
                print(f'  {tag} {fp} {size}')
        return

    # Shard workers must not finalize (merge job does that).
    finalize = args.finalize
    if args.n_shards is not None and args.n_shards > 1:
        finalize = False

    print('ONE cache:', ba.one.cache_dir)
    print('Splits:', splits)
    print('nrand:', args.nrand, 'restart:', args.restart,
          'stream_pool:', args.stream_pool, 'save_cache:', args.save_cache,
          'shard:', args.shard_idx, '/', args.n_shards, 'finalize:', finalize,
          'session_shuffle_null:', args.session_shuffle_null,
          'actkernel_choice_null:', args.actkernel_choice_null,
          'actkernel_null_mode:', args.actkernel_null_mode,
          'actkernel_pseudo_len_factor:', args.actkernel_pseudo_len_factor,
          'actkernel_late_sticky:', args.actkernel_late_sticky,
          'exclude_sticky_trials:', args.exclude_sticky_trials,
          'standard_act_prior:', args.standard_act_prior,
          'debias_euc:', args.debias_euc)

    if args.standard_act_prior and args.exclude_sticky_trials:
        raise SystemExit(
            'standard-act-prior and exclude-sticky-trials use different output dirs')
    if args.standard_act_prior:
        ba.configure_standard_output_dirs(args.one_cache_dir)
    elif args.exclude_sticky_trials:
        ba.configure_excl_sticky_output_dirs(args.one_cache_dir)

    ba.configure_null_file_suffix(
        actkernel_choice_null=args.actkernel_choice_null,
        session_shuffle_null=(
            args.session_shuffle_null
            and ba._resolve_actkernel_null_mode(
                args.actkernel_choice_null, args.actkernel_null_mode) is None),
        actkernel_null_mode=args.actkernel_null_mode,
        actkernel_pseudo_len_factor=args.actkernel_pseudo_len_factor,
        actkernel_late_sticky=args.actkernel_late_sticky,
    )

    # bycontrast=False: contrast is read from the split name (..._0.125).
    ba.get_all_d_vars_allsplits(
        splits,
        control=True,
        nrand=args.nrand,
        bycontrast=False,
        restart=args.restart,
        use_cache=True,
        save_cache=args.save_cache,
        stream_pool=args.stream_pool,
        save_per_insertion=not args.stream_pool,
        shard_idx=args.shard_idx,
        n_shards=args.n_shards,
        finalize=finalize,
        session_shuffle_null=args.session_shuffle_null,
        actkernel_choice_null=args.actkernel_choice_null,
        actkernel_null_mode=args.actkernel_null_mode,
        actkernel_pseudo_len_factor=args.actkernel_pseudo_len_factor,
        actkernel_late_sticky=args.actkernel_late_sticky,
        exclude_sticky_trials=args.exclude_sticky_trials,
        sticky_late_frac=args.sticky_late_frac,
        sticky_min_run=args.sticky_min_run,
        standard_act_prior=args.standard_act_prior,
    )
    print('Done. Outputs under:', ba.pth_res,
          'suffix=', repr(ba.RES_FILE_SUFFIX))
    if finalize:
        for sp in splits:
            out = ba.output_split_name(sp)
            for name in (
                f'{out}.npy', f'{out}_regde.npy',
                f'{out}_all.npy', f'{out}_all_regde.npy',
            ):
                fp = ba.pth_res / name
                if fp.exists():
                    print(f'  OK {fp} ({fp.stat().st_size/1e6:.1f} MB)')
                else:
                    print(f'  MISSING {fp}')
    elif args.n_shards is not None:
        for sp in splits:
            fp = ba.pth_stream_acc / f'{ba.output_split_name(sp)}.shard{args.shard_idx}.npy'
            if fp.exists():
                print(f'  OK shard {fp} ({fp.stat().st_size/1e6:.1f} MB)')
            else:
                print(f'  MISSING shard {fp}')


if __name__ == '__main__':
    main()
