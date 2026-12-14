'''
This script is used to analyze prior sensitivity of all splits (e.g. different alignment times, choice/stim conditions).
'''

from one.api import ONE
from one_offline import make_one, is_missing_local_data
from uuid import UUID
from brainbox.singlecell import bin_spikes2D
from brainwidemap import (bwm_query, load_good_units, 
                          load_trials_and_mask, bwm_units,
                          download_aggregate_tables)
from iblatlas.atlas import AllenAtlas
from iblatlas.regions import BrainRegions
import iblatlas
from iblatlas.plots import plot_swanson_vector 
from brainbox.io.one import SessionLoader

# from ibllib.atlas import FlatMap
# from ibllib.atlas.flatmaps import plot_swanson

from scipy import optimize, signal, stats
import pandas as pd
import numpy as np
from collections import Counter, ChainMap
from sklearn.decomposition import PCA
import gc
import os
from pathlib import Path
import glob
from dateutil import parser

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
# from adjustText import adjust_text
# import matplotlib.image as mpimg
# from matplotlib.gridspec import GridSpec
# from matplotlib import colors
# from mpl_toolkits.mplot3d import Axes3D
# from mpl_toolkits.mplot3d import proj3d
# from PIL import Image
# import io
# import matplotlib.patches as mpatches
# import matplotlib.ticker as ticker

import random
import hashlib
from random import shuffle
from copy import deepcopy
import time
import sys
import re

import math
import string

import cProfile
import pstats

import warnings
warnings.filterwarnings("ignore")
np.set_printoptions(threshold=sys.maxsize)

f_size = 15
def set_sizes(f_s = f_size):
    plt.rc('font', size=f_s)
    plt.rc('axes', titlesize=f_s)
    plt.rc('axes', labelsize=f_s)
    plt.rc('xtick', labelsize=f_s)
    plt.rc('ytick', labelsize=f_s)
    plt.rc('legend', fontsize=f_s)
    plt.rc('figure', titlesize=f_s)

blue_left = [0.13850039, 0.41331206, 0.74052025]
red_right = [0.66080672, 0.21526712, 0.23069468]

b_size = 0.0125  # 0.005 sec for a static bin size, or None for single bin
sts = 0.002  # stride size in s for overlapping bins 
ntravis = 30  # number of trajectories for visualisation, first 2 real
nrand = 2000  # number of random trial splits for null_d
min_reg = 20  # 100, minimum number of neurons in pooled region
min_trials_per_side = 5  # skip insertion if either split side has fewer trials
alpha = 0.2 # inverse of time constant for action kernel calculation
# IBL Bayes-optimal prior (Findling et al. Nature 2025 SI §1.1.1)
BAYES_TAU = 60.0       # truncated-exp block-length scale
BAYES_GAMMA = 0.8      # P(stim matches biased-block side)
BAYES_MIN_LEN = 20
BAYES_MAX_LEN = 100


class InsufficientTrials(ValueError):
    '''Raised when a split side has fewer than ``min_trials_per_side`` trials.'''

# trial split types, see get_d_vars for details
align_old = {
         'block_duringstim_r_choice_r_f1':'stimOn_times', #'srcrbl_srcrbr'
         'block_duringstim_l_choice_l_f1':'stimOn_times', #'slclbl_slclbr'
         'block_duringstim_l_choice_r_f2':'stimOn_times', #'slcrbl_slcrbr'
         'block_duringstim_r_choice_l_f2':'stimOn_times', #'srclbl_srclbr'
         'block_stim_r_duringchoice_r_f1':'firstMovement_times',
         'block_stim_l_duringchoice_l_f1':'firstMovement_times',    
         'block_stim_l_duringchoice_r_f2':'firstMovement_times',
         'block_stim_r_duringchoice_l_f2':'firstMovement_times',
         'block_stim_r_choice_r_f1':'stimOn_times',
         'block_stim_l_choice_l_f1':'stimOn_times',
         'block_stim_l_choice_r_f2':'stimOn_times',
         'block_stim_r_choice_l_f2':'stimOn_times',
         'block_only':'stimOn_times',
         'act_block_stim_r_choice_r_f1':'stimOn_times',
         'act_block_stim_l_choice_l_f1':'stimOn_times',
         'act_block_stim_l_choice_r_f2':'stimOn_times',
         'act_block_stim_r_choice_l_f2':'stimOn_times',
         'act_block_duringstim_r_choice_r_f1':'stimOn_times',
         'act_block_duringstim_l_choice_l_f1':'stimOn_times',
         'act_block_duringstim_l_choice_r_f2':'stimOn_times',
         'act_block_duringstim_r_choice_l_f2':'stimOn_times',
         'act_block_stim_r_duringchoice_r_f1':'firstMovement_times',
         'act_block_stim_l_duringchoice_l_f1':'firstMovement_times',
         'act_block_stim_l_duringchoice_r_f2':'firstMovement_times',
         'act_block_stim_r_duringchoice_l_f2':'firstMovement_times',
         'act_block_only':'stimOn_times',
         # Stim-side prior (no choice×feedback): post-stim window via 'durings' in name
         'block_duringstim_l':'stimOn_times',
         'block_duringstim_r':'stimOn_times',
         'act_block_duringstim_l':'stimOn_times',
         'act_block_duringstim_r':'stimOn_times',
         # Choice-side prior (no stim/f1/f2): movement window via 'duringc' in name
         'act_block_duringchoice_l':'firstMovement_times',
         'act_block_duringchoice_r':'firstMovement_times',
         # Fully unsplit: prior L vs R on all biased trials (no stim/choice/f1/f2)
         'act_block_duringstim_fully_unsplit':'stimOn_times',
         'act_block_duringchoice_fully_unsplit':'firstMovement_times',
         # Bayes-optimal prior (stimulus-history inference); mirrors act_block_*
         'bayes_block_stim_r_choice_r_f1':'stimOn_times',
         'bayes_block_stim_l_choice_l_f1':'stimOn_times',
         'bayes_block_stim_l_choice_r_f2':'stimOn_times',
         'bayes_block_stim_r_choice_l_f2':'stimOn_times',
         'bayes_block_duringstim_r_choice_r_f1':'stimOn_times',
         'bayes_block_duringstim_l_choice_l_f1':'stimOn_times',
         'bayes_block_duringstim_l_choice_r_f2':'stimOn_times',
         'bayes_block_duringstim_r_choice_l_f2':'stimOn_times',
         'bayes_block_stim_r_duringchoice_r_f1':'firstMovement_times',
         'bayes_block_stim_l_duringchoice_l_f1':'firstMovement_times',
         'bayes_block_stim_l_duringchoice_r_f2':'firstMovement_times',
         'bayes_block_stim_r_duringchoice_l_f2':'firstMovement_times',
         'bayes_block_only':'stimOn_times',
         'bayes_block_duringstim_l':'stimOn_times',
         'bayes_block_duringstim_r':'stimOn_times',
         'bayes_block_duringchoice_l':'firstMovement_times',
         'bayes_block_duringchoice_r':'firstMovement_times',
        }

# Choicestim family (stim L–R or choice L–R contrasts). Windows set below —
# do not rely on align_old's default ITI [0.4, -0.1].
CHOICESTIM_ALIGN = {
    # bare (no block)
    'stim_choice_r': 'stimOn_times',
    'stim_choice_l': 'stimOn_times',
    'stim_block_r': 'stimOn_times',
    'stim_block_l': 'stimOn_times',
    'choice_stim_l': 'firstMovement_times',
    'choice_stim_r': 'firstMovement_times',
    'stim_duringchoice_r': 'firstMovement_times',
    'stim_duringchoice_l': 'firstMovement_times',
    'choice_duringstim_r': 'stimOn_times',
    'choice_duringstim_l': 'stimOn_times',
    # stim_block ± act/bayes (short 80 ms)
    'stim_block_l_act': 'stimOn_times',
    'stim_block_r_act': 'stimOn_times',
    'stim_block_l_bayes': 'stimOn_times',
    'stim_block_r_bayes': 'stimOn_times',
    # stim_choice × block ± act/bayes/short
    'stim_choice_r_block_r': 'stimOn_times',
    'stim_choice_r_block_l': 'stimOn_times',
    'stim_choice_l_block_r': 'stimOn_times',
    'stim_choice_l_block_l': 'stimOn_times',
    'stim_choice_r_block_r_act': 'stimOn_times',
    'stim_choice_r_block_l_act': 'stimOn_times',
    'stim_choice_l_block_r_act': 'stimOn_times',
    'stim_choice_l_block_l_act': 'stimOn_times',
    'stim_choice_r_block_r_bayes': 'stimOn_times',
    'stim_choice_r_block_l_bayes': 'stimOn_times',
    'stim_choice_l_block_r_bayes': 'stimOn_times',
    'stim_choice_l_block_l_bayes': 'stimOn_times',
    'stim_choice_r_block_r_short': 'stimOn_times',
    'stim_choice_r_block_l_short': 'stimOn_times',
    'stim_choice_l_block_r_short': 'stimOn_times',
    'stim_choice_l_block_l_short': 'stimOn_times',
    'stim_choice_r_block_r_short_act': 'stimOn_times',
    'stim_choice_r_block_l_short_act': 'stimOn_times',
    'stim_choice_l_block_r_short_act': 'stimOn_times',
    'stim_choice_l_block_l_short_act': 'stimOn_times',
    'stim_choice_r_block_r_short_bayes': 'stimOn_times',
    'stim_choice_r_block_l_short_bayes': 'stimOn_times',
    'stim_choice_l_block_r_short_bayes': 'stimOn_times',
    'stim_choice_l_block_l_short_bayes': 'stimOn_times',
    # choice_stim × block ± act/bayes
    'choice_stim_l_block_r': 'firstMovement_times',
    'choice_stim_l_block_l': 'firstMovement_times',
    'choice_stim_r_block_r': 'firstMovement_times',
    'choice_stim_r_block_l': 'firstMovement_times',
    'choice_stim_l_block_r_act': 'firstMovement_times',
    'choice_stim_l_block_l_act': 'firstMovement_times',
    'choice_stim_r_block_r_act': 'firstMovement_times',
    'choice_stim_r_block_l_act': 'firstMovement_times',
    'choice_stim_l_block_r_bayes': 'firstMovement_times',
    'choice_stim_l_block_l_bayes': 'firstMovement_times',
    'choice_stim_r_block_r_bayes': 'firstMovement_times',
    'choice_stim_r_block_l_bayes': 'firstMovement_times',
    # stim_duringchoice × block ± act/bayes
    'stim_duringchoice_r_block_r': 'firstMovement_times',
    'stim_duringchoice_r_block_l': 'firstMovement_times',
    'stim_duringchoice_l_block_r': 'firstMovement_times',
    'stim_duringchoice_l_block_l': 'firstMovement_times',
    'stim_duringchoice_r_block_r_act': 'firstMovement_times',
    'stim_duringchoice_r_block_l_act': 'firstMovement_times',
    'stim_duringchoice_l_block_r_act': 'firstMovement_times',
    'stim_duringchoice_l_block_l_act': 'firstMovement_times',
    'stim_duringchoice_r_block_r_bayes': 'firstMovement_times',
    'stim_duringchoice_r_block_l_bayes': 'firstMovement_times',
    'stim_duringchoice_l_block_r_bayes': 'firstMovement_times',
    'stim_duringchoice_l_block_l_bayes': 'firstMovement_times',
    # choice_duringstim × block ± act/bayes
    'choice_duringstim_r_block_r': 'stimOn_times',
    'choice_duringstim_r_block_l': 'stimOn_times',
    'choice_duringstim_l_block_r': 'stimOn_times',
    'choice_duringstim_l_block_l': 'stimOn_times',
    'choice_duringstim_r_block_r_act': 'stimOn_times',
    'choice_duringstim_r_block_l_act': 'stimOn_times',
    'choice_duringstim_l_block_r_act': 'stimOn_times',
    'choice_duringstim_l_block_l_act': 'stimOn_times',
    'choice_duringstim_r_block_r_bayes': 'stimOn_times',
    'choice_duringstim_r_block_l_bayes': 'stimOn_times',
    'choice_duringstim_l_block_r_bayes': 'stimOn_times',
    'choice_duringstim_l_block_l_bayes': 'stimOn_times',
}


# align_act = {
#          'act_block_stim_r_choice_r_f1':'stimOn_times',
#          'act_block_stim_l_choice_l_f1':'stimOn_times',
#          'act_block_stim_l_choice_r_f2':'stimOn_times',
#          'act_block_stim_r_choice_l_f2':'stimOn_times',
#          'act_block_duringstim_r_choice_r_f1':'stimOn_times',
#          'act_block_duringstim_l_choice_l_f1':'stimOn_times',
#          'act_block_duringstim_l_choice_r_f2':'stimOn_times',
#          'act_block_duringstim_r_choice_l_f2':'stimOn_times',
#          'act_block_stim_r_duringchoice_r_f1':'firstMovement_times',
#          'act_block_stim_l_duringchoice_l_f1':'firstMovement_times',
#          'act_block_stim_l_duringchoice_r_f2':'firstMovement_times',
#          'act_block_stim_r_duringchoice_l_f2':'firstMovement_times',
#          'act_block_only':'stimOn_times',
#          'block_only':'stimOn_times',
#         }

splits= [
         'block_duringstim_r_choice_r_f1',
         'block_duringstim_l_choice_l_f1',
         'block_stim_r_duringchoice_r_f1',
         'block_stim_l_duringchoice_l_f1',
         'block_stim_r_choice_r_f1',
         'block_stim_l_choice_l_f1',
         'block_duringstim_l_choice_r_f2',
         'block_duringstim_r_choice_l_f2',
         'block_stim_l_duringchoice_r_f2',
         'block_stim_r_duringchoice_l_f2',
         'block_stim_l_choice_r_f2',
         'block_stim_r_choice_l_f2',
         'stim'
]
values = [1., 0.25, 0.125, 0.0625, 0.]
splits_new = [f'{split}_{value}' for split in splits for value in values]
align = {}
pre_post = {}
for split in align_old:
    if 'durings' in split:
        align[split] = 'stimOn_times'
        pre_post[split] = [0,0.15]        
    elif 'duringc' in split:
        align[split] = 'firstMovement_times'
        pre_post[split] = [0.15,0]
    else:
        align[split] = 'stimOn_times'
        pre_post[split] = [0.4,-0.1]

for split in splits_new:
    if 'durings' in split:
        align[split] = 'stimOn_times'
        pre_post[split] = [0,0.15]
    elif 'block' not in split:
        align[split] = 'stimOn_times'
        pre_post[split] = [0,0.15]        
    elif 'duringc' in split:
        align[split] = 'firstMovement_times'
        pre_post[split] = [0.15,0]
    else:
        align[split] = 'stimOn_times'
        pre_post[split] = [0.4,-0.1]

# Choicestim family: register align + windows (override any align_old ITI default).
# Rule matches choicestim_analysis: stim_block/short → 80 ms; else stimOn → 150 ms;
# firstMovement → [-0.15, 0] (pre/post).
SHORT_DURINGSTIM_WINDOW_S = 0.08


def is_choicestim_split(split):
    '''Stim/choice L–R contrasts from choicestim_analysis (not prior-distance).'''
    return split.startswith((
        'stim_choice', 'stim_block', 'choice_stim',
        'stim_duringchoice', 'choice_duringstim',
    ))


def is_choice_lr_split(split):
    '''Choice L vs R under fixed stim (±block): choice_stim* / choice_duringstim*.'''
    return split.startswith(('choice_stim', 'choice_duringstim'))


def is_act_block_prior_split(split):
    '''Prior L vs R under act or Bayes prior: ``act_block_*`` / ``bayes_block_*``.'''
    name = split or ''
    return name.startswith('act_block') or name.startswith('bayes_block')


# Stim-side unsplit: prior L vs R within one stim side (no choice / f1/f2).
ACT_BLOCK_UNSPLIT_STIM = (
    'act_block_duringstim_l',
    'act_block_duringstim_r',
)
# Choice-side unsplit: prior L vs R within one choice (no stim / f1/f2).
ACT_BLOCK_UNSPLIT_CHOICE = (
    'act_block_duringchoice_l',
    'act_block_duringchoice_r',
)
ACT_BLOCK_UNSPLIT_SPLITS = ACT_BLOCK_UNSPLIT_STIM + ACT_BLOCK_UNSPLIT_CHOICE
# Fully unsplit: one pool per timeframe (no stim / choice / f1/f2 stratum).
ACT_BLOCK_FULLY_UNSPLIT_STIM = 'act_block_duringstim_fully_unsplit'
ACT_BLOCK_FULLY_UNSPLIT_CHOICE = 'act_block_duringchoice_fully_unsplit'
ACT_BLOCK_FULLY_UNSPLIT_SPLITS = (
    ACT_BLOCK_FULLY_UNSPLIT_STIM,
    ACT_BLOCK_FULLY_UNSPLIT_CHOICE,
)
BAYES_BLOCK_UNSPLIT_STIM = (
    'bayes_block_duringstim_l',
    'bayes_block_duringstim_r',
)
BAYES_BLOCK_UNSPLIT_CHOICE = (
    'bayes_block_duringchoice_l',
    'bayes_block_duringchoice_r',
)
BAYES_BLOCK_UNSPLIT_SPLITS = BAYES_BLOCK_UNSPLIT_STIM + BAYES_BLOCK_UNSPLIT_CHOICE


def is_act_block_unsplit_split(split):
    '''Prior L vs R with a single-factor stratum (stim-side or choice-side).'''
    name = split or ''
    if contrast_from_split(name) is not None:
        name = re.sub(r'(_c)?([0-9]*\.?[0-9]+)$', '', name)
    return name in ACT_BLOCK_UNSPLIT_SPLITS or name in BAYES_BLOCK_UNSPLIT_SPLITS


def is_act_block_fully_unsplit_split(split):
    '''Prior L vs R with no stim / choice / f1/f2 stratum (one pool per window).'''
    name = split or ''
    if contrast_from_split(name) is not None:
        name = re.sub(r'(_c)?([0-9]*\.?[0-9]+)$', '', name)
    return name in ACT_BLOCK_FULLY_UNSPLIT_SPLITS


def is_harris_eligible_split(split):
    '''Splits that support ``--session-shuffle-null`` (Harris unique-null).'''
    return (is_choice_lr_split(split)
            or is_act_block_prior_split(split)
            or _is_true_block_iti_split(split))


# Back-compat alias (eligibility only; session-shuffle is opt-in via flag).
def uses_session_shuffle_null(split):
    return is_harris_eligible_split(split)


for _s, _ev in CHOICESTIM_ALIGN.items():
    align[_s] = _ev
    if 'stim_block' in _s or 'short' in _s:
        pre_post[_s] = [0, SHORT_DURINGSTIM_WINDOW_S]
    elif _ev == 'stimOn_times':
        pre_post[_s] = [0, 0.15]
    elif _ev == 'firstMovement_times':
        pre_post[_s] = [0.15, 0]
    else:
        raise ValueError(f'Unexpected choicestim align event for {_s}: {_ev}')

# Goal-3 contrast conditioning. CONTRASTS are the IBL stimulus contrasts; 0.0 is
# the fully prior-driven (0% contrast) stratum.
CONTRASTS = [1.0, 0.25, 0.125, 0.0625, 0.0]

# During-trial prior-modulation bases (stim window + choice window), act and
# non-act. Contrast-conditioned names are '{base}_{contrast}' (e.g. ..._f1_0.125).
GOAL3_DURINGSTIM_BASES = [
    'block_duringstim_r_choice_r_f1',
    'block_duringstim_l_choice_l_f1',
    'block_duringstim_l_choice_r_f2',
    'block_duringstim_r_choice_l_f2',
    'act_block_duringstim_r_choice_r_f1',
    'act_block_duringstim_l_choice_l_f1',
    'act_block_duringstim_l_choice_r_f2',
    'act_block_duringstim_r_choice_l_f2',
]
GOAL3_DURINGCHOICE_BASES = [
    'block_stim_r_duringchoice_r_f1',
    'block_stim_l_duringchoice_l_f1',
    'block_stim_l_duringchoice_r_f2',
    'block_stim_r_duringchoice_l_f2',
    'act_block_stim_r_duringchoice_r_f1',
    'act_block_stim_l_duringchoice_l_f1',
    'act_block_stim_l_duringchoice_r_f2',
    'act_block_stim_r_duringchoice_l_f2',
]
GOAL3_BASE_SPLITS = GOAL3_DURINGSTIM_BASES + GOAL3_DURINGCHOICE_BASES

# Bayes-optimal prior variants (same windows as act_block_*); kept separate so
# existing goal3_* presets (act vs true-block) are unchanged.
GOAL3_BAYES_DURINGSTIM_BASES = [
    'bayes_block_duringstim_r_choice_r_f1',
    'bayes_block_duringstim_l_choice_l_f1',
    'bayes_block_duringstim_l_choice_r_f2',
    'bayes_block_duringstim_r_choice_l_f2',
]
GOAL3_BAYES_DURINGCHOICE_BASES = [
    'bayes_block_stim_r_duringchoice_r_f1',
    'bayes_block_stim_l_duringchoice_l_f1',
    'bayes_block_stim_l_duringchoice_r_f2',
    'bayes_block_stim_r_duringchoice_l_f2',
]
GOAL3_BAYES_BASE_SPLITS = (
    GOAL3_BAYES_DURINGSTIM_BASES + GOAL3_BAYES_DURINGCHOICE_BASES
)

# Revised Goal 3 (2026-07-17): at 0% contrast, nominal stimulus side and
# correct/incorrect feedback subdivisions are not conditioning variables. Compare
# true block L vs R separately within each fixed choice side.
GOAL3_C0_CHOICE_BASES = [
    'block_duringstim_choice_l',
    'block_duringstim_choice_r',
]
GOAL3_C0_CHOICE_SPLITS = [
    f'{base}_0.0' for base in GOAL3_C0_CHOICE_BASES
]


def contrast_from_split(split):
    '''
    Parse optional trailing contrast from a split name.

    Supported suffixes: ``_{float}`` (e.g. ``..._f1_0.125``) or ``_c{float}``
    (e.g. ``..._c0.125``). Returns None if the split is not contrast-stratified.
    '''
    # Anchor at end-of-string so '_choice' etc. never match as '_c...'.
    m = re.search(r'_c([0-9]*\.?[0-9]+)$', split)
    if m:
        return float(m.group(1))
    m = re.search(r'_([0-9]*\.?[0-9]+)$', split)
    if m:
        return float(m.group(1))
    return None


def contrast_split_name(base, contrast):
    '''Canonical contrast-conditioned split name: ``{base}_{contrast}``.'''
    return f'{base}_{float(contrast)}'


def expand_contrast_splits(bases=None, contrasts=None):
    '''Cartesian product of base splits × contrasts (default: all Goal-3 bases).'''
    if bases is None:
        bases = GOAL3_BASE_SPLITS
    if contrasts is None:
        contrasts = CONTRASTS
    return [contrast_split_name(b, c) for b in bases for c in contrasts]


def _register_split_window(split, align_event, window):
    align[split] = align_event
    pre_post[split] = list(window)


def is_goal3_c0_choice_split(split):
    '''True-block L-vs-R split at 0% contrast within one fixed choice side.'''
    return split in GOAL3_C0_CHOICE_SPLITS


def goal3_c0_choice_mask(trials, split):
    '''Eligible trials for revised Goal 3, without stim-side/feedback filtering.'''
    if not is_goal3_c0_choice_split(split):
        raise ValueError(f'Not a revised Goal-3 split: {split}')
    choice = 1 if '_choice_l_' in split else -1
    zero_contrast = np.bitwise_or(
        np.isclose(trials['contrastLeft'].astype(float), 0.0),
        np.isclose(trials['contrastRight'].astype(float), 0.0),
    )
    return zero_contrast & (trials['choice'] == choice)


def register_contrast_splits(bases=None, contrasts=None):
    '''
    Register align/pre_post for contrast-conditioned during-trial splits,
    copying the base split's alignment event and analysis window.
    '''
    if bases is None:
        bases = GOAL3_BASE_SPLITS
    if contrasts is None:
        contrasts = CONTRASTS
    out = []
    for base in bases:
        if base not in align or base not in pre_post:
            raise KeyError(f'Base split not in align/pre_post: {base}')
        for c in contrasts:
            name = contrast_split_name(base, c)
            _register_split_window(name, align[base], pre_post[base])
            out.append(name)
    return out


# Register Goal-3 contrast splits (duringstim + duringchoice, act + non-act).
goal3_contrast_splits = register_contrast_splits()
# Bayes-optimal prior contrast splits (same windows as act_block_* bases).
goal3_bayes_contrast_splits = register_contrast_splits(
    bases=GOAL3_BAYES_BASE_SPLITS)
# Revised Goal-3 splits have no old base split to copy because their names
# intentionally omit stimulus side and f1/f2.
for _split in GOAL3_C0_CHOICE_SPLITS:
    _register_split_window(_split, 'stimOn_times', [0, 0.15])

# Choice L vs R at one |contrast|, no stratum (no stim side, prior or
# feedback), 150 ms before firstMovement (2026-12-13, rt_by_contrast.md).
# |contrast| is the shown side's contrast; at 0 both nominal sides pool.
# Null: plain permutation of the choice labels inside that contrast.
CHOICE_UNSPLIT_DURINGCHOICE_BASE = 'choice_unsplit_duringchoice'
CHOICE_UNSPLIT_BYCONTRAST_SPLITS = [
    contrast_split_name(CHOICE_UNSPLIT_DURINGCHOICE_BASE, c) for c in CONTRASTS
]
for _split in CHOICE_UNSPLIT_BYCONTRAST_SPLITS:
    _register_split_window(_split, 'firstMovement_times', [0.15, 0])


def is_choice_unsplit_bycontrast_split(split):
    '''Choice L vs R at one |contrast| with no stratum (move window).'''
    return split in CHOICE_UNSPLIT_BYCONTRAST_SPLITS


# Act prior L vs R by contrast bin, stimOn 0-80 ms (2026-12-13,
# standard_splits.md). Run with --standard-act-prior.
#   act_block_duringstim80_{l,r}_{lowc,highc}: stim-side stratum; the shown
#     side's |c| in the bin. Both bins are subsampled per insertion to
#     min(n_low, n_high) trials on each prior side, so low and high have the
#     same trial counts. Null: prior labels permuted within each |c|.
#   act_block_duringstim80_zeroc: |c| = 0, both nominal sides pooled, no
#     stratum, no subsampling. Null: plain permutation.
# Names avoid 'stim_l' / 'stim_block' / a trailing float so no older branch
# or contrast parser picks them up.
ACT_PRIOR_CBINS = {'lowc': (0.0625, 0.125), 'highc': (0.25, 1.0)}
ACT_PRIOR_CBIN_BASE = 'act_block_duringstim80'
ACT_PRIOR_CBIN_SPLITS = [
    f'{ACT_PRIOR_CBIN_BASE}_{side}_{b}'
    for b in ACT_PRIOR_CBINS for side in ('l', 'r')
]
ACT_PRIOR_C0_SPLIT = f'{ACT_PRIOR_CBIN_BASE}_zeroc'
ACT_PRIOR_BYCONTRAST_SPLITS = ACT_PRIOR_CBIN_SPLITS + [ACT_PRIOR_C0_SPLIT]
for _split in ACT_PRIOR_BYCONTRAST_SPLITS:
    _register_split_window(_split, 'stimOn_times', [0, SHORT_DURINGSTIM_WINDOW_S])


def is_act_prior_bycontrast_split(split):
    '''Act prior L vs R by contrast bin (or |c|=0), stimOn 0-80 ms.'''
    return split in ACT_PRIOR_BYCONTRAST_SPLITS


def _shown_contrast(trials):
    '''|c| of the shown side (0 at zero contrast, either nominal side).'''
    return np.nanmax(
        np.c_[trials['contrastLeft'].values.astype(float),
              trials['contrastRight'].values.astype(float)], axis=1)


def act_prior_bycontrast_rows(trials, split, eid):
    '''Rows and prior labels for an ``act_block_duringstim80_*`` split.

    ``trials`` are the standard rows (full-session kernel, mask, true 0.5
    dropped). Returns ``(rows, is_left_prior, cmag)``: the kept rows in
    temporal order, the 0.8 label, and |c| (the null's sub-stratum).
    '''
    cmag_all = _shown_contrast(trials)
    if split == ACT_PRIOR_C0_SPLIT:
        rows = trials[np.isclose(cmag_all, 0.0)]
        return rows, (rows['probabilityLeft'] == 0.8).to_numpy(), \
            _shown_contrast(rows)
    side, bname = split[len(ACT_PRIOR_CBIN_BASE) + 1:].split('_')
    col = 'contrastLeft' if side == 'l' else 'contrastRight'
    on_side = ~np.isnan(trials[col].to_numpy(dtype=float))
    sel = {b: on_side & np.isin(np.round(cmag_all, 4), np.round(cs, 4))
           for b, cs in ACT_PRIOR_CBINS.items()}
    pl = trials['probabilityLeft'].to_numpy(dtype=float)
    keep = np.zeros(len(trials), dtype=bool)
    # Same seed for the low and high split of one insertion and stim side.
    rng = np.random.default_rng(
        int(hashlib.md5(f'{eid}_{side}_cbin'.encode()).hexdigest()[:8], 16))
    for p in (0.8, 0.2):
        idx = {b: np.flatnonzero(sel[b] & (pl == p)) for b in ACT_PRIOR_CBINS}
        n = min(len(v) for v in idx.values())
        for b in ACT_PRIOR_CBINS:
            pick = np.sort(rng.choice(idx[b], size=n, replace=False))
            if b == bname:
                keep[pick] = True
    rows = trials[keep]
    return rows, (rows['probabilityLeft'] == 0.8).to_numpy(), \
        _shown_contrast(rows)


# one = ONE(cache_dir='/om2/user/arily/int-brain-lab/ONE',
#           base_url='https://openalyx.internationalbrainlab.org',
#           password='international', silent=True)  # (mode='local')
# one = ONE(base_url='https://alyx.internationalbrainlab.org')
# Offline (local mode, Alyx blocked) inside Slurm jobs; see one_offline.py.
one = make_one()
ba = AllenAtlas()
br = BrainRegions()

# save results for plotting here
pth_res = Path(one.cache_dir, 'manifold', 'res')
pth_res.mkdir(parents=True, exist_ok=True)
pth_stream_acc = pth_res / '_stream_acc'
pth_stream_acc.mkdir(parents=True, exist_ok=True)

# Appended to on-disk basenames for structured choice nulls ('' = label shuffle).
# Logical split names used in analysis are unchanged.
RES_FILE_SUFFIX = ''

# Noise-corrected Euclidean distance (journals/alternative_null_fixes.md).
# Per neuron and bin, (m0 − m1)² − s²·(1/n0 + 1/n1), with s² the variance of
# all trials in the split (ddof=1). Its null expectation is 0 for any class
# counts. Off by default; set_debias_euc() turns it on and tags files.
DEBIAS_EUC = False
DEBIAS_SUFFIX = '_debias'


def set_debias_euc(on):
    '''Turn the noise-corrected distance on/off and tag output filenames.'''
    global DEBIAS_EUC, RES_FILE_SUFFIX
    DEBIAS_EUC = bool(on)
    if DEBIAS_EUC and not RES_FILE_SUFFIX.endswith(DEBIAS_SUFFIX):
        RES_FILE_SUFFIX = f'{RES_FILE_SUFFIX}{DEBIAS_SUFFIX}'
        print(f'noise-corrected d_euc: file suffix *{{split}}{RES_FILE_SUFFIX}*.npy',
              file=sys.stderr)
    return RES_FILE_SUFFIX


def _euc_root(x):
    '''Square root for pooled d_euc; signed when the corrected sum is negative.'''
    x = np.asarray(x, dtype=float)
    if DEBIAS_EUC:
        return np.sign(x) * np.sqrt(np.abs(x))
    return x ** 0.5


# ActionKernel choice-null modes (journal 2026-07-23b options 1–2).
ACTKERNEL_NULL_MODES = ('strat', 'fixedstim', 'unconstrained')
_ACTKERNEL_MODE_SUFFIX = {
    'strat': '_pseudo_strat',
    'fixedstim': '_pseudo_fixed',
    # ITI ``*_block_only``: unstratified full-session prior labels.
    # Choice L–R: legacy calendar-index into a full pseudo (retired).
    'unconstrained': '_pseudosession',
}
# Strat-only: size the BWM pseudo so its *biased* length ≈ factor × real session.
# ``generate_pseudo_blocks`` always prepends a ~90-trial pLeft=0.5 warm-up block
# that the act_block analysis drops, so we add it back (``_PSEUDO_UNBIASED_PAD``)
# rather than paying for it multiplicatively. Default factor 1 ⇒ biased pseudo
# length ≈ real (best match to session structure / stickiness); on low accept the
# control loop doubles up to MAX. Outputs always use ``_pseudo_strat``.
# See journals/structured_nulls_choice_lr.md 2026-08-24b.
ACTKERNEL_PSEUDO_LEN_FACTOR_DEFAULT = 1.0
ACTKERNEL_PSEUDO_LEN_FACTOR_MAX = 16.0
# IBL biased pseudo-sessions (generate_pseudo_blocks) start with a fixed
# unbiased (pLeft=0.5) warm-up block of this length; the act_block path drops it.
ACTKERNEL_PSEUDO_UNBIASED_PAD = 90


def _actkernel_pseudo_len_factor(factor=None):
    '''Resolve strat pseudo length multiplier (env ``ACTKERNEL_PSEUDO_LEN_FACTOR``).'''
    import os
    if factor is None:
        env = os.environ.get('ACTKERNEL_PSEUDO_LEN_FACTOR')
        factor = (float(env) if env not in (None, '')
                  else ACTKERNEL_PSEUDO_LEN_FACTOR_DEFAULT)
    factor = float(factor)
    if factor < 1.0:
        raise ValueError(f'actkernel_pseudo_len_factor must be ≥1, got {factor}')
    return factor


def _strat_file_suffix(pseudo_len_factor=None):
    '''On-disk suffix for strat nulls — always ``_pseudo_strat`` (length is metadata).'''
    del pseudo_len_factor  # length does not change basename
    return '_pseudo_strat'


def _strat_pseudo_n_trials(trials, pseudo_len_factor=None):
    '''Pseudo length whose *biased* portion ≈ ``factor`` × real session length.

    Adds ``ACTKERNEL_PSEUDO_UNBIASED_PAD`` so the ~90-trial pLeft=0.5 warm-up
    block (dropped by the act_block analysis) does not eat into the biased-trial
    budget. Factor 1 ⇒ biased pseudo length ≈ real (matches session structure).
    '''
    n = int(len(trials))
    f = _actkernel_pseudo_len_factor(pseudo_len_factor)
    return int(np.ceil(n * f)) + ACTKERNEL_PSEUDO_UNBIASED_PAD


def configure_null_file_suffix(
        actkernel_choice_null=False, session_shuffle_null=False,
        actkernel_null_mode=None, actkernel_pseudo_len_factor=None,
        actkernel_late_sticky=False):
    '''Tag pooled / stream_acc filenames by null scheme; shuffle keeps plain names.

    - AK ``strat`` → ``{split}_pseudo_strat*.npy`` (any len_factor)
    - AK ``fixedstim`` → ``{split}_pseudo_fixed*.npy``
    - AK ``unconstrained`` → ``{split}_pseudosession*.npy``
      (ITI ``*_block_only``: unstratified pseudo-session priors; choice L–R:
      legacy calendar index)
    - AK + ``late_sticky`` → the same tags with ``_sticky`` appended
      (does **not** overwrite stationary-α AK files)
    - ``--session-shuffle-null`` (Harris unique-null) → ``{split}_harris_unique*.npy``
      (does **not** overwrite legacy with-replacement ``{split}_harris*.npy``)
    - default label shuffle → ``{split}*.npy``
    '''
    del actkernel_pseudo_len_factor  # unused for naming; kept for call-site compat
    global RES_FILE_SUFFIX
    mode = _resolve_actkernel_null_mode(
        actkernel_choice_null, actkernel_null_mode)
    if mode is not None:
        RES_FILE_SUFFIX = _ACTKERNEL_MODE_SUFFIX[mode]
        if actkernel_late_sticky:
            RES_FILE_SUFFIX = f'{RES_FILE_SUFFIX}_sticky'
    elif session_shuffle_null:
        RES_FILE_SUFFIX = '_harris_unique'
    else:
        RES_FILE_SUFFIX = ''
    if DEBIAS_EUC:
        RES_FILE_SUFFIX = f'{RES_FILE_SUFFIX}{DEBIAS_SUFFIX}'
    if RES_FILE_SUFFIX:
        print(f'null-tagged file suffix: *{{split}}{RES_FILE_SUFFIX}*.npy '
              f'(stream_acc + res pooled)')
    return RES_FILE_SUFFIX


def _resolve_actkernel_null_mode(actkernel_choice_null, actkernel_null_mode):
    '''Return strat|fixedstim|unconstrained or None if AK null is off.'''
    if actkernel_null_mode is not None and str(actkernel_null_mode).strip():
        mode = str(actkernel_null_mode).strip().lower()
        if mode not in ACTKERNEL_NULL_MODES:
            raise ValueError(
                f'actkernel_null_mode must be one of {ACTKERNEL_NULL_MODES}, '
                f'got {actkernel_null_mode!r}')
        return mode
    if actkernel_choice_null:
        return 'strat'  # option 1 default (fixes unconstrained imbalance bug)
    return None


def output_split_name(split):
    '''Logical split → on-disk basename (adds RES_FILE_SUFFIX if set).'''
    if not RES_FILE_SUFFIX:
        return split
    if str(split).endswith(RES_FILE_SUFFIX):
        return split
    return f'{split}{RES_FILE_SUFFIX}'

# null shuffles processed in batches inside get_d_vars (control=True) to cap RAM
NULL_BATCH_SIZE = 100
# Retries per null draw when indexing donor session choices (empty side / short donor).
HARRIS_MAX_TRIES = 50
# Stop Harris sampling after this many consecutive duplicate/reject draws with
# no new unique label pattern (unique-null mode; see _compute_control_D_harris).
HARRIS_UNIQUE_STALE_LIMIT = 200
SESSION_SHUFFLE_MAX_TRIES = HARRIS_MAX_TRIES  # back-compat alias
# Trial exclusion for drift×stickiness sensitivity (choice L–R).
STICKY_LATE_FRAC = 0.20
STICKY_MIN_RUN = 10
# Per-process cache: eid → ActionKernel fit (params + reusable sim model).
_actkernel_choice_fit_cache = {}

# scripts/simulate_synthetic_choices.py (user-added ActionKernel wrapper).
def _load_syn_choices():
    import importlib.util
    from pathlib import Path as _Path
    path = _Path(__file__).resolve().parent / 'scripts' / 'simulate_synthetic_choices.py'
    spec = importlib.util.spec_from_file_location(
        'simulate_synthetic_choices', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_syn_choices = None


def _syn():
    global _syn_choices
    if _syn_choices is None:
        _syn_choices = _load_syn_choices()
    return _syn_choices


def _actkernel_model_dir():
    '''Cache fitted ActionKernel pickles under the ONE manifold root.'''
    root = Path(getattr(one, 'cache_dir', Path.home() / 'Downloads' / 'ONE'))
    d = root / 'manifold' / 'actkernel_fits'
    d.mkdir(parents=True, exist_ok=True)
    return d


def _actkernel_fit_tag(eid, nb_steps=None, full_session=False):
    '''Pickle directory name. Full-session fits do not reuse masked-table fits.'''
    tag = str(eid).replace('-', '')[:8]
    if full_session:
        tag = f'{tag}_fullsess'
    if nb_steps is not None:
        tag = f'{tag}_nb{int(nb_steps)}'
    return tag


_full_trials_memo = {}
_FULL_TRIALS_MEMO_MAX = 8
_SESSION_MASK_COL = '__bwm_mask__'


def _session_trials_path(eid, truncate_to_pass=True):
    return Path(one.cache_dir, 'manifold', 'session_trials',
                f'{eid}_t{int(bool(truncate_to_pass))}.pqt')


def _session_trials_and_mask(eid, truncate_to_pass=True):
    '''Unmasked ``load_trials_and_mask`` table and its bad-trial mask.

    Saved once per session under ``manifold/session_trials/{eid}_t{0|1}.pqt``
    (``t1`` = ``truncate_to_pass``), so jobs read the saved table instead of
    re-reading the ONE files. If the file is missing, load it (from local
    files in Slurm jobs, see ``one_offline.py``) and save it atomically.
    Within a process, both probes and every split share one read. Returns
    copies, so callers may modify them. The table is revision 2024-07-14 (the
    ``load_trials_and_mask`` default); delete the folder if that changes.
    '''
    key = (str(eid), bool(truncate_to_pass))
    if key not in _full_trials_memo:
        if len(_full_trials_memo) >= _FULL_TRIALS_MEMO_MAX:
            _full_trials_memo.pop(next(iter(_full_trials_memo)))
        path = _session_trials_path(*key)
        if path.exists():
            full = pd.read_parquet(path)
            mask = full.pop(_SESSION_MASK_COL).astype(bool)
        else:
            full, mask = load_trials_and_mask(
                one, key[0], saturation_intervals=None,
                truncate_to_pass=key[1])
            mask = pd.Series(np.asarray(mask, dtype=bool), index=full.index)
            out = full.copy()
            out[_SESSION_MASK_COL] = mask.to_numpy()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')
            out.to_parquet(tmp)
            os.replace(tmp, path)
        _full_trials_memo[key] = (full, mask)
    full, mask = _full_trials_memo[key]
    return full.copy(), mask.copy()


def _session_trials_full(eid, truncate_to_pass=True):
    '''Unmasked trial table only (see ``_session_trials_and_mask``).'''
    return _session_trials_and_mask(eid, truncate_to_pass)[0]


def _full_session_trials_for_ak_fit(eid):
    '''Trial table for the ActionKernel θ fit under the standard pipeline.

    The session-loader table, not the analysis table. Bad trials,
    saturation-dropped trials, and the unbiased block stay in.
    ``truncate_to_pass`` is off, so a failing tail is not cut. The bad-trial
    mask is not applied.
    '''
    return _session_trials_full(eid, truncate_to_pass=False)


def get_actkernel_choice_fit(eid, trials, nb_steps=None, full_session=False):
    '''Fit ActionKernel once per eid (MCMC); cache under manifold/actkernel_fits/.

    ``nb_steps`` overrides package default. If unset, ``ACTKERNEL_NB_STEPS`` env
    is honored (for short smoke fits). Short-step fits use a separate pickle
    directory so they do not overwrite paper-length MCMC caches.

    ``full_session`` fits the session-loader table (bad trials and the
    unbiased block included) and writes ``{eid8}_fullsess``, so a pickle
    fit on the masked analysis table is not reused.
    '''
    import os
    if nb_steps is None and os.environ.get('ACTKERNEL_NB_STEPS'):
        nb_steps = int(os.environ['ACTKERNEL_NB_STEPS'])
    key = str(eid)
    cache_key = f'{key}:fullsess={int(bool(full_session))}'
    if nb_steps is not None:
        cache_key = f'{cache_key}:nb={nb_steps}'
    if cache_key in _actkernel_choice_fit_cache:
        return _actkernel_choice_fit_cache[cache_key]
    syn = _syn()
    tag = _actkernel_fit_tag(key, nb_steps=nb_steps, full_session=full_session)
    print(f'actkernel fit [{tag}]: n_trials={len(trials)} '
          f'full_session={bool(full_session)}')
    model, params = syn.fit_action_kernel(
        trials, eid=key, subject='bwm',
        model_dir=_actkernel_model_dir() / tag,
        nb_steps=nb_steps)
    fit = {
        'eid': key,
        'params': np.asarray(params, dtype=float),
        'mode': 'mcmc',
        'nb_steps': nb_steps,
        'full_session': bool(full_session),
        'n_fit_trials': int(len(trials)),
        'model': model,
        'sim_model': syn._sim_model(),
    }
    _actkernel_choice_fit_cache[cache_key] = fit
    return fit


def _choice_lr_stratum_targets(split):
    '''Return (stim_is_left: bool|None, pleft: float|None) for a choice L–R split.'''
    stim_is_left = None
    if 'stim_l' in split:
        stim_is_left = True
    elif 'stim_r' in split:
        stim_is_left = False
    pleft = None
    if 'block_l' in split:
        pleft = 0.8
    elif 'block_r' in split:
        pleft = 0.2
    return stim_is_left, pleft


def _null_choice_model(split):
    '''Choice generator for structured nulls: Bayes mouse vs fitted AK.'''
    return 'bayes' if _split_uses_bayes_prior(split) else 'actkernel'


def _null_choice_fit(split, eid, trials, standard_act_prior=False):
    '''AK MCMC pickle, or fixed OptimalBayesian [ζ, lapse] (no AK).

    ``standard_act_prior`` fits θ on the full session-loader table. The
    ``trials`` argument is the masked analysis table and is not the fit rows.
    '''
    if _null_choice_model(split) == 'bayes':
        syn = _syn()
        return {
            'eid': str(eid),
            'params': np.array(
                [syn.BAYES_CHOICE_ZETA, syn.BAYES_CHOICE_LAPSE], dtype=float),
            'mode': 'optimal_bayes',
            'choice_model': 'bayes',
            'sim_model': None,
        }
    if standard_act_prior:
        trials = _full_session_trials_for_ak_fit(eid)
    fit = dict(get_actkernel_choice_fit(
        eid, trials, full_session=bool(standard_act_prior)))
    fit['choice_model'] = 'actkernel'
    return fit


def _null_scheme_name(base, late_sticky, choice_model='actkernel'):
    '''Disk/metadata tag: AK vs Bayes-agent, ± copy-last.'''
    scheme = str(base)
    if choice_model == 'bayes':
        scheme = scheme.replace('synthetic_choice', 'synthetic_bayes_choice', 1)
        scheme = scheme.replace('synthetic_prior', 'synthetic_bayes_prior', 1)
    if late_sticky:
        scheme = f'{scheme}_sticky'
    return scheme


def _split_uses_act_prior(split):
    '''True when analysis prior is action-kernel binary (0.8/0.2).

    Matches historical ``'act' in split`` (covers ``act_block_*`` and ``*_act``).
    Does **not** match bare ``duringstim`` / ``block_*`` / ``bayes_*``.
    Bayes is excluded first so a future ``bayes_*act*`` name cannot steal
    the act overwrite (``'act' in 'bayes_block'`` is already False).
    '''
    name = split or ''
    if 'bayes' in name:
        return False
    return 'act' in name


def _split_uses_bayes_prior(split):
    return 'bayes' in (split or '')


def _is_true_block_iti_split(split):
    '''True-block ITI prior L–R: ``block_only`` (+ optional contrast suffix).

    Not ``act_block_only`` / ``bayes_block_only`` / during-trial ``block_*``.
    Those ITI windows are labeled with trial t−1's true ``probabilityLeft``.
    '''
    name = split or ''
    if _split_uses_act_prior(name) or _split_uses_bayes_prior(name):
        return False
    return name == 'block_only' or name.startswith('block_only_')


def _is_iti_prior_only_split(split):
    '''ITI prior L–R with no stim/choice stratum: the three ``*_block_only``.'''
    name = split or ''
    cval = contrast_from_split(name)
    if cval is not None:
        name = re.sub(r'(_c)?([0-9]*\.?[0-9]+)$', '', name)
    return name in ('block_only', 'act_block_only', 'bayes_block_only')


def _iti_pseudosession_n_trials(split, trials, pseudo_len_factor=None):
    '''Pseudo length so biased leftover ≥ n_elig after drop-0.5 (± true-block lag).'''
    n = _strat_pseudo_n_trials(trials, pseudo_len_factor)
    if _is_true_block_iti_split(split):
        n += 1
    return n


def _iti_pseudo_sessions_block_stim(n_trials, n, seed):
    '''``n`` IBL-like pseudo sessions: stim_side and probabilityLeft only.

    Same blocks + stim-from-pLeft process as
    ``simulate_synthetic_choices._pseudo_sessions_vectorized``, without
    contrasts or choices. Used for true-block and Bayes ITI unconstrained.
    '''
    np.random.seed(int(seed))
    n_trials = int(n_trials)
    pleft = np.stack([generate_pseudo_blocks(n_trials) for _ in range(int(n))])
    stim_side = np.where(np.random.random((int(n), n_trials)) < pleft, -1.0, 1.0)
    return stim_side.astype(float), pleft


def _iti_pseudosession_prior_left(split, pleft, stim_side=None, choice=None):
    '''Boolean prior-L on a full IBL pseudo-session, matching ``get_d_vars``.

    Drops pLeft=0.5. True-block ITI lags to t−1. Act: kernel on remaining
    choices. Bayes: full-history inference, then keep.
    Returns 1d bool or None if too short.
    '''
    pleft = np.asarray(pleft, dtype=float).reshape(-1)
    keep = ~np.isclose(pleft, 0.5)
    if _is_true_block_iti_split(split):
        labels, keep2 = _lag_true_block_iti_donor_labels(pleft, keep)
        if labels is None:
            return None
        return labels[keep2]
    if int(keep.sum()) < 1:
        return None
    if _split_uses_bayes_prior(split):
        if stim_side is None:
            raise ValueError('bayes ITI pseudosession needs stim_side')
        return _block_null_prior_left(split, None, stim_side)[keep]
    if choice is None:
        raise ValueError('act ITI pseudosession needs choice')
    ch = np.asarray(choice, dtype=float).reshape(-1)
    return _block_null_prior_left(split, ch[keep], None)


def _iti_full_label_pos(trials):
    '''Full-session rows the ITI labels are read from, and the session length.

    Standard path only (``apply_standard_act_prior`` writes ``_full_pos``).
    True-block ITI reads the previous kept row (``_label_pos``); act / Bayes
    read the trial's own row. Returns ``(None, None)`` off the standard path.
    '''
    if '_full_pos' not in trials:
        return None, None
    col = '_label_pos' if '_label_pos' in trials else '_full_pos'
    pos = trials[col].to_numpy(dtype=int)
    return pos, int(np.asarray(trials['_n_full'])[0])


def _apply_true_block_iti_previous_trial_label(trials):
    '''Label stimOn[t] ITI with ``probabilityLeft[t-1]``; drop trial 0.

    ``trials`` is already 0.5-dropped and in calendar order. The remaining
    rows keep trial t's events (alignment) and receive trial t−1's block.
    '''
    n = len(trials)
    if n < 2:
        raise InsufficientTrials(
            'need ≥2 biased trials to label ITI with previous-trial true block')
    pleft = trials['probabilityLeft']
    pleft = (pleft.to_numpy(dtype=float) if hasattr(pleft, 'to_numpy')
             else np.asarray(pleft, dtype=float))
    out = trials.iloc[1:].copy()
    out['probabilityLeft'] = pleft[:-1]
    if '_full_pos' in trials:
        # The label comes from the previous kept row; nulls read it there.
        out['_label_pos'] = trials['_full_pos'].to_numpy(dtype=int)[:-1]
    return out.reset_index(drop=True)


def _lag_true_block_iti_donor_labels(pleft, keep):
    '''Harris donor true-block ITI: drop first biased trial; label with previous.

    Returns ``(labels_bool, keep_out)`` on the full donor length, or
    ``(None, None)`` if fewer than 2 biased trials.
    '''
    keep = np.asarray(keep, dtype=bool)
    pleft = np.asarray(pleft, dtype=float).reshape(-1)
    idx = np.flatnonzero(keep)
    if len(idx) < 2:
        return None, None
    keep_out = keep.copy()
    keep_out[idx[0]] = False
    labels = np.zeros(len(keep), dtype=bool)
    labels[idx[1:]] = np.isclose(pleft[idx[:-1]], 0.8)
    return labels, keep_out


def _trials_stim_side(trials):
    '''IBL stim side in {-1, +1}: left when ``contrastRight`` is NaN (same as donor bank).'''
    cr = trials['contrastRight']
    cr = cr.to_numpy() if hasattr(cr, 'to_numpy') else np.asarray(cr)
    return np.where(np.isnan(cr.astype(float)), -1.0, 1.0)


def _stratum_mask_stim_pleft(stim_side, pleft, split):
    '''Boolean mask: trials matching split's stim×prior stratum.

    ``stim_side`` in {-1, +1} (IBL: -1 left); ``pleft`` in {0.2, 0.8, ...}.
    Same helper for real eligibility and pseudo/donor null strata.
    '''
    stim_is_left, p_target = _choice_lr_stratum_targets(split)
    stim_side = np.asarray(stim_side, dtype=float)
    pleft = np.asarray(pleft, dtype=float)
    mask = np.ones(len(stim_side), dtype=bool)
    if stim_is_left is True:
        mask &= stim_side < 0
    elif stim_is_left is False:
        mask &= stim_side > 0
    if p_target is not None:
        mask &= np.isclose(pleft, p_target)
    return mask


def _stratum_prior_for_stream(split, choice, stim_side, pleft_schedule=None):
    '''Prior labels for stim×prior strata on a choice/stim stream.

    Matches ``get_d_vars`` overwrite rules:
      - ``*_act`` → action-kernel binary (0.8/0.2) from ``choice``
      - ``*bayes*`` → Bayes-optimal binary from stim history
      - else → true block ``pleft_schedule`` (BWM ``probabilityLeft``)
    '''
    if _split_uses_act_prior(split):
        _, p = action_kernel_priors(alpha, list(np.asarray(choice, dtype=float).reshape(-1)))
        return np.asarray(p, dtype=float)
    if _split_uses_bayes_prior(split):
        _, p = bayesian_priors(np.asarray(stim_side, dtype=float) < 0)
        return np.asarray(p, dtype=float)
    if pleft_schedule is None:
        raise ValueError('true-block stratum requires pleft_schedule')
    return np.asarray(pleft_schedule, dtype=float).reshape(-1)


def _stratum_mask_for_stream(split, stim_side, choice, pleft_schedule=None):
    '''Stim×prior mask on any stream (pseudo / donor); same targets as real elig.'''
    p = _stratum_prior_for_stream(split, choice, stim_side, pleft_schedule)
    return _stratum_mask_stim_pleft(stim_side, p, split)


def _ys_from_stratum_choices(choice, stratum_mask, n_elig, rng):
    '''Length-``n_elig`` boolean L labels from temporally ordered stratum trials.

    If more than ``n_elig`` stratum trials, take a contiguous window (random
    start) to preserve local temporal structure. Returns None if too few.
    '''
    if rng is None:
        rng = np.random.default_rng()
    choice = np.asarray(choice, dtype=float).reshape(-1)
    idx = np.flatnonzero(np.asarray(stratum_mask, dtype=bool))
    if len(idx) < n_elig:
        return None
    if len(idx) > n_elig:
        start = int(rng.integers(0, len(idx) - n_elig + 1))
        idx = idx[start:start + n_elig]
    return choice[idx] == 1


def _ys_from_stratum_labels(label_bool, stratum_mask, n_elig, rng):
    '''Length-``n_elig`` boolean labels from a stratum (contiguous window).'''
    if rng is None:
        rng = np.random.default_rng()
    labels = np.asarray(label_bool, dtype=bool).reshape(-1)
    idx = np.flatnonzero(np.asarray(stratum_mask, dtype=bool))
    if len(idx) < n_elig:
        return None
    if len(idx) > n_elig:
        start = int(rng.integers(0, len(idx) - n_elig + 1))
        idx = idx[start:start + n_elig]
    return labels[idx]


def _feedback_from_choice_stim(choice, stim_is_left):
    '''Derive feedbackType (±1) from choice and stim side (correct=1).'''
    choice = np.asarray(choice, dtype=float).reshape(-1)
    stim_is_left = np.asarray(stim_is_left, dtype=bool).reshape(-1)
    correct = ((choice == 1) & stim_is_left) | ((choice == -1) & ~stim_is_left)
    return np.where(correct, 1.0, -1.0)


def _act_block_conditioning_spec(split):
    '''Conditioning for act_block prior L–R (labels = prior; not in mask).

    Default stratum is **stim × choice** (± contrast). Feedback is **not** a
    separate factor: for those splits, stim×choice already selects f1 vs f2
    (e.g. stim_l + choice_l ⇒ correct; stim_l + choice_r ⇒ incorrect).

    Unsplit (model analog of stim-side / choice-side pooling):
      - ``act_block_duringstim_{l,r}`` — stim side only (no choice / f1/f2)
      - ``act_block_duringchoice_{l,r}`` — choice side only (no stim / f1/f2)
      - ``act_block_duringstim_fully_unsplit`` / ``duringchoice_fully_unsplit``
        — no stim/choice/f1/f2 (all biased trials in the analysis window)
      - ``act_block_only`` — no stim/choice stratum (ITI window)

    Returns dict: stim_is_left (bool|None), choice (±1|None), contrast (float|None).
    '''
    contrast = contrast_from_split(split)
    name = split
    if contrast is not None:
        name = re.sub(r'(_c)?([0-9]*\.?[0-9]+)$', '', split)
    if name in ('act_block_only', 'bayes_block_only', 'block_only') or (
            'fully_unsplit' in name):
        return {
            'stim_is_left': None, 'choice': None, 'contrast': contrast,
        }
    if name in ('act_block_duringstim_l', 'block_duringstim_l',
                'bayes_block_duringstim_l'):
        return {'stim_is_left': True, 'choice': None, 'contrast': contrast}
    if name in ('act_block_duringstim_r', 'block_duringstim_r',
                'bayes_block_duringstim_r'):
        return {'stim_is_left': False, 'choice': None, 'contrast': contrast}
    if name in ('act_block_duringchoice_l', 'bayes_block_duringchoice_l'):
        return {'stim_is_left': None, 'choice': 1.0, 'contrast': contrast}
    if name in ('act_block_duringchoice_r', 'bayes_block_duringchoice_r'):
        return {'stim_is_left': None, 'choice': -1.0, 'contrast': contrast}

    stim_is_left = None
    if 'duringstim_l' in name or re.search(r'(?:^|_)stim_l(?:_|$)', name):
        stim_is_left = True
    elif 'duringstim_r' in name or re.search(r'(?:^|_)stim_r(?:_|$)', name):
        stim_is_left = False

    choice = None
    if 'choice_l' in name:
        choice = 1.0
    elif 'choice_r' in name:
        choice = -1.0

    return {
        'stim_is_left': stim_is_left,
        'choice': choice,
        'contrast': contrast,
    }


def _block_conditioning_mask(
        spec, stim_is_left, choice, contrast_left=None, contrast_right=None,
        feedback=None):
    '''Boolean mask for act_block conditioning (stim × choice ± contrast).

    ``feedback`` is ignored (kept for call-site compat); stim×choice implies
    the f1/f2 category used in split names.
    '''
    del feedback  # redundant with stim × choice for these splits
    choice = np.asarray(choice, dtype=float).reshape(-1)
    stim_is_left = np.asarray(stim_is_left, dtype=bool).reshape(-1)
    n = len(choice)
    if len(stim_is_left) != n:
        return None
    mask = np.ones(n, dtype=bool)
    if spec.get('stim_is_left') is True:
        mask &= stim_is_left
    elif spec.get('stim_is_left') is False:
        mask &= ~stim_is_left
    if spec.get('choice') is not None:
        mask &= np.isclose(choice, float(spec['choice']))
    cval = spec.get('contrast')
    if cval is not None:
        if contrast_left is None or contrast_right is None:
            return None
        cl = np.asarray(contrast_left, dtype=float).reshape(-1)
        cr = np.asarray(contrast_right, dtype=float).reshape(-1)
        if not (len(cl) == len(cr) == n):
            return None
        if spec.get('stim_is_left') is True:
            mask &= np.isclose(cl, float(cval))
        elif spec.get('stim_is_left') is False:
            mask &= np.isclose(cr, float(cval))
        else:
            cmag = np.nanmax(np.c_[cl, cr], axis=1)
            mask &= np.isclose(cmag, float(cval))
    elif spec.get('stim_is_left') is True and contrast_left is not None:
        cl = np.asarray(contrast_left, dtype=float).reshape(-1)
        if len(cl) == n:
            mask &= ~np.isnan(cl)
    elif spec.get('stim_is_left') is False and contrast_right is not None:
        cr = np.asarray(contrast_right, dtype=float).reshape(-1)
        if len(cr) == n:
            mask &= ~np.isnan(cr)
    return mask


def _donor_block_prior_labels(rec, split):
    '''Session-length boolean prior-L labels for an act_block Harris donor.

    Matches recipient ``get_d_vars``:
      - drop true 0.5 blocks for the keep mask
      - **act**: kernel on the remaining choice sequence, or ``act_binary``
        when the record is a standard full-session view
      - **bayes**: ``bayesian_priors`` on the **full** stim history (needs 0.5
        blocks), then restrict labels to the keep mask
      - **true**: ``pleft_true`` on keep; ``block_only`` ITI lags to t−1
        (drop first biased trial)
    Returns ``(labels_bool, keep_mask)`` on the **full** donor length, or
    ``(None, None)`` if unusable. ``keep_mask`` is True on non-0.5 trials
    (and not the first biased trial for true-block ITI).
    '''
    rec = _donor_analysis_rec(rec, split)
    if rec.get('_legacy'):
        return None, None
    ch = np.asarray(rec['choice'], dtype=float).reshape(-1)
    pleft = np.asarray(rec['pleft_true'], dtype=float).reshape(-1)
    stim = np.asarray(rec['stim_is_left'], dtype=bool).reshape(-1)
    if not (len(ch) == len(pleft) == len(stim)):
        return None, None
    keep = ~np.isclose(pleft, 0.5)
    if int(keep.sum()) < 2 * min_trials_per_side:
        return None, None
    ch_k = ch[keep]
    if _split_uses_act_prior(split) and rec.get('act_binary') is not None:
        pbin = np.asarray(rec['act_binary'], dtype=float).reshape(-1)
        if len(pbin) != len(ch):
            return None, None
        lab_k = pbin[keep] == 0.8
    elif _split_uses_act_prior(split):
        _, pbin = action_kernel_priors(alpha, list(ch_k))
        lab_k = np.asarray(pbin, dtype=float) == 0.8
    elif _split_uses_bayes_prior(split):
        _, pbin = bayesian_priors(stim)
        lab_k = np.asarray(pbin, dtype=float)[keep] == 0.8
    elif _is_true_block_iti_split(split):
        return _lag_true_block_iti_donor_labels(pleft, keep)
    else:
        lab_k = np.isclose(pleft[keep], 0.8)
    labels = np.zeros(len(ch), dtype=bool)
    labels[keep] = lab_k
    return labels, keep


def _donor_block_conditioning_mask(rec, split, keep=None):
    '''Conditioning mask on a donor for act_block Harris (None if unusable).

    Always restricted to non-0.5 true-block trials (same as recipient). For
    ``act_block_only`` / ``*_fully_unsplit`` that is the full biased-block
    session (no stim/choice stratum). For unsplit
    ``act_block_duringstim_{l,r}`` / ``duringchoice_{l,r}`` that is stim-side
    only or choice-side only. For choice×stim splits, further intersect
    stim × choice (±c).
    '''
    rec = _donor_analysis_rec(rec, split)
    if rec.get('_legacy'):
        return None
    if keep is None:
        _labels, keep = _donor_block_prior_labels(rec, split)
        if keep is None:
            return None
    spec = _act_block_conditioning_spec(split)
    cond = _block_conditioning_mask(
        spec,
        stim_is_left=rec['stim_is_left'],
        choice=rec['choice'],
        contrast_left=rec.get('contrast_left'),
        contrast_right=rec.get('contrast_right'),
    )
    if cond is None:
        return None
    return np.asarray(cond, dtype=bool) & np.asarray(keep, dtype=bool)


def _sample_actkernel_choice_ys(elig_idx, trials, fit, rng=None,
                                max_tries=HARRIS_MAX_TRIES,
                                mode='unconstrained', split=None,
                                actkernel_pseudo_len_factor=None,
                                actkernel_late_sticky=False):
    '''
    Draw one ActionKernel null label vector on eligible trials.

    ``mode``:
      - ``unconstrained``: pseudo session; labels at calendar ``elig_idx``
      - ``strat``: pseudo session; labels from stim×prior stratum on the pseudo
      - ``fixedstim``: choices on real stim/side; labels at ``elig_idx``
    '''
    def _ok(ys):
        return (ys is not None
                and int(ys.sum()) >= min_trials_per_side
                and int((~ys).sum()) >= min_trials_per_side)

    syn = _syn()
    theta = fit['params'] if isinstance(fit, dict) else fit
    elig_idx = np.asarray(elig_idx, dtype=int)
    n_elig = len(elig_idx)
    sim_model = fit.get('sim_model') if isinstance(fit, dict) else None
    if rng is None:
        rng = np.random.default_rng()
    n_pseudo = (_strat_pseudo_n_trials(trials, actkernel_pseudo_len_factor)
                if mode == 'strat' else None)

    last_ys = None
    for _ in range(max_tries):
        seed = int(rng.integers(0, 2**31 - 1))
        if mode == 'fixedstim':
            out = syn.synthetic_choices_fixed_stim(
                trials, params=theta, n=1, seed=seed, model=sim_model,
                late_sticky=actkernel_late_sticky)
            ch = np.asarray(out['choice'], dtype=float).reshape(-1)
            ys = ch[elig_idx] == 1
        elif mode == 'strat':
            ps = syn.make_synthetic_session(
                trials, theta, seed=seed, n_trials=n_pseudo,
                late_sticky=actkernel_late_sticky)
            ch = np.asarray(ps['choice'], dtype=float).reshape(-1)
            side = np.asarray(ps['stim_side'], dtype=float).reshape(-1)
            mask = _stratum_mask_for_stream(
                split, side, ch,
                pleft_schedule=np.asarray(ps['probabilityLeft'], dtype=float))
            ys = _ys_from_stratum_choices(ch, mask, n_elig, rng)
        else:
            ps = syn.make_synthetic_session(
                trials, theta, seed=seed, late_sticky=actkernel_late_sticky)
            ch = np.asarray(ps['choice'], dtype=float).reshape(-1)
            ys = ch[elig_idx] == 1
        last_ys = ys
        if _ok(ys):
            return ys
    # Do not silently fall back to unconstrained elig_idx for strat — that
    # reintroduces the n_L/n_R imbalance bug. Caller must reject None / !_ok.
    return last_ys


def _stream_acc_path(split, shard=None):
    '''Checkpoint path. shard=None → {split}.npy; else {split}.shard{k}.npy.

    ``split`` may be logical; ``RES_FILE_SUFFIX`` is applied for on-disk names.
    '''
    name = output_split_name(split)
    if shard is None:
        return pth_stream_acc / f'{name}.npy'
    return pth_stream_acc / f'{name}.shard{int(shard)}.npy'


def _record_skip(split, eid_probe, reason, shard=None):
    '''Append one skipped insertion (e.g. no Harris donor) to the split's skip log.'''
    import json
    name = output_split_name(split)
    tag = '' if shard is None else f'.shard{int(shard)}'
    path = pth_stream_acc / f'{name}{tag}.skipped.jsonl'
    with open(path, 'a') as fh:
        fh.write(json.dumps({'insertion': str(eid_probe), 'reason': str(reason)}) + '\n')


def _write_skip_summary(split, pooled_keys=()):
    '''Collapse the skip logs into ``{split}_skipped.json`` next to the results.

    An insertion that was later pooled (a restart succeeded) is not listed.
    '''
    import json
    name = output_split_name(split)
    paths = [pth_stream_acc / f'{name}.skipped.jsonl']
    paths += sorted(pth_stream_acc.glob(f'{name}.shard*.skipped.jsonl'))
    skipped = {}
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # partial line from a job killed mid-write
            skipped[rec['insertion']] = rec['reason']
    pooled = set(map(str, pooled_keys))
    skipped = {k: v for k, v in skipped.items() if k not in pooled}
    out = Path(pth_res, f'{name}_skipped.json')
    out.write_text(json.dumps(
        {'n_pooled': len(pooled), 'n_skipped': len(skipped), 'skipped': skipped},
        indent=1))
    print(f'  skipped insertions: {len(skipped)} (pooled {len(pooled)}) -> {out.name}')
    return skipped


def _stream_acc_shard_paths(split):
    '''All existing shard checkpoint files for a split (sorted by shard index).'''
    name = output_split_name(split)
    paths = sorted(pth_stream_acc.glob(f'{name}.shard*.npy'))
    return paths


def perseveration_run_mask(choice, stim_is_left, contrast_mag, min_run=STICKY_MIN_RUN):
    '''
    Boolean mask: True on the **tail** of same-choice runs of length ≥ ``min_run``
    that are poorly explained by non-zero-contrast stimuli.

    For a poorly explained run of length L ≥ min_run, keep the first
    ``min_run - 1`` trials and drop only trials from position ``min_run``
    onward (1-based within the run). Short same-side streaks stay intact.

    A run is poorly explained if, among trials with contrast_mag > 0, at least
    one stim side disagrees with the perseverated choice — or if the run has
    no non-zero-contrast trials at all. Block identity is ignored.
    '''
    choice = np.asarray(choice, dtype=float)
    stim_is_left = np.asarray(stim_is_left, dtype=bool)
    contrast_mag = np.asarray(contrast_mag, dtype=float)
    n = len(choice)
    out = np.zeros(n, dtype=bool)
    if n == 0:
        return out
    keep_head = max(int(min_run) - 1, 0)

    def _stim_matches_choice(i, ch):
        left = bool(stim_is_left[i])
        return (ch == 1 and left) or (ch == -1 and (not left))

    t = 0
    while t < n:
        ch = choice[t]
        if ch not in (-1.0, 1.0):
            t += 1
            continue
        t1 = t + 1
        while t1 < n and choice[t1] == ch:
            t1 += 1
        run_len = t1 - t
        if run_len >= min_run:
            nz = [i for i in range(t, t1) if contrast_mag[i] > 0]
            poorly = (len(nz) == 0) or any(
                not _stim_matches_choice(i, ch) for i in nz)
            if poorly:
                # Tail only: drop from 0-based offset keep_head within the run.
                out[t + keep_head:t1] = True
        t = t1
    return out


def late_session_mask(n_trials, late_frac=STICKY_LATE_FRAC):
    '''True on the last ``late_frac`` of trials (session temporal order).'''
    n = int(n_trials)
    keep_n = int(np.floor((1.0 - float(late_frac)) * n))
    mask = np.zeros(n, dtype=bool)
    if keep_n < n:
        mask[keep_n:] = True
    return mask


def sticky_trial_exclusion_mask(trials, late_frac=STICKY_LATE_FRAC,
                                min_run=STICKY_MIN_RUN):
    '''
    Trials to drop: last ``late_frac`` of the session OR the **tail** of
    perseveration runs (≥ ``min_run`` same choice, poorly explained by non-0
    contrast stim; first ``min_run - 1`` trials of each such run are kept).

    Returns (drop_mask, info_dict). drop_mask True → exclude.
    '''
    choice = np.asarray(
        trials['choice'].to_numpy() if hasattr(trials['choice'], 'to_numpy')
        else trials['choice'], dtype=float)
    cl = np.asarray(
        trials['contrastLeft'].to_numpy()
        if hasattr(trials['contrastLeft'], 'to_numpy')
        else trials['contrastLeft'], dtype=float)
    cr = np.asarray(
        trials['contrastRight'].to_numpy()
        if hasattr(trials['contrastRight'], 'to_numpy')
        else trials['contrastRight'], dtype=float)
    stim_is_left = np.isnan(cr)
    contrast_mag = np.zeros(len(choice), dtype=float)
    contrast_mag[stim_is_left] = np.nan_to_num(cl[stim_is_left], nan=0.0)
    contrast_mag[~stim_is_left] = np.nan_to_num(cr[~stim_is_left], nan=0.0)

    late = late_session_mask(len(choice), late_frac=late_frac)
    pers = perseveration_run_mask(
        choice, stim_is_left, contrast_mag, min_run=min_run)
    drop = late | pers
    info = {
        'late_frac': float(late_frac),
        'min_run': int(min_run),
        'pers_mode': 'tail',
        'n_trials': int(len(choice)),
        'n_late': int(late.sum()),
        'n_perseveration': int(pers.sum()),
        'n_drop': int(drop.sum()),
        'n_keep': int((~drop).sum()),
        'n_drop_late_only': int((late & ~pers).sum()),
        'n_drop_pers_only': int((pers & ~late).sum()),
        'n_drop_both': int((late & pers).sum()),
    }
    return drop, info


def apply_sticky_trial_exclusion(trials, late_frac=STICKY_LATE_FRAC,
                                 min_run=STICKY_MIN_RUN):
    '''Return filtered trials table + exclusion info (keeps temporal order).'''
    drop, info = sticky_trial_exclusion_mask(
        trials, late_frac=late_frac, min_run=min_run)
    keep = ~drop
    if hasattr(trials, 'iloc'):
        out = trials.iloc[np.where(keep)[0]].copy()
    else:
        out = {k: np.asarray(v)[keep] for k, v in trials.items()}
    print(
        f'sticky exclusion: keep {info["n_keep"]}/{info["n_trials"]} '
        f'(late={info["n_late"]}, pers={info["n_perseveration"]}, '
        f'drop={info["n_drop"]})')
    return out, info


def configure_excl_sticky_output_dirs(cache_dir=None):
    '''Point pth_res / stream_acc at manifold/res_excl_sticky (avoid overwrite).'''
    global pth_res, pth_stream_acc
    root = Path(cache_dir or one.cache_dir)
    pth_res = root / 'manifold' / 'res_excl_sticky'
    pth_res.mkdir(parents=True, exist_ok=True)
    pth_stream_acc = pth_res / '_stream_acc'
    pth_stream_acc.mkdir(parents=True, exist_ok=True)
    print(f'excl-sticky outputs -> {pth_res}')
    return pth_res


def configure_standard_output_dirs(cache_dir=None):
    '''Point pth_res / stream_acc at manifold/res_standard (avoid overwrite).'''
    global pth_res, pth_stream_acc
    root = Path(cache_dir or one.cache_dir)
    pth_res = root / 'manifold' / 'res_standard'
    pth_res.mkdir(parents=True, exist_ok=True)
    pth_stream_acc = pth_res / '_stream_acc'
    pth_stream_acc.mkdir(parents=True, exist_ok=True)
    print(f'standard outputs -> {pth_res}')
    return pth_res


def _standard_act_pack(full):
    '''Subjective-prior labels on a full session, including masked and 0.5 trials.

    Action kernel (α=0.2) on the full choice sequence, and the Bayes-optimal
    prior on the full stimulus-side sequence (Findling et al. compute
    ``optimal_Bayesian`` on the full SessionLoader table and mask afterwards).
    '''
    choice = full['choice'].to_numpy(dtype=float)
    cont, binary = action_kernel_priors(alpha, list(choice))
    stim_is_left = ~np.isnan(full['contrastLeft'].to_numpy(dtype=float))
    # No-choice trials (choice 0 / NaN) hold the belief, as in Findling.
    has_choice = np.isin(choice, (-1.0, 1.0))
    b_cont, b_bin = bayesian_priors(stim_is_left, update=has_choice)
    return {
        'index': np.asarray(full.index),
        'continuous': np.asarray(cont, dtype=float),
        'binary': np.asarray(binary, dtype=float),
        'bayes_continuous': np.asarray(b_cont, dtype=float),
        'bayes_binary': np.asarray(b_bin, dtype=float),
        'bayes_hold_nochoice': True,
        'true_pleft': full['probabilityLeft'].to_numpy(dtype=float),
    }


def attach_standard_act_prior(cache):
    '''Compute the full-session act prior once per insertion and stash it.

    The insertion cache only keeps masked trials. Their index is the row in
    the unmasked ``load_trials_and_mask`` table, so later splits can look up
    labels without recomputing the kernel.
    '''
    pack = cache.get('standard_act')
    if pack is not None and pack.get('bayes_hold_nochoice'):
        return cache
    eid = cache.get('eid')
    if eid is None:
        raise RuntimeError('standard act prior needs eid on the insertion cache')
    full = _session_trials_full(eid, truncate_to_pass=True)
    cache['standard_act'] = _standard_act_pack(full)
    return cache


def apply_standard_act_prior(trials, pack):
    '''Write full-session act labels onto masked trials, then drop true 0.5.

    ``pack['index']`` is the full session. ``trials.index`` must be a subset.
    The drop uses the true block, not the overwritten act label (that label
    is only 0.8 or 0.2).
    '''
    pos = pd.Index(pack['index']).get_indexer(np.asarray(trials.index))
    if np.any(pos < 0):
        raise RuntimeError(
            'standard act prior: masked trial index is not in the full session')
    out = trials.copy()
    out['true_priors'] = np.asarray(pack['true_pleft'], dtype=float)[pos]
    out['act_priors'] = np.asarray(pack['continuous'], dtype=float)[pos]
    out['probabilityLeft'] = np.asarray(pack['binary'], dtype=float)[pos]
    if 'bayes_binary' in pack:
        out['bayes_priors'] = np.asarray(
            pack['bayes_continuous'], dtype=float)[pos]
        out['_bayes_binary'] = np.asarray(pack['bayes_binary'], dtype=float)[pos]
    # Row in the full session and its length: ITI nulls draw labels on the
    # full session, then keep these rows (same thinning as the real labels).
    out['_full_pos'] = pos.astype(int)
    out['_n_full'] = int(len(pack['index']))
    keep = ~np.isclose(out['true_priors'].to_numpy(dtype=float), 0.5)
    return out.loc[keep]


def _null_labels(split, ntr, dx, choices=None, strata=None,
                 iti_pos=None, n_full=None):
    '''One boolean trial label vector for a null draw.

    ``choices``: choice (±1) in temporal trial order (same as sorted dx[:,1]).
    Used for stim_block nulls (shuffle stim-side labels within choice class).

    ``strata``: optional stratum id per trial in temporal order; labels are
    permuted within each stratum (e.g. |c| for the contrast-bin prior splits).

    ``*block_only*`` uses ``generate_pseudo_blocks`` (0.8/0.2 runs), including
    the standard pipeline's ``act_block_only``. Every other split permutes
    the observed labels.

    ``iti_pos`` / ``n_full`` (standard path): the pseudo blocks span the full
    session and are read at the kept rows, in temporal order, so mask gaps
    shorten the null's runs as they do the real labels'.
    '''
    if 'block_only' in split and iti_pos is not None:
        pb = np.asarray(generate_pseudo_blocks(int(n_full), first5050=0))
        return np.isclose(pb[np.asarray(iti_pos, dtype=int)], 0.8)
    if 'block_only' in split:
        if _is_true_block_iti_split(split):
            # Observed labels are pLeft[t-1] on ntr trials (first dropped).
            pb = generate_pseudo_blocks(ntr + 1, first5050=0)
            return np.asarray(pb)[1:] == 0.8
        return generate_pseudo_blocks(ntr, first5050=0) == 0.8
    order = np.argsort(dx[:, 1])
    tr_c = dx[order][:, 0]
    if 'stim_block' in split and choices is not None:
        # Port of choicestim_analysis: shuffle stim sides within choice classes.
        tr_c2 = np.array(tr_c, copy=True)
        y_ = np.asarray(choices)
        for cc in [y_ == 1, y_ != 1]:
            r = tr_c[cc]
            tr_c2[cc] = np.array(random.sample(list(r), len(r)))
        return tr_c2 == 1
    if strata is not None:
        tr_c2 = np.array(tr_c, copy=True)
        strata = np.asarray(strata)
        for g in np.unique(strata):
            cc = strata == g
            r = tr_c[cc]
            tr_c2[cc] = np.array(random.sample(list(r), len(r)))
        return tr_c2 == 1
    tr_c2 = np.array(random.sample(list(tr_c), len(tr_c)))
    return tr_c2 == 1


def _region_perm_metrics(m0, m1, v0, v1, b, half1, half2, ys, reg_mask):
    '''
    Regional distance curves for one (true or null) label split.
    Returns region-summed (d_var_m, d_euc_m, d_xnobis) each shape (nbins,).
    '''
    m0_r = m0[reg_mask]
    m1_r = m1[reg_mask]
    v0_r = v0[reg_mask]
    v1_r = v1[reg_mask]
    d_var = (((m0_r - m1_r) / ((v0_r + v1_r) ** 0.5)) ** 2)
    d_euc = (m0_r - m1_r) ** 2
    if DEBIAS_EUC:
        # m0/v0 are the ``ys`` class in every caller (shuffle bins[0] included).
        # Pooled variance of all trials (within + between, ddof=1) is the same
        # for every labeling, so a fixed-count shuffle only shifts by a constant.
        # Per-class variances were too noisy with ~5-trial minority classes.
        n0 = int(np.sum(ys))
        n1 = int(len(ys) - n0)
        n = max(n0 + n1, 2)
        var_all = ((n0 * v0_r + n1 * v1_r) / n
                   + (n0 * n1 / n ** 2) * (m0_r - m1_r) ** 2) * n / (n - 1)
        d_euc = d_euc - var_all * (1.0 / max(n0, 1) + 1.0 / max(n1, 1))

    m1_h1 = b[half1 & ys][:, reg_mask, :].mean(axis=0)
    m0_h1 = b[half1 & ~ys][:, reg_mask, :].mean(axis=0)
    m1_h2 = b[half2 & ys][:, reg_mask, :].mean(axis=0)
    m0_h2 = b[half2 & ~ys][:, reg_mask, :].mean(axis=0)
    dmu_h1 = m1_h1 - m0_h1
    dmu_h2 = m1_h2 - m0_h2
    var_pooled = 0.5 * (v0_r + v1_r)
    inv_var = 1.0 / (var_pooled + 1e-12)
    d_xcv_bins = np.nansum(dmu_h1 * inv_var * dmu_h2, axis=0)

    return np.nansum(d_var, axis=0), np.sum(d_euc, axis=0), d_xcv_bins


def _compute_control_D(b, bins, acs, acs1, dx, half1, half2, ntr, nrand, split,
                       null_batch_size=NULL_BATCH_SIZE, choices=None,
                       strata=None, iti_pos=None, n_full=None):
    '''
    Batched null loop: one full-tensor mean/var per null, then regional metrics.
    Matches original loop order (perm outer, region inner) without materialising
    ws of shape (2*(nrand+1), n_neurons, nbins).
    '''
    m0_true = bins[0].mean(axis=0)
    m1_true = bins[1].mean(axis=0)
    v0_true = bins[0].var(axis=0)
    v1_true = bins[1].var(axis=0)
    ys_true = dx[np.argsort(dx[:, 1])][:, 0].astype(bool)

    regs = list(Counter(acs).keys())
    reg_masks = {reg: (acs == reg) for reg in regs}
    D = {
        reg: {
            'nclus': int(np.sum(acs1 == reg)),
            'd_vars': [],
            'd_eucs': [],
            'd_xnobis': [],
        }
        for reg in regs
    }
    label_perms = [ys_true]

    def _append_perm(m0, m1, v0, v1, ys):
        for reg in regs:
            dv, de, dxn = _region_perm_metrics(
                m0, m1, v0, v1, b, half1, half2, ys, reg_masks[reg])
            D[reg]['d_vars'].append(dv)
            D[reg]['d_eucs'].append(de)
            D[reg]['d_xnobis'].append(dxn)

    # j=0: true condition means from bins (not label-shuffled on b)
    _append_perm(m0_true, m1_true, v0_true, v1_true, ys_true)

    for batch_start in range(0, nrand, null_batch_size):
        batch_end = min(batch_start + null_batch_size, nrand)
        for _ in range(batch_start, batch_end):
            ys = _null_labels(split, ntr, dx, choices=choices, strata=strata,
                              iti_pos=iti_pos, n_full=n_full)
            label_perms.append(ys)
            _append_perm(
                b[ys].mean(axis=0), b[~ys].mean(axis=0),
                b[ys].var(axis=0), b[~ys].var(axis=0),
                ys,
            )

    d_var = (((m0_true - m1_true) / ((v0_true + v1_true) ** 0.5)) ** 2)
    d_euc = (m0_true - m1_true) ** 2
    return {
        'acs': acs,
        'acs1': acs1,
        'd_vars': d_var,
        'd_eucs': d_euc,
        'ws': np.array([m0_true, m1_true])[:ntravis],
        'uperms': len(np.unique([str(x.astype(int)) for x in label_perms])),
        'D': D,
    }


def _choice_donors_candidates():
    '''Possible on-disk locations for the Harris donor bank.'''
    root = Path(one.cache_dir, 'manifold')
    return [root / 'choice_donors.npy', root / 'res' / 'choice_donors.npy']


def _choice_donors_path():
    '''Write path for a newly built bank (canonical ``manifold/choice_donors.npy``).'''
    return Path(one.cache_dir, 'manifold', 'choice_donors.npy')


def _choice_donors_standard_path():
    '''Harris bank whose act labels use the standard full-session kernel.'''
    return Path(one.cache_dir, 'manifold', 'choice_donors_standard.npy')


def _donor_analysis_rec(rec, split):
    '''Donor fields on the analysis trials for ``split``.

    A standard-act record stores stim- and move-aligned views. Each view is
    already masked and true-0.5-dropped, and ``act_binary`` is the full-session
    kernel indexed onto those rows. Other records are the masked table from
    ``choice_donors.npy``.
    '''
    if isinstance(rec, dict) and rec.get('standard_act') and 'views' in rec:
        st = saturation_for_split(split)
        key = 'move' if st == 'saturation_move_minus02' else 'stim'
        view = (rec.get('views') or {}).get(key)
        if not isinstance(view, dict):
            return {
                'choice': np.zeros(0, dtype=float),
                'stim_is_left': np.zeros(0, dtype=bool),
                'pleft_true': np.zeros(0, dtype=float),
                '_legacy': True,
            }
        return _normalize_donor_rec(view)
    return _normalize_donor_rec(rec)


def _usable_standard_donor_view(view):
    '''A saturation view can donate when it has enough biased trials.'''
    if not isinstance(view, dict) or 'choice' not in view or 'act_binary' not in view:
        return False
    ch = np.asarray(view['choice'], dtype=float).reshape(-1)
    ab = np.asarray(view['act_binary'], dtype=float).reshape(-1)
    return len(ch) == len(ab) and len(ch) >= 2 * min_trials_per_side


def _standard_donor_view(trials_kept, pack):
    '''Mask already applied. Drop true 0.5; keep the full-session kernel.'''
    out = apply_standard_act_prior(trials_kept, pack)
    cr = out['contrastRight'].to_numpy(dtype=float)
    cl = out['contrastLeft'].to_numpy(dtype=float)
    return {
        'choice': out['choice'].to_numpy(dtype=float),
        'stim_is_left': np.isnan(cr),
        'pleft_true': np.asarray(out['true_priors'], dtype=float),
        'contrast_left': cl,
        'contrast_right': cr,
        'act_binary': np.asarray(out['probabilityLeft'], dtype=float),
    }


def _normalize_donor_rec(rec):
    '''
    Donor bank entry → dict with choice, stim_is_left, pleft_true
    (+ optional contrast_left / contrast_right for contrast-conditioned Harris).

    Backward compatible with legacy ``{eid: choice_array}`` and incomplete
    dicts (missing stim/pleft → marked ``_legacy``, unusable for re-strat).
    '''
    if isinstance(rec, dict) and 'choice' in rec:
        ch = np.asarray(rec['choice'], dtype=float)
        if 'stim_is_left' not in rec or 'pleft_true' not in rec:
            return {
                'choice': ch,
                'stim_is_left': np.zeros(len(ch), dtype=bool),
                'pleft_true': np.full(len(ch), np.nan),
                '_legacy': True,
            }
        stim = np.asarray(rec['stim_is_left'], dtype=bool)
        pleft = np.asarray(rec['pleft_true'], dtype=float)
        if not (len(ch) == len(stim) == len(pleft)):
            return {
                'choice': ch,
                'stim_is_left': np.zeros(len(ch), dtype=bool),
                'pleft_true': np.full(len(ch), np.nan),
                '_legacy': True,
            }
        out = {
            'choice': ch,
            'stim_is_left': stim,
            'pleft_true': pleft,
        }
        if 'contrast_left' in rec and 'contrast_right' in rec:
            cl = np.asarray(rec['contrast_left'], dtype=float)
            cr = np.asarray(rec['contrast_right'], dtype=float)
            if len(cl) == len(ch) and len(cr) == len(ch):
                out['contrast_left'] = cl
                out['contrast_right'] = cr
        if 'act_binary' in rec:
            ab = np.asarray(rec['act_binary'], dtype=float).reshape(-1)
            if len(ab) == len(ch):
                out['act_binary'] = ab
        return out
    ch = np.asarray(rec, dtype=float)
    return {
        'choice': ch,
        'stim_is_left': np.zeros(len(ch), dtype=bool),
        'pleft_true': np.full(len(ch), np.nan),
        '_legacy': True,
    }


def build_choice_donor_bank(restart=True):
    '''
    Scan manifold/insertion_cache for unique-eid trial metadata.

    Saved to manifold/choice_donors.npy as
    ``{eid: {choice, stim_is_left, pleft_true, contrast_left, contrast_right}}``.
    Choice Harris re-filters to stim×prior; act_block Harris re-filters to
    stim×choice×feedback (±contrast) and transplants prior labels.
    '''
    path = _choice_donors_path()
    if restart and path.exists():
        bank = np.load(path, allow_pickle=True).item()
        print(f'choice donor bank (cached): {len(bank)} eids -> {path}')
        return bank

    bank = {}
    cache_dir = Path(one.cache_dir, 'manifold', 'insertion_cache')
    if not cache_dir.exists():
        print(f'WARNING: no insertion_cache at {cache_dir}; donor bank empty')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, bank, allow_pickle=True)
        return bank

    for fpath in sorted(cache_dir.glob('*.npy')):
        try:
            cache = np.load(fpath, allow_pickle=True).item()
        except Exception as exc:
            print(f'WARNING: skip corrupt cache {fpath.name}: {exc}')
            continue
        eid = str(cache.get('eid') or '')
        if not eid or eid in bank:
            continue
        trials_by = cache.get('trials') or {}
        if not trials_by:
            continue
        # Prefer the longest saturation-masked table (most trials → larger
        # strata). Keys are satur types; values are trial DataFrames.
        tdf = max(trials_by.values(), key=lambda d: len(d))
        choice = np.asarray(
            tdf['choice'].to_numpy() if hasattr(tdf['choice'], 'to_numpy')
            else tdf['choice'], dtype=float)
        # Left stim present ↔ contrastRight is NaN (same as session-shuffle path).
        cr = tdf['contrastRight']
        cr = cr.to_numpy() if hasattr(cr, 'to_numpy') else np.asarray(cr)
        stim_is_left = np.isnan(cr.astype(float))
        pleft = tdf['probabilityLeft']
        pleft = np.asarray(
            pleft.to_numpy() if hasattr(pleft, 'to_numpy') else pleft,
            dtype=float)
        cl = tdf['contrastLeft']
        cl = np.asarray(
            cl.to_numpy() if hasattr(cl, 'to_numpy') else cl, dtype=float)
        cr = np.asarray(cr, dtype=float)
        if not (len(choice) == len(stim_is_left) == len(pleft)
                == len(cl) == len(cr)):
            print(f'WARNING: skip {eid}: length mismatch in donor fields')
            continue
        bank[eid] = {
            'choice': choice,
            'stim_is_left': stim_is_left,
            'pleft_true': pleft,
            'contrast_left': cl,
            'contrast_right': cr,
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, bank, allow_pickle=True)
    print(f'choice donor bank: {len(bank)} eids -> {path}')
    return bank


def build_standard_choice_donor_bank(restart=True):
    '''Per-eid stim and move views for Harris under the standard act prior.

    Kernel on the full session (bad trials and the unbiased block included),
    then the bad-trial and saturation mask, then drop true ``probabilityLeft
    == 0.5``. ``act_binary`` on each view is that kernel, not a kernel rerun
    on the kept choices. A view with fewer than ``2 * min_trials_per_side``
    biased trials is omitted; the other view is kept. ``restart=True``
    returns the file if it exists.
    '''
    path = _choice_donors_standard_path()
    if restart and path.exists():
        bank = np.load(path, allow_pickle=True).item()
        print(f'standard choice donor bank (cached): {len(bank)} eids -> {path}')
        return bank

    df = bwm_query(one)
    eids = sorted(df['eid'].astype(str).unique())
    all_trials = _aggregate_trials_table()
    bank = {}
    n_skip = 0
    for i, eid in enumerate(eids):
        try:
            trials, base_mask = _session_trials_and_mask(eid)
            pack = _standard_act_pack(trials)
            views = {}
            for key, st in (
                ('stim', 'saturation_stim_plus04'),
                ('move', 'saturation_move_minus02'),
            ):
                _, mask = _apply_saturation_mask(
                    trials, base_mask, one, eid, st, all_trials=all_trials)
                view = _standard_donor_view(trials[mask], pack)
                if not _usable_standard_donor_view(view):
                    print(f'  skip {eid} {key}: '
                          f'{len(view["choice"])} biased trials')
                    continue
                views[key] = view
            if not views:
                raise InsufficientTrials('no usable stim or move view')
            bank[str(eid)] = {'standard_act': True, 'views': views}
        except Exception as exc:
            if is_missing_local_data(exc, one):
                raise
            n_skip += 1
            print(f'  skip {eid}: {exc}')
        if (i + 1) % 25 == 0 or (i + 1) == len(eids):
            print(f'  standard donors {i + 1}/{len(eids)}  '
                  f'ok={len(bank)} skip={n_skip}', flush=True)
    if not bank:
        raise RuntimeError('standard choice donor bank is empty')
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, bank, allow_pickle=True)
    print(f'standard choice donor bank: {len(bank)} eids, '
          f'skip={n_skip} -> {path}')
    return bank


def load_choice_donor_bank(standard_act=False):
    '''Load donor bank; prefer the on-disk copy with the most eids.

    Checks ``manifold/choice_donors.npy`` and ``manifold/res/choice_donors.npy``
    so a tiny local smoke bank does not shadow a full ORCD export under res/.
    Builds from insertion_cache if none exist.

    ``standard_act=True`` loads ``choice_donors_standard.npy`` only.
    '''
    if standard_act:
        path = _choice_donors_standard_path()
        if not path.exists():
            raise FileNotFoundError(
                f'standard Harris needs {path}. Build it with '
                'scripts/run_goal2_splits.py --build-standard-choice-donors')
        bank = np.load(path, allow_pickle=True).item()
        if not isinstance(bank, dict) or not bank:
            raise FileNotFoundError(f'empty standard donor bank: {path}')
        print(f'standard choice donor bank: {len(bank)} eids <- {path}')
        return bank
    best_path, best_bank, best_n = None, None, -1
    for path in _choice_donors_candidates():
        if not path.exists():
            continue
        try:
            bank = np.load(path, allow_pickle=True).item()
        except Exception as exc:
            print(f'WARNING: could not load donor bank {path}: {exc}')
            continue
        n = len(bank) if isinstance(bank, dict) else 0
        if n > best_n:
            best_path, best_bank, best_n = path, bank, n
    if best_bank is not None:
        print(f'choice donor bank (cached): {best_n} eids <- {best_path}')
        return best_bank
    return build_choice_donor_bank(restart=False)


def _donor_stratum_mask(rec, split):
    '''Stim×prior mask on a donor session for ``split`` (None if unusable).'''
    rec = _donor_analysis_rec(rec, split)
    if rec.get('_legacy'):
        return None
    ch = rec['choice']
    stim_side = np.where(rec['stim_is_left'], -1.0, 1.0)
    try:
        ab = rec.get('act_binary')
        if ab is not None and _split_uses_act_prior(split):
            # Full-session kernel, already indexed to these kept trials.
            mask = _stratum_mask_stim_pleft(stim_side, ab, split)
        else:
            mask = _stratum_mask_for_stream(
                split, stim_side, ch, pleft_schedule=rec['pleft_true'])
    except ValueError:
        return None
    if len(mask) != len(ch):
        return None
    # Donor labels are ``choice == 1``; keep ±1 so a no-choice is not a right.
    return np.asarray(mask, dtype=bool) & np.isin(ch, (1.0, -1.0))


def _harris_donor_candidates(n_elig, donor_bank, eid, split):
    '''Donors with ≥ ``n_elig`` trials in the same stim×prior stratum as ``split``.

    Returns list of ``(choice, stratum_mask)`` (excludes recipient eid and
    legacy choice-only records).
    '''
    eid = str(eid)
    n_elig = int(n_elig)
    candidates = []
    n_legacy = 0
    n_short = 0
    for e, rec in (donor_bank or {}).items():
        if str(e) == eid:
            continue
        mask = _donor_stratum_mask(rec, split)
        if mask is None:
            n_legacy += 1
            continue
        # Same unwrapped view as the mask. A standard record keeps choice
        # inside stim/move views, not on the wrapper.
        view = _donor_analysis_rec(rec, split)
        ch = np.asarray(view['choice'], dtype=float).reshape(-1)
        if len(ch) != len(mask):
            n_legacy += 1
            continue
        if int(np.asarray(mask).sum()) < n_elig:
            n_short += 1
            continue
        candidates.append((ch, np.asarray(mask, dtype=bool)))
    return candidates, {'n_legacy': n_legacy, 'n_short': n_short}


def _sample_harris_ys(n_elig, donor_bank, eid, split, choices_true=None,
                      max_tries=HARRIS_MAX_TRIES, rng=None,
                      candidates=None):
    """
    Harris-style null labels: another session's choices from the **same**
    stim×prior stratum as ``split``, length-matched to ``n_elig``.

    Recipient stratification still defines which neural trials enter ``b``;
    donor choices are re-filtered to that stratum (not calendar ``elig_idx``).

    Returns None if no usable donor or no balanced draw within ``max_tries``
    (no circular-shift / observed-label fallback).
    """
    del choices_true  # kept for call-site back-compat; never used as fallback
    if rng is None:
        rng = np.random.default_rng()
    elif isinstance(rng, np.random.RandomState):
        rng = np.random.default_rng(rng.randint(0, 2**31 - 1))

    n_elig = int(n_elig)
    if candidates is None:
        candidates, _stats = _harris_donor_candidates(
            n_elig, donor_bank, eid, split)
    if not candidates:
        return None

    def _ok(ys):
        return (ys is not None
                and int(ys.sum()) >= min_trials_per_side
                and int((~ys).sum()) >= min_trials_per_side)

    for _ in range(max_tries):
        ch, mask = candidates[int(rng.integers(0, len(candidates)))]
        ys = _ys_from_stratum_choices(ch, mask, n_elig, rng)
        if _ok(ys):
            return ys
    return None


def _harris_label_key(ys):
    '''Stable key for a boolean/0-1 choice label vector.'''
    return np.asarray(ys, dtype=np.uint8).tobytes()


def _compute_control_D_harris(
        b, acs, acs1, choices_true, half1, half2, ntr, nrand, split,
        donor_bank, eid, elig_idx, null_batch_size=NULL_BATCH_SIZE):
    """
    Harris session-permutation null with donor-side stim×prior re-filtering.

    Observed distance uses real choices on recipient stim×prior–eligible trials.
    Each null draw takes another eid's choices from the **same** stim×prior
    stratum (true-block / act-binary / bayes), length-matched to ``n_elig``.

    **Unique nulls:** only distinct label patterns are kept (with-replacement
    duplicates are skipped). Sampling stops at ``nrand`` uniques, or earlier
    when the unique pool is exhausted (``HARRIS_UNIQUE_STALE_LIMIT``
    consecutive duplicate/reject draws). P-values then use this finite unique
    set (see ``_euc_curve_summary``), not a padded 2000 with repeats.

    If there are no stratum-matched donors, or no balanced unique draw can be
    obtained, raises ``InsufficientTrials`` (insertion skipped upstream).
    """
    del null_batch_size  # reserved; sampling is one donor draw per try
    choices_true = np.asarray(choices_true, dtype=float)
    ys_true = choices_true == 1
    m0_true = b[ys_true].mean(axis=0)
    m1_true = b[~ys_true].mean(axis=0)
    v0_true = b[ys_true].var(axis=0)
    v1_true = b[~ys_true].var(axis=0)

    regs = list(Counter(acs).keys())
    reg_masks = {reg: (acs == reg) for reg in regs}
    D = {
        reg: {
            'nclus': int(np.sum(acs1 == reg)),
            'd_vars': [],
            'd_eucs': [],
            'd_xnobis': [],
        }
        for reg in regs
    }
    label_perms = [ys_true]
    seen = {_harris_label_key(ys_true)}

    def _append_perm(m0, m1, v0, v1, ys):
        for reg in regs:
            dv, de, dxn = _region_perm_metrics(
                m0, m1, v0, v1, b, half1, half2, ys, reg_masks[reg])
            D[reg]['d_vars'].append(dv)
            D[reg]['d_eucs'].append(de)
            D[reg]['d_xnobis'].append(dxn)

    _append_perm(m0_true, m1_true, v0_true, v1_true, ys_true)

    eid = str(eid)
    elig_idx = np.asarray(elig_idx, dtype=int)
    n_elig = len(elig_idx)
    candidates, stats = _harris_donor_candidates(
        n_elig, donor_bank, eid, split)
    print(f'harris-null [{split}]: {len(candidates)} donors with '
          f'stratum≥{n_elig} (elig={n_elig}; '
          f'short={stats["n_short"]}, legacy={stats["n_legacy"]})')
    if not candidates:
        raise InsufficientTrials(
            f'harris-null [{split}]: no donor with ≥{n_elig} stratum trials; '
            f'skipping insertion (no calendar-index / circular-shift fallback)')

    def _ok(ys):
        return (ys is not None
                and int(ys.sum()) >= min_trials_per_side
                and int((~ys).sum()) >= min_trials_per_side)

    rng = np.random.default_rng()
    n_done = 0
    n_tries = 0
    n_stale = 0
    max_tries_total = max(nrand * HARRIS_MAX_TRIES, HARRIS_MAX_TRIES)
    stale_limit = max(HARRIS_UNIQUE_STALE_LIMIT, nrand)
    while n_done < nrand and n_stale < stale_limit:
        ys = _sample_harris_ys(
            n_elig, donor_bank, eid, split, rng=rng, candidates=candidates,
            max_tries=1)
        n_tries += 1
        if not _ok(ys):
            n_stale += 1
            if n_done == 0 and n_tries >= max_tries_total:
                raise InsufficientTrials(
                    f'harris-null [{split}]: 0 balanced unique donor draws '
                    f'after {n_tries} tries '
                    f'({len(candidates)} stratum-matched donors); '
                    f'skipping insertion')
            continue
        key = _harris_label_key(ys)
        if key in seen:
            n_stale += 1
            continue
        seen.add(key)
        n_stale = 0
        label_perms.append(ys)
        _append_perm(
            b[ys].mean(axis=0), b[~ys].mean(axis=0),
            b[ys].var(axis=0), b[~ys].var(axis=0),
            ys,
        )
        n_done += 1

    if n_done == 0:
        raise InsufficientTrials(
            f'harris-null [{split}]: no balanced unique donor draws '
            f'({len(candidates)} stratum-matched donors); skipping insertion')
    if n_done < nrand:
        print(f'harris-null [{split}]: unique pool saturated at '
              f'{n_done}/{nrand} (stale={n_stale}, tries={n_tries}, '
              f'donors={len(candidates)}); using unique null set only')

    d_var = (((m0_true - m1_true) / ((v0_true + v1_true) ** 0.5)) ** 2)
    d_euc = (m0_true - m1_true) ** 2
    return {
        'acs': acs,
        'acs1': acs1,
        'd_vars': d_var,
        'd_eucs': d_euc,
        'ws': np.array([m0_true, m1_true])[:ntravis],
        'uperms': len(label_perms),  # obs + unique nulls
        'D': D,
        'null_scheme': 'harris_session_permutation_unique',
        'harris_n_stratum_donors': len(candidates),
        'harris_n_unique_nulls': int(n_done),
    }


def _harris_block_donor_candidates(n_elig, donor_bank, eid, split):
    '''Donors with ≥ ``n_elig`` trials in the act_block conditioning stratum.'''
    eid = str(eid)
    n_elig = int(n_elig)
    candidates = []
    n_legacy = 0
    n_short = 0
    n_no_labels = 0
    for e, rec in (donor_bank or {}).items():
        if str(e) == eid:
            continue
        labels, keep = _donor_block_prior_labels(rec, split)
        if labels is None or keep is None:
            n_legacy += 1
            continue
        mask = _donor_block_conditioning_mask(rec, split, keep=keep)
        if mask is None:
            n_legacy += 1
            continue
        if len(labels) != len(mask):
            n_no_labels += 1
            continue
        if int(np.asarray(mask).sum()) < n_elig:
            n_short += 1
            continue
        candidates.append((np.asarray(labels, dtype=bool), np.asarray(mask, dtype=bool)))
    return candidates, {
        'n_legacy': n_legacy, 'n_short': n_short, 'n_no_labels': n_no_labels,
    }


def _sample_harris_block_ys(n_elig, donor_bank, eid, split, max_tries=HARRIS_MAX_TRIES,
                            rng=None, candidates=None):
    '''Harris null for act_block: donor prior labels in conditioning stratum.'''
    if rng is None:
        rng = np.random.default_rng()
    elif isinstance(rng, np.random.RandomState):
        rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    n_elig = int(n_elig)
    if candidates is None:
        candidates, _stats = _harris_block_donor_candidates(
            n_elig, donor_bank, eid, split)
    if not candidates:
        return None

    def _ok(ys):
        return (ys is not None
                and int(ys.sum()) >= min_trials_per_side
                and int((~ys).sum()) >= min_trials_per_side)

    for _ in range(max_tries):
        labels, mask = candidates[int(rng.integers(0, len(candidates)))]
        ys = _ys_from_stratum_labels(labels, mask, n_elig, rng)
        if _ok(ys):
            return ys
    return None


def _compute_control_D_harris_block(
        b, acs, acs1, labels_true, half1, half2, ntr, nrand, split,
        donor_bank, eid, elig_idx, null_batch_size=NULL_BATCH_SIZE):
    '''
    Harris unique-null for act_block prior L vs R.

    Recipient conditioning defines ``elig_idx`` / neural ``b``:
    stim × choice (± contrast) for f1/f2 splits; stim-side only for
    ``act_block_duringstim_{l,r}``; choice-side only for
    ``act_block_duringchoice_{l,r}``; none for ``act_block_only`` /
    ``*_fully_unsplit``.
    Observed labels = prior-L on those trials (act / bayes / true per split
    name). Each null transplants another eid's **prior** labels from the same
    conditioning stratum.
    '''
    del null_batch_size
    labels_true = np.asarray(labels_true, dtype=bool)
    ys_true = labels_true
    m0_true = b[ys_true].mean(axis=0)
    m1_true = b[~ys_true].mean(axis=0)
    v0_true = b[ys_true].var(axis=0)
    v1_true = b[~ys_true].var(axis=0)

    regs = list(Counter(acs).keys())
    reg_masks = {reg: (acs == reg) for reg in regs}
    D = {
        reg: {
            'nclus': int(np.sum(acs1 == reg)),
            'd_vars': [],
            'd_eucs': [],
            'd_xnobis': [],
        }
        for reg in regs
    }
    label_perms = [ys_true]
    seen = {_harris_label_key(ys_true)}

    def _append_perm(m0, m1, v0, v1, ys):
        for reg in regs:
            dv, de, dxn = _region_perm_metrics(
                m0, m1, v0, v1, b, half1, half2, ys, reg_masks[reg])
            D[reg]['d_vars'].append(dv)
            D[reg]['d_eucs'].append(de)
            D[reg]['d_xnobis'].append(dxn)

    _append_perm(m0_true, m1_true, v0_true, v1_true, ys_true)

    eid = str(eid)
    elig_idx = np.asarray(elig_idx, dtype=int)
    n_elig = len(elig_idx)
    candidates, stats = _harris_block_donor_candidates(
        n_elig, donor_bank, eid, split)
    print(f'harris-block-null [{split}]: {len(candidates)} donors with '
          f'cond≥{n_elig} (elig={n_elig}; short={stats["n_short"]}, '
          f'legacy={stats["n_legacy"]}, no_labels={stats["n_no_labels"]})')
    if not candidates:
        raise InsufficientTrials(
            f'harris-block-null [{split}]: no donor with ≥{n_elig} '
            f'conditioning trials; skipping insertion')

    def _ok(ys):
        return (ys is not None
                and int(ys.sum()) >= min_trials_per_side
                and int((~ys).sum()) >= min_trials_per_side)

    rng = np.random.default_rng()
    n_done = 0
    n_tries = 0
    n_stale = 0
    max_tries_total = max(nrand * HARRIS_MAX_TRIES, HARRIS_MAX_TRIES)
    stale_limit = max(HARRIS_UNIQUE_STALE_LIMIT, nrand)
    while n_done < nrand and n_stale < stale_limit:
        ys = _sample_harris_block_ys(
            n_elig, donor_bank, eid, split, rng=rng, candidates=candidates,
            max_tries=1)
        n_tries += 1
        if not _ok(ys):
            n_stale += 1
            if n_done == 0 and n_tries >= max_tries_total:
                raise InsufficientTrials(
                    f'harris-block-null [{split}]: 0 balanced unique donor '
                    f'draws after {n_tries} tries '
                    f'({len(candidates)} cond-matched donors); '
                    f'skipping insertion')
            continue
        key = _harris_label_key(ys)
        if key in seen:
            n_stale += 1
            continue
        seen.add(key)
        n_stale = 0
        label_perms.append(ys)
        _append_perm(
            b[ys].mean(axis=0), b[~ys].mean(axis=0),
            b[ys].var(axis=0), b[~ys].var(axis=0),
            ys,
        )
        n_done += 1

    if n_done == 0:
        raise InsufficientTrials(
            f'harris-block-null [{split}]: no balanced unique donor draws '
            f'({len(candidates)} cond-matched donors); skipping insertion')
    if n_done < nrand:
        print(f'harris-block-null [{split}]: unique pool saturated at '
              f'{n_done}/{nrand} (stale={n_stale}, tries={n_tries}, '
              f'donors={len(candidates)}); using unique null set only')

    d_var = (((m0_true - m1_true) / ((v0_true + v1_true) ** 0.5)) ** 2)
    d_euc = (m0_true - m1_true) ** 2
    return {
        'acs': acs,
        'acs1': acs1,
        'd_vars': d_var,
        'd_eucs': d_euc,
        'ws': np.array([m0_true, m1_true])[:ntravis],
        'uperms': len(label_perms),
        'D': D,
        'null_scheme': 'harris_session_permutation_unique',
        'harris_n_stratum_donors': len(candidates),
        'harris_n_unique_nulls': int(n_done),
    }


def _act_prior_binary_from_choice(choice):
    '''Analysis-kernel binary prior (α=0.2 → 0.8/0.2) from a choice sequence.'''
    actions = list(np.asarray(choice, dtype=float).reshape(-1))
    _, pbin = action_kernel_priors(alpha, actions)
    return np.asarray(pbin, dtype=float)


def _block_null_prior_left(split, choice, stim_side):
    '''Boolean prior-L labels on a synthetic stream (act or Bayes).

    Matches ``get_d_vars`` overwrite: ``bayes_block_*`` uses Bayes-optimal
    binary from stim history; ``act_block_*`` uses the action-kernel binary
    from the (sticky) choice sequence.
    '''
    if _split_uses_bayes_prior(split):
        stim_is_left = np.asarray(stim_side, dtype=float).reshape(-1) < 0
        _, pbin = bayesian_priors(stim_is_left)
        return np.isclose(np.asarray(pbin, dtype=float), 0.8)
    pbin = _act_prior_binary_from_choice(choice)
    return np.isclose(pbin, 0.8)


def _choice_strat_ys(split, choice, stim_side, pleft, n_elig, rng,
                    standard_act_prior=False):
    '''Choice L labels from a pseudo's stim×prior stratum.

    Default keeps the 0.5 warm-up in the stratum. ``standard_act_prior``
    kernels the full pseudo, drops those trials, then remakes the stratum
    on the kept trials — the same stim × act-prior pool as choice Harris.
    '''
    choice = np.asarray(choice, dtype=float).reshape(-1)
    stim_side = np.asarray(stim_side, dtype=float).reshape(-1)
    pleft = np.asarray(pleft, dtype=float).reshape(-1)
    if standard_act_prior and _split_uses_act_prior(split):
        pbin = _act_prior_binary_from_choice(choice)
        keep = ~np.isclose(pleft, 0.5)
        mask = _stratum_mask_stim_pleft(stim_side[keep], pbin[keep], split)
        return _ys_from_stratum_choices(choice[keep], mask, n_elig, rng)
    mask = _stratum_mask_for_stream(
        split, stim_side, choice, pleft_schedule=pleft)
    return _ys_from_stratum_choices(choice, mask, n_elig, rng)


def _strat_pseudo_prior_left(split, choice, stim_side, pleft,
                             standard_act_prior=False):
    '''Prior-L on a stratified pseudo after dropping pLeft=0.5.

    The default act path cold-starts the kernel on the biased choices.
    ``standard_act_prior`` runs it on the full pseudo, warm-up included,
    then drops 0.5, matching the standard labels. Bayes always uses the
    full stim history, then drops.
    Returns ``(prior_left, keep)`` with ``prior_left`` on the kept trials.
    '''
    choice = np.asarray(choice, dtype=float).reshape(-1)
    stim_side = np.asarray(stim_side, dtype=float).reshape(-1)
    pleft = np.asarray(pleft, dtype=float).reshape(-1)
    keep = ~np.isclose(pleft, 0.5)
    on_full = bool(standard_act_prior) or _split_uses_bayes_prior(split)
    if on_full:
        prior_l = _block_null_prior_left(split, choice, stim_side)[keep]
    else:
        prior_l = _block_null_prior_left(
            split, choice[keep], stim_side[keep])
    return prior_l, keep


def _act_block_stream_mask(split, stim_side, choice, signed_contrast=None):
    '''act_block stim×choice (±contrast) mask on a synthetic stream.'''
    spec = _act_block_conditioning_spec(split)
    stim_side = np.asarray(stim_side, dtype=float).reshape(-1)
    stim_is_left = stim_side < 0
    cl = cr = None
    if spec.get('contrast') is not None and signed_contrast is not None:
        signed = np.asarray(signed_contrast, dtype=float).reshape(-1)
        cl = np.where(stim_is_left, np.abs(signed), np.nan)
        cr = np.where(~stim_is_left, np.abs(signed), np.nan)
    return _block_conditioning_mask(
        spec, stim_is_left=stim_is_left, choice=choice,
        contrast_left=cl, contrast_right=cr)


def _get_d_vars_block_harris(
        split, trials, spikes, clusters, mapping, control, nrand,
        null_batch_size, donor_bank, eid,
        actkernel_null_mode=None, actkernel_pseudo_len_factor=None,
        actkernel_late_sticky=False, standard_act_prior=False):
    '''Prior L vs R (act_block_*) with Harris or AK null on the conditioning stratum.'''
    alignment = align[split]
    spec = _act_block_conditioning_spec(split)

    # Drop true 0.5 already done in get_d_vars for block splits.
    choice = trials['choice'].to_numpy() if hasattr(trials['choice'], 'to_numpy') \
        else np.asarray(trials['choice'], dtype=float)
    cr = trials['contrastRight']
    cr = cr.to_numpy() if hasattr(cr, 'to_numpy') else np.asarray(cr)
    cl = trials['contrastLeft']
    cl = cl.to_numpy() if hasattr(cl, 'to_numpy') else np.asarray(cl)
    stim_is_left = np.isnan(cr.astype(float))

    mask = _block_conditioning_mask(
        spec, stim_is_left=stim_is_left, choice=choice,
        contrast_left=cl.astype(float), contrast_right=cr.astype(float),
    )
    if mask is None or not np.any(mask):
        raise InsufficientTrials(
            f'no eligible trials for harris-block null [{split}]')

    elig_idx = np.flatnonzero(mask)
    pleft = trials['probabilityLeft']
    pleft = (pleft.to_numpy() if hasattr(pleft, 'to_numpy')
             else np.asarray(pleft, dtype=float))
    # probabilityLeft already act/bayes/true from get_d_vars overwrite
    labels_true = np.isclose(pleft[elig_idx], 0.8)
    n_left = int(labels_true.sum())
    n_right = int((~labels_true).sum())
    print('#trials per condition: ', n_left, n_right,
          f'(eligible={len(elig_idx)}, '
          f'{"actkernel-block" if actkernel_null_mode else "harris-block"} '
          f'conditioning null)')
    if n_left < min_trials_per_side or n_right < min_trials_per_side:
        raise InsufficientTrials(
            f'need ≥{min_trials_per_side} trials/side, got {n_left}, {n_right}')

    events_all = trials[alignment].to_numpy()[elig_idx]
    assert len(spikes['times']) == len(spikes['clusters']), 'spikes != clusters'
    b = _bin_spike_events(spikes, clusters, events_all, split)
    half1 = (np.arange(b.shape[0]) % 2 == 0)
    half2 = ~half1
    ntr, nclus, nbins = b.shape

    acs = np.array(br.id2acronym(clusters['atlas_id'], mapping=mapping))
    wsc = np.concatenate(b, axis=1)
    goodcells_count = [
        k for k in range(wsc.shape[0])
        if (not np.isnan(wsc[k]).any() and wsc[k].any())
    ]
    acs1 = acs[goodcells_count]
    goodcells = ~np.bitwise_or.reduce([acs == reg for reg in ['void', 'root']])
    goodcells1 = ~np.bitwise_or.reduce([acs1 == reg for reg in ['void', 'root']])
    acs = acs[goodcells]
    acs1 = acs1[goodcells1]
    b = b[:, goodcells, :]

    if control:
        if actkernel_null_mode is not None:
            return _compute_control_D_actkernel_block(
                b, acs, acs1, labels_true, half1, half2, ntr, nrand, split,
                trials=trials, elig_idx=elig_idx, eid=eid,
                null_batch_size=null_batch_size,
                actkernel_null_mode=actkernel_null_mode,
                actkernel_pseudo_len_factor=actkernel_pseudo_len_factor,
                actkernel_late_sticky=actkernel_late_sticky,
                standard_act_prior=standard_act_prior,
            )
        if not donor_bank:
            raise InsufficientTrials(
                f'harris-block-null [{split}]: empty donor_bank; '
                f'skipping insertion')
        return _compute_control_D_harris_block(
            b, acs, acs1, labels_true, half1, half2, ntr, nrand, split,
            donor_bank=donor_bank, eid=eid, elig_idx=elig_idx,
            null_batch_size=null_batch_size,
        )

    print('all trials')
    ys = labels_true
    bins = [b[ys], b[~ys]]
    w0 = [bi.mean(axis=0) for bi in bins]
    s0 = [bi.var(axis=0) for bi in bins]
    ws = np.array(w0)
    ss = np.array(s0)
    d_var = (((ws[0] - ws[1]) / ((ss[0] + ss[1]) ** 0.5)) ** 2)
    d_euc = (ws[0] - ws[1]) ** 2
    return {
        'acs': acs,
        'acs1': acs1,
        'd_vars': d_var,
        'd_eucs': d_euc,
        'ws': ws[:ntravis],
    }


def _compute_control_D_actkernel_choice(
        b, acs, acs1, choices_true, half1, half2, ntr, nrand, split,
        trials, elig_idx, eid, null_batch_size=NULL_BATCH_SIZE,
        actkernel_null_mode='strat', actkernel_pseudo_len_factor=None,
        actkernel_late_sticky=False, standard_act_prior=False):
    '''
    Synthetic-choice nulls (journal options 1–2 + legacy).

    ``*_act`` / default: fit ActionKernel once, simulate under θ.
    ``*bayes*``: IBL OptimalBayesian policy (fixed τ, γ, ζ, lapse) — no AK.

    Then optional copy-last. Null labels for neural ``b``:

    - ``strat``: new pseudo stim/blocks + generated choices; take choices
      from the pseudo's stim×prior stratum via ``_stratum_mask_for_stream``
      (same act/bayes/true prior rules as real ``elig_idx``), length-matched
      to ``n_elig``. ``standard_act_prior`` kernels that stratum on the full
      pseudo, then drops the 0.5 warm-up, matching choice Harris.
    - ``fixedstim``: choices on the real stim/side stream; labels at
      ``elig_idx``.
    - ``unconstrained``: legacy — pseudo choices at calendar ``elig_idx``.
    '''
    mode = _resolve_actkernel_null_mode(True, actkernel_null_mode)
    len_factor = _actkernel_pseudo_len_factor(actkernel_pseudo_len_factor)
    choices_true = np.asarray(choices_true, dtype=float)
    ys_true = choices_true == 1
    m0_true = b[ys_true].mean(axis=0)
    m1_true = b[~ys_true].mean(axis=0)
    v0_true = b[ys_true].var(axis=0)
    v1_true = b[~ys_true].var(axis=0)

    regs = list(Counter(acs).keys())
    reg_masks = {reg: (acs == reg) for reg in regs}
    D = {
        reg: {
            'nclus': int(np.sum(acs1 == reg)),
            'd_vars': [],
            'd_eucs': [],
            'd_xnobis': [],
        }
        for reg in regs
    }
    label_perms = [ys_true]

    def _append_perm(m0, m1, v0, v1, ys):
        for reg in regs:
            dv, de, dxn = _region_perm_metrics(
                m0, m1, v0, v1, b, half1, half2, ys, reg_masks[reg])
            D[reg]['d_vars'].append(dv)
            D[reg]['d_eucs'].append(de)
            D[reg]['d_xnobis'].append(dxn)

    _append_perm(m0_true, m1_true, v0_true, v1_true, ys_true)

    fit = _null_choice_fit(
        split, eid, trials, standard_act_prior=standard_act_prior)
    choice_model = fit.get('choice_model', 'actkernel')
    elig_idx = np.asarray(elig_idx, dtype=int)
    n_elig = len(elig_idx)
    n_pseudo = (_strat_pseudo_n_trials(trials, len_factor)
                if mode == 'strat' else len(trials))
    if mode == 'strat' and standard_act_prior:
        stream_tag = 'full-session kernel, then drop 0.5'
    else:
        stream_tag = 'pseudo stratum'
    print(f'actkernel-choice [{split}]: mode={mode}; '
          f'choice_model={choice_model}; '
          f'pseudo_len_factor={len_factor:g} n_pseudo={n_pseudo} '
          f'(real={len(trials)}, n_elig={n_elig}, {stream_tag}); '
          f'late_sticky={bool(actkernel_late_sticky)}; '
          f'fit mode={fit.get("mode")} '
          f'params={np.array2string(np.asarray(fit["params"]), precision=3)}')

    def _ok(ys):
        return (ys is not None
                and int(ys.sum()) >= min_trials_per_side
                and int((~ys).sum()) >= min_trials_per_side)

    syn = _syn()
    rng = np.random.default_rng()
    seed_base = int(rng.integers(0, 2**31 - 1))
    n_done = 0
    gen_offset = 0
    gen_at_factor = 0
    sim_model = fit.get('sim_model')
    theta = fit['params']
    max_factor = ACTKERNEL_PSEUDO_LEN_FACTOR_MAX

    while n_done < nrand:
        need = nrand - n_done
        n_gen = max(need, min(null_batch_size, need + max(need // 5, 5)))
        if mode == 'fixedstim':
            out = syn.synthetic_choices_fixed_stim(
                trials, params=theta, n=n_gen,
                seed=seed_base + gen_offset, model=sim_model,
                late_sticky=actkernel_late_sticky,
                choice_model=choice_model)
            ch_mat = np.asarray(out['choice'], dtype=float)
            if ch_mat.ndim == 1:
                ch_mat = ch_mat[None, :]
            side_mat = pleft_mat = None
        else:
            out = syn.synthetic_sessions_from_trials(
                trials, n=n_gen, eid=str(eid), subject='bwm',
                params=theta, seed=seed_base + gen_offset, fast=True,
                n_trials=(n_pseudo if mode == 'strat' else None),
                late_sticky=actkernel_late_sticky,
                choice_model=choice_model)
            ch_mat = np.asarray(out['choice'], dtype=float)
            side_mat = np.asarray(out['stim_side'], dtype=float)
            pleft_mat = np.asarray(out['probabilityLeft'], dtype=float)
        gen_offset += n_gen
        gen_at_factor += n_gen

        for i in range(ch_mat.shape[0]):
            if mode == 'strat':
                ys = _choice_strat_ys(
                    split, ch_mat[i], side_mat[i], pleft_mat[i], n_elig, rng,
                    standard_act_prior=standard_act_prior)
            else:
                ys = ch_mat[i, elig_idx] == 1
            if not _ok(ys):
                continue
            label_perms.append(ys)
            _append_perm(
                b[ys].mean(axis=0), b[~ys].mean(axis=0),
                b[ys].var(axis=0), b[~ys].var(axis=0),
                ys,
            )
            n_done += 1
            if n_done >= nrand:
                break

        # Strat: if accept rate too low, double pseudo length and keep going.
        if (mode == 'strat' and n_done < nrand
                and gen_at_factor > nrand * 20):
            new_factor = min(len_factor * 2.0, max_factor)
            if new_factor > len_factor + 1e-12:
                print(f'WARNING: actkernel strat [{split}]: only {n_done}/{nrand} '
                      f'after {gen_at_factor} draws at factor={len_factor:g}; '
                      f'raising pseudo_len_factor → {new_factor:g}')
                len_factor = new_factor
                n_pseudo = _strat_pseudo_n_trials(trials, len_factor)
                gen_at_factor = 0
                continue
            raise InsufficientTrials(
                f'actkernel strat null [{split}]: only {n_done}/{nrand} '
                f'balanced draws after {gen_offset} synthetic sessions '
                f'(pseudo_len_factor up to {len_factor:g}, n_pseudo={n_pseudo}); '
                f'skipping insertion')

        if mode != 'strat' and n_done < nrand and gen_offset > nrand * 20:
            raise InsufficientTrials(
                f'actkernel {mode} null [{split}]: only {n_done}/{nrand} '
                f'balanced draws after {gen_offset} synthetic sessions; '
                f'skipping insertion')

    d_var = (((m0_true - m1_true) / ((v0_true + v1_true) ** 0.5)) ** 2)
    d_euc = (m0_true - m1_true) ** 2
    scheme = _null_scheme_name({
        'strat': 'synthetic_choice_pseudo_strat',
        'fixedstim': 'synthetic_choice_pseudo_fixed',
        'unconstrained': 'synthetic_choice_pseudosession',
    }[mode], actkernel_late_sticky, choice_model)
    return {
        'acs': acs,
        'acs1': acs1,
        'd_vars': d_var,
        'd_eucs': d_euc,
        'ws': np.array([m0_true, m1_true])[:ntravis],
        'uperms': len(np.unique([str(x.astype(int)) for x in label_perms])),
        'D': D,
        'null_scheme': scheme,
        'actkernel_null_mode': mode,
        'actkernel_fit_mode': fit.get('mode'),
        'actkernel_params': np.asarray(fit['params'], dtype=float),
        'actkernel_pseudo_len_factor': len_factor,
        'actkernel_n_pseudo_trials': n_pseudo,
        'actkernel_late_sticky': bool(actkernel_late_sticky),
        'actkernel_prior_on_full_pseudo': bool(
            standard_act_prior and mode == 'strat'),
        'null_choice_model': choice_model,
    }


def _compute_control_D_actkernel_block(
        b, acs, acs1, labels_true, half1, half2, ntr, nrand, split,
        trials, elig_idx, eid, null_batch_size=NULL_BATCH_SIZE,
        actkernel_null_mode='fixedstim', actkernel_pseudo_len_factor=None,
        actkernel_late_sticky=False, standard_act_prior=False):
    '''Synthetic-prior nulls for act_block / bayes_block / ITI true-block.

    ``act_block_*``: fit ActionKernel, simulate under θ, labels = act-binary.
    ``bayes_block_*``: labels = Bayes-binary from stim history (choices only
    if a stim×choice stratum is remade). Then optional copy-last.
    ITI ``block_only`` unconstrained: labels = lagged pseudo-session pLeft.

    - ``fixedstim``: real stim stream; priors at the real stim×choice
      ``elig_idx`` (within-stratum).
    - ``strat``: new pseudo stim/blocks; take priors from the pseudo's own
      stim×choice stratum, length-matched to ``n_elig``. Act labels
      cold-start after the 0.5 drop, unless ``standard_act_prior``, which
      kernels the full pseudo (warm-up included) and then drops.
    - ``unconstrained``: ITI ``*_block_only`` only — full pseudo-session,
      no stratum. True-block: real block labels. Act: AK choices → kernel.
      Bayes: stim sequence → ``bayesian_priors`` (no choice model).
    '''
    mode = _resolve_actkernel_null_mode(True, actkernel_null_mode)
    if mode == 'unconstrained' and not _is_iti_prior_only_split(split):
        raise ValueError(
            'act_block AK unconstrained is ITI-only (no stratum); '
            'use fixedstim (within-stratum) or strat')
    len_factor = _actkernel_pseudo_len_factor(actkernel_pseudo_len_factor)
    labels_true = np.asarray(labels_true, dtype=bool)
    ys_true = labels_true
    m0_true = b[ys_true].mean(axis=0)
    m1_true = b[~ys_true].mean(axis=0)
    v0_true = b[ys_true].var(axis=0)
    v1_true = b[~ys_true].var(axis=0)

    regs = list(Counter(acs).keys())
    reg_masks = {reg: (acs == reg) for reg in regs}
    D = {
        reg: {
            'nclus': int(np.sum(acs1 == reg)),
            'd_vars': [],
            'd_eucs': [],
            'd_xnobis': [],
        }
        for reg in regs
    }
    label_perms = [ys_true]

    def _append_perm(m0, m1, v0, v1, ys):
        for reg in regs:
            dv, de, dxn = _region_perm_metrics(
                m0, m1, v0, v1, b, half1, half2, ys, reg_masks[reg])
            D[reg]['d_vars'].append(dv)
            D[reg]['d_eucs'].append(de)
            D[reg]['d_xnobis'].append(dxn)

    _append_perm(m0_true, m1_true, v0_true, v1_true, ys_true)

    # ITI unconstrained: only act needs a choice model (fitted AK).
    # True-block uses generate_pseudo_blocks; Bayes uses stim history only.
    need_choice_fit = not (
        mode == 'unconstrained' and not _split_uses_act_prior(split))
    fit = (_null_choice_fit(
        split, eid, trials, standard_act_prior=standard_act_prior)
        if need_choice_fit else None)
    choice_model = (fit.get('choice_model', 'actkernel') if fit is not None
                    else 'none')
    elig_idx = np.asarray(elig_idx, dtype=int)
    n_elig = len(elig_idx)
    if mode == 'strat':
        n_pseudo = _strat_pseudo_n_trials(trials, len_factor)
    elif mode == 'unconstrained':
        n_pseudo = _iti_pseudosession_n_trials(split, trials, len_factor)
    else:
        n_pseudo = len(trials)
    # Standard ITI (``unconstrained`` and the sticky ``strat`` arm): a
    # pseudo-session as long as the real one, prior on all of it, then read
    # at the real kept rows (mask + 0.5 drop), not a contiguous window of
    # n_elig trials.
    iti_pos_e = None
    if (mode in ('unconstrained', 'strat') and standard_act_prior
            and _is_iti_prior_only_split(split)):
        iti_pos, n_full = _iti_full_label_pos(trials)
        if iti_pos is None:
            raise RuntimeError(
                f'standard ITI pseudo-session [{split}]: no full-session rows')
        iti_pos_e = iti_pos[elig_idx]
        n_pseudo = n_full
    fit_mode = fit.get('mode') if fit is not None else 'none'
    fit_params = (np.asarray(fit['params'], dtype=float) if fit is not None
                  else np.array([]))
    if iti_pos_e is not None:
        stream_tag = 'unstratified ITI, full session then real kept rows'
    elif mode == 'unconstrained':
        stream_tag = 'unstratified ITI'
    elif mode == 'strat' and standard_act_prior:
        stream_tag = 'full-session kernel, then drop 0.5'
    else:
        stream_tag = 'drop-0.5 pseudo strata'
    print(f'actkernel-block [{split}]: mode={mode}; '
          f'choice_model={choice_model}; '
          f'pseudo_len_factor={len_factor:g} n_pseudo={n_pseudo} '
          f'(real={len(trials)}, n_elig={n_elig}, '
          f'biased≈{n_pseudo - ACTKERNEL_PSEUDO_UNBIASED_PAD if mode != "fixedstim" else n_pseudo}, '
          f'{stream_tag}); '
          f'late_sticky={bool(actkernel_late_sticky)}; '
          f'fit mode={fit_mode} '
          f'params={np.array2string(fit_params, precision=3) if fit_params.size else "—"}')

    def _ok(ys):
        return (ys is not None
                and int(ys.sum()) >= min_trials_per_side
                and int((~ys).sum()) >= min_trials_per_side)

    syn = (_syn() if need_choice_fit else None)
    rng = np.random.default_rng()
    seed_base = int(rng.integers(0, 2**31 - 1))
    n_done = 0
    gen_offset = 0
    gen_at_factor = 0
    sim_model = fit.get('sim_model') if fit is not None else None
    theta = fit['params'] if fit is not None else None
    max_factor = ACTKERNEL_PSEUDO_LEN_FACTOR_MAX

    while n_done < nrand:
        need = nrand - n_done
        n_gen = max(need, min(null_batch_size, need + max(need // 5, 5)))
        if mode == 'unconstrained' and not _split_uses_act_prior(split):
            side_mat, pleft_mat = _iti_pseudo_sessions_block_stim(
                n_pseudo, n_gen, seed=seed_base + gen_offset)
            ch_mat = signed_mat = None
            n_rows = side_mat.shape[0]
        elif mode == 'fixedstim':
            out = syn.synthetic_choices_fixed_stim(
                trials, params=theta, n=n_gen,
                seed=seed_base + gen_offset, model=sim_model,
                late_sticky=actkernel_late_sticky,
                choice_model=choice_model)
            ch_mat = np.asarray(out['choice'], dtype=float)
            if ch_mat.ndim == 1:
                ch_mat = ch_mat[None, :]
            side_mat = signed_mat = pleft_mat = None
            n_rows = ch_mat.shape[0]
        else:
            out = syn.synthetic_sessions_from_trials(
                trials, n=n_gen, eid=str(eid), subject='bwm',
                params=theta, seed=seed_base + gen_offset, fast=True,
                n_trials=(n_pseudo if mode in ('strat', 'unconstrained')
                          else None),
                late_sticky=actkernel_late_sticky,
                choice_model=choice_model)
            ch_mat = np.asarray(out['choice'], dtype=float)
            side_mat = np.asarray(out['stim_side'], dtype=float)
            signed_mat = np.asarray(out['signed_contrast'], dtype=float)
            pleft_mat = np.asarray(out['probabilityLeft'], dtype=float)
            n_rows = ch_mat.shape[0]
        gen_offset += n_gen
        gen_at_factor += n_gen

        for i in range(n_rows):
            if iti_pos_e is not None:
                if _is_true_block_iti_split(split):
                    full_l = np.isclose(pleft_mat[i], 0.8)
                else:
                    full_l = _block_null_prior_left(
                        split, None if ch_mat is None else ch_mat[i],
                        None if side_mat is None else side_mat[i])
                ys = np.asarray(full_l, dtype=bool)[iti_pos_e]
            elif mode == 'unconstrained':
                ch_i = None if ch_mat is None else ch_mat[i]
                prior_l = _iti_pseudosession_prior_left(
                    split, pleft_mat[i],
                    stim_side=None if side_mat is None else side_mat[i],
                    choice=ch_i)
                if prior_l is None:
                    continue
                ys = _ys_from_stratum_labels(
                    prior_l, np.ones(len(prior_l), dtype=bool), n_elig, rng)
            elif mode == 'strat':
                # Drop the pseudo's pLeft=0.5 warm-up before the stratum.
                # Default act path cold-starts the kernel on the biased
                # choices (journal 2026-08-24b). Standard labels kernel the
                # full pseudo first, warm-up included, then drop.
                prior_l, keep = _strat_pseudo_prior_left(
                    split, ch_mat[i], side_mat[i], pleft_mat[i],
                    standard_act_prior=standard_act_prior)
                ch_k = ch_mat[i][keep]
                side_k = side_mat[i][keep]
                signed_k = signed_mat[i][keep]
                mask = _act_block_stream_mask(
                    split, side_k, ch_k, signed_contrast=signed_k)
                ys = _ys_from_stratum_labels(prior_l, mask, n_elig, rng)
            else:
                side_i = (side_mat[i] if side_mat is not None
                          else _trials_stim_side(trials))
                prior_l = _block_null_prior_left(split, ch_mat[i], side_i)
                ys = prior_l[elig_idx]
            if not _ok(ys):
                continue
            label_perms.append(ys)
            _append_perm(
                b[ys].mean(axis=0), b[~ys].mean(axis=0),
                b[ys].var(axis=0), b[~ys].var(axis=0),
                ys,
            )
            n_done += 1
            if n_done >= nrand:
                break

        if (mode == 'strat' and n_done < nrand
                and gen_at_factor > nrand * 20):
            new_factor = min(len_factor * 2.0, max_factor)
            # Full-length ITI draws are pinned to the session length.
            if iti_pos_e is None and new_factor > len_factor + 1e-12:
                print(f'WARNING: actkernel-block strat [{split}]: only '
                      f'{n_done}/{nrand} after {gen_at_factor} draws at '
                      f'factor={len_factor:g}; raising → {new_factor:g}')
                len_factor = new_factor
                n_pseudo = _strat_pseudo_n_trials(trials, len_factor)
                gen_at_factor = 0
                continue
            raise InsufficientTrials(
                f'actkernel-block strat null [{split}]: only {n_done}/{nrand} '
                f'balanced draws after {gen_offset} synthetic sessions '
                f'(pseudo_len_factor up to {len_factor:g}); skipping insertion')

        if mode != 'strat' and n_done < nrand and gen_offset > nrand * 20:
            raise InsufficientTrials(
                f'actkernel-block {mode} null [{split}]: only {n_done}/{nrand} '
                f'balanced draws after {gen_offset} synthetic sessions; '
                f'skipping insertion')

    d_var = (((m0_true - m1_true) / ((v0_true + v1_true) ** 0.5)) ** 2)
    d_euc = (m0_true - m1_true) ** 2
    if mode == 'unconstrained' and _is_true_block_iti_split(split):
        scheme = 'pseudo_block_pseudosession'
    elif mode == 'unconstrained' and _split_uses_bayes_prior(split):
        scheme = 'synthetic_bayes_prior_pseudosession'
    else:
        scheme = _null_scheme_name({
            'strat': 'synthetic_prior_pseudo_strat',
            'fixedstim': 'synthetic_prior_pseudo_fixed',
            'unconstrained': 'synthetic_prior_pseudosession',
        }[mode], actkernel_late_sticky,
            'actkernel' if choice_model in (None, 'none') else choice_model)
    return {
        'acs': acs,
        'acs1': acs1,
        'd_vars': d_var,
        'd_eucs': d_euc,
        'ws': np.array([m0_true, m1_true])[:ntravis],
        'uperms': len(np.unique([str(x.astype(int)) for x in label_perms])),
        'D': D,
        'null_scheme': scheme,
        'actkernel_null_mode': mode,
        'actkernel_fit_mode': fit_mode,
        'actkernel_params': fit_params,
        'actkernel_pseudo_len_factor': len_factor,
        'actkernel_n_pseudo_trials': n_pseudo,
        'actkernel_late_sticky': bool(actkernel_late_sticky),
        'actkernel_prior_on_full_pseudo': bool(
            standard_act_prior and mode == 'strat'),
        'null_choice_model': choice_model,
    }


def _bin_spike_events(spikes, clusters, events, split):
    '''Overlapping bins for one list of event times → (n_trials, n_clus, n_bins).'''
    bis = []
    st = int(T_BIN(split) // sts)
    for ts in range(st):
        bi, _ = bin_spikes2D(
            spikes['times'],
            clusters['cluster_id'][spikes['clusters']],
            clusters['cluster_id'],
            np.array(events) + ts * sts,
            pre_post[split][0], pre_post[split][1],
            T_BIN(split))
        bis.append(bi)
    ntr, nn, nbin = bi.shape
    ar = np.zeros((ntr, nn, st * nbin))
    for ts in range(st):
        ar[:, :, ts::st] = bis[ts]
    return ar


def _get_d_vars_session_shuffle(
        split, trials, spikes, clusters, mapping, control, nrand,
        null_batch_size, donor_bank, eid, actkernel_choice_null=False,
        actkernel_null_mode=None, actkernel_pseudo_len_factor=None,
        actkernel_late_sticky=False, standard_act_prior=False):
    '''
    Choice L vs R under fixed stim (± prior), with structured nulls.

    Stim×prior strata use the **same** definition for real eligibility and
    nulls (``_stratum_mask_stim_pleft`` / ``_stratum_mask_for_stream``):
      - ``*_act`` → action-kernel binary prior (0.8/0.2)
      - ``*bayes*`` → Bayes-optimal binary prior
      - else → true task ``probabilityLeft``

    Real ``elig_idx`` / neural ``b`` use ``trials['probabilityLeft']`` after
    ``get_d_vars`` prior overwrite. Pseudo/Harris null streams recompute that
    same prior on the synthetic/donor choice×stim stream.
    '''
    alignment = align[split]
    # Stim×prior eligibility — identical mask helper as pseudo/donor strata.
    # ``probabilityLeft`` is already act/bayes/true (set in get_d_vars).
    stim_side = _trials_stim_side(trials)
    pleft_col = trials['probabilityLeft']
    pleft_col = (pleft_col.to_numpy() if hasattr(pleft_col, 'to_numpy')
                 else np.asarray(pleft_col, dtype=float))
    elig = _stratum_mask_stim_pleft(stim_side, pleft_col, split)
    # Choice L vs R uses ±1 only, as the shuffle path does. A no-choice (0)
    # trial would otherwise land in the right-choice class (``ys = choice == 1``).
    elig &= np.isin(trials['choice'].to_numpy(dtype=float), (1.0, -1.0))
    if _split_uses_act_prior(split):
        prior_tag = 'act-binary'
    elif _split_uses_bayes_prior(split):
        prior_tag = 'bayes-binary'
    else:
        prior_tag = 'true-block'

    elig_idx = np.arange(len(trials))[elig]
    if len(elig_idx) == 0:
        raise InsufficientTrials(
            f'no eligible trials for structured-choice null '
            f'(stratum={prior_tag})')

    choices_true = trials['choice'].to_numpy()[elig_idx].astype(float)
    events_all = trials[alignment].to_numpy()[elig_idx]
    n_left = int(np.sum(choices_true == 1))
    n_right = int(np.sum(choices_true == -1))
    ak_mode = _resolve_actkernel_null_mode(
        actkernel_choice_null, actkernel_null_mode)
    null_tag = (f'actkernel-choice null ({ak_mode})' if ak_mode
                else 'harris session-permutation null')
    print('#trials per condition: ', n_left, n_right,
          f'(eligible={len(elig_idx)}, stratum={prior_tag}, {null_tag})')
    if n_left < min_trials_per_side or n_right < min_trials_per_side:
        raise InsufficientTrials(
            f'need ≥{min_trials_per_side} trials/side, got {n_left}, {n_right}')

    assert len(spikes['times']) == len(spikes['clusters']), 'spikes != clusters'

    b = _bin_spike_events(spikes, clusters, events_all, split)
    half1 = (np.arange(b.shape[0]) % 2 == 0)
    half2 = ~half1
    ntr, nclus, nbins = b.shape

    acs = np.array(br.id2acronym(clusters['atlas_id'], mapping=mapping))
    wsc = np.concatenate(b, axis=1)
    goodcells_count = [
        k for k in range(wsc.shape[0])
        if (not np.isnan(wsc[k]).any() and wsc[k].any())
    ]
    acs1 = acs[goodcells_count]
    goodcells = ~np.bitwise_or.reduce([acs == reg for reg in ['void', 'root']])
    goodcells1 = ~np.bitwise_or.reduce([acs1 == reg for reg in ['void', 'root']])
    acs = acs[goodcells]
    acs1 = acs1[goodcells1]
    b = b[:, goodcells, :]

    if control:
        if ak_mode is not None:
            return _compute_control_D_actkernel_choice(
                b, acs, acs1, choices_true, half1, half2, ntr, nrand, split,
                trials=trials, elig_idx=elig_idx, eid=eid,
                null_batch_size=null_batch_size,
                actkernel_null_mode=ak_mode,
                actkernel_pseudo_len_factor=actkernel_pseudo_len_factor,
                actkernel_late_sticky=actkernel_late_sticky,
                standard_act_prior=standard_act_prior,
            )
        if not donor_bank:
            raise InsufficientTrials(
                f'harris-null [{split}]: empty donor_bank; skipping insertion')
        return _compute_control_D_harris(
            b, acs, acs1, choices_true, half1, half2, ntr, nrand, split,
            donor_bank=donor_bank, eid=eid, elig_idx=elig_idx,
            null_batch_size=null_batch_size,
        )

    print('all trials')
    ys = choices_true == 1
    bins = [b[ys], b[~ys]]
    w0 = [bi.mean(axis=0) for bi in bins]
    s0 = [bi.var(axis=0) for bi in bins]
    ws = np.array(w0)
    ss = np.array(s0)
    d_var = (((ws[0] - ws[1]) / ((ss[0] + ss[1]) ** 0.5)) ** 2)
    d_euc = (ws[0] - ws[1]) ** 2
    return {
        'acs': acs,
        'acs1': acs1,
        'd_vars': d_var,
        'd_eucs': d_euc,
        'ws': ws[:ntravis],
        'null_scheme': (
            'synthetic_choice_pseudosession' if actkernel_choice_null
            else 'harris_session_permutation_unique'),
    }


def action_kernel_priors(alpha, actions):
    '''Causal action-kernel prior: ``priors[t]`` uses ``actions[0..t-1]`` only.

    That is the label for the ITI before stimOn[t] (t−1's action and earlier).
    A left choice (``>0``) steps the left prior up; a right choice (``<0``)
    steps it down. A no-choice (``0``) or missing choice (NaN) leaves the
    prior unchanged, matching IBL ``behavior_models.ActionKernel``.
    '''
    prior = 0.5
    priors = [prior]
    for t in range(len(actions)-1):
        action = np.asarray(actions[t], dtype=float)
        if action.shape != ():
            action = np.asarray(action).reshape(-1)[0]
        action = float(action)
        if (not np.isfinite(action)) or action == 0.0:
            priors.append(prior)
            continue
        prior = alpha * int(action > 0) + (1 - alpha) * prior
        priors.append(prior)
    
    binary_priors = np.double(list(np.double(priors)>=0.5))
    binary_priors = binary_priors*0.6+0.2
    
    return priors, binary_priors


def bayesian_priors(
        stim_is_left,
        tau=BAYES_TAU,
        gamma=BAYES_GAMMA,
        min_len=BAYES_MIN_LEN,
        max_len=BAYES_MAX_LEN,
        update=None):
    '''
    IBL Bayes-optimal prior from stimulus history (Findling et al. Nature 2025
    SI §1.1.1 / behavior_models.OptimalBayesian).

    Infers P(stim left on trial t | sides on trials 1..t-1) under the task
    generative model: truncated-exponential block lengths, biased blocks at
    gamma, and uncued switches. ``priors[t]`` includes stim[t-1] and not
    stim[t] — same timing as the action kernel, so the ITI before stimOn[t]
    is labeled with the Bayes belief after t−1's stimulus. Mirrors
    ``action_kernel_priors`` return convention: continuous P(left) plus
    binarized 0.8 / 0.2 labels.

    Parameters
    ----------
    stim_is_left : array-like of bool
        True if the stimulus appeared on the left on that trial (contrastLeft
        finite). Length T.
    tau, gamma, min_len, max_len : float / int
        Generative-model hyperparameters (IBL defaults).
    update : array-like of bool, optional
        False on trials that do not move the belief (no choice), as in
        prior-localization ``optimal_Bayesian`` (``to_update = act != 0``):
        a held trial adds neither its observation nor a block-length step,
        so ``priors[t+1] == priors[t]``. Default: every trial updates.

    Returns
    -------
    priors : ndarray, shape (T,)
        Continuous P(left) before each trial.
    binary_priors : ndarray, shape (T,)
        0.8 if priors >= 0.5 else 0.2 (same encoding as action kernel).
    '''
    stim_is_left = np.asarray(stim_is_left, dtype=bool)
    T = len(stim_is_left)
    if T == 0:
        return np.array([]), np.array([])
    if update is None:
        update = np.ones(T, dtype=bool)
    update = np.asarray(update, dtype=bool).reshape(-1)
    if len(update) != T:
        raise ValueError('update must have the same length as stim_is_left')

    # Hazard H(n) for current block length n in {1..max_len}.
    ns = np.arange(1, max_len + 1)
    h = np.exp(-ns / float(tau))
    h[(ns < min_len) | (ns > max_len)] = 0.0
    H = np.zeros(max_len)
    for i in range(max_len):
        denom = h[i:].sum()
        H[i] = (h[i] / denom) if denom > 0 else 0.0

    # State: length index 0..max_len-1 (= length 1..max_len), block b in {-1,0,1}.
    b_vals = np.array([-1, 0, 1], dtype=int)
    n_b = 3
    # p(stim left | b)
    p_left_given_b = np.array([gamma, 0.5, 1.0 - gamma], dtype=float)

    # g[l, bi] = p(length, block, s_1:(t-1)); h_post after observing s_t.
    g = np.zeros((max_len, n_b), dtype=float)
    g[0, 1] = 1.0  # length=1, unbiased block

    priors = np.empty(T, dtype=float)
    for t in range(T):
        if t >= 1 and update[t - 1]:
            g_new = np.zeros_like(g)
            for lp in range(max_len):
                Hp = H[lp]
                for bip, bp in enumerate(b_vals):
                    mass = g[lp, bip]
                    if mass == 0.0:
                        continue
                    # Switch: length → 1
                    if Hp > 0.0:
                        if bp == 0:
                            for bi_new, b_new in enumerate(b_vals):
                                if b_new != 0:
                                    g_new[0, bi_new] += mass * Hp * 0.5
                        else:
                            b_new = -bp
                            bi_new = int(b_new + 1)  # -1→0, 1→2
                            g_new[0, bi_new] += mass * Hp
                    # Continue: length → length+1
                    if Hp < 1.0 and lp + 1 < max_len:
                        g_new[lp + 1, bip] += mass * (1.0 - Hp)
            g = g_new

        z = g.sum()
        if z <= 0:
            priors[t] = 0.5
        else:
            p_b = g.sum(axis=0) / z
            priors[t] = float(np.dot(p_b, p_left_given_b))

        if not update[t]:
            continue  # hold: no observation, no transition into t+1
        # Incorporate observation s_t for next trial's g.
        p_obs = np.where(stim_is_left[t], p_left_given_b, 1.0 - p_left_given_b)
        g = g * p_obs[np.newaxis, :]
        z = g.sum()
        if z > 0:
            g /= z
        else:
            g[:] = 0.0
            g[0, 1] = 1.0

    binary_priors = (np.asarray(priors, dtype=float) >= 0.5).astype(float)
    binary_priors = binary_priors * 0.6 + 0.2
    return priors, binary_priors


def T_BIN(split, b_size=b_size):

    # c = 0.005 # time bin size in seconds (5 ms)
    if b_size is None:
        return pre_post[split][0] + pre_post[split][1]
    else:
        return b_size  


def grad(c,nobs):
    cmap = mpl.cm.get_cmap(c)
    
    return [cmap(0.5*(nobs - p)/nobs) for p in range(nobs)]

def get_name(brainregion):
    regid = br.id[np.argwhere(br.acronym == brainregion)][0, 0]
    return br.name[np.argwhere(br.id == regid)[0, 0]]


def generate_pseudo_blocks(
        n_trials,
        factor=60,
        min_=20,
        max_=100,
        first5050=90):
    """
    Generate a pseudo block structure
    Parameters
    ----------
    n_trials : int
        how many trials to generate
    factor : int
        factor of the exponential
    min_ : int
        minimum number of trials per block
    max_ : int
        maximum number of trials per block
    first5050 : int
        amount of trials with 50/50 left right probability at the beginning
    Returns
    ---------
    probabilityLeft : 1D array
        array with probability left per trial
    """

    block_ids = []
    while len(block_ids) < n_trials:
        x = np.random.exponential(factor)
        while (x <= min_) | (x >= max_):
            x = np.random.exponential(factor)
        if (len(block_ids) == 0) & (np.random.randint(2) == 0):
            block_ids += [0.2] * int(x)
        elif (len(block_ids) == 0):
            block_ids += [0.8] * int(x)
        elif block_ids[-1] == 0.2:
            block_ids += [0.8] * int(x)
        elif block_ids[-1] == 0.8:
            block_ids += [0.2] * int(x)
    return np.array([0.5] * first5050 + block_ids[:n_trials - first5050])


def saturation_for_split(split):
    '''Saturation-interval key used to load/mask trials for a split's alignment.'''
    # Match choicestim_analysis: stim_choice / stim_block use stim sat;
    # choice_stim / duringchoice use move sat.
    if ('duringstim' in split or 'stim_choice' in split
            or 'stim_block' in split):
        return 'saturation_stim_plus04'
    if 'duringchoice' in split or 'choice_stim' in split:
        return 'saturation_move_minus02'
    if 'fback' in split:
        return 'saturation_feedback_plus04'
    return 'saturation_stim_plus04'


SATURATION_TYPES = (
    'saturation_stim_plus04',
    'saturation_move_minus02',
    'saturation_feedback_plus04',
)


_aggregate_trials = None


def _aggregate_trials_table():
    '''BWM aggregate trials table, read once from ``bwm_tables/trials.pqt``.

    ``download_aggregate_tables`` asks Alyx for S3 credentials on every
    call, even when the file is already on disk, so it is only called when
    the file is missing.
    '''
    global _aggregate_trials
    if _aggregate_trials is None:
        path = Path(one.cache_dir, 'bwm_tables', 'trials.pqt')
        if not path.exists():
            path = download_aggregate_tables(one, type='trials')
        _aggregate_trials = pd.read_parquet(path)
    return _aggregate_trials


def _apply_saturation_mask(trials, base_mask, one, eid, saturation_intervals,
                           all_trials=None):
    '''
    Saturation exclusion on top of load_trials_and_mask base mask.

    load_trials_and_mask(..., saturation_intervals=st) can assert when
    truncate_to_pass shortens trials vs the aggregate table; we apply saturation
    here with row alignment instead.

    ``all_trials``: optional aggregate trials table, so a donor-bank build can
    read the parquet once.
    '''
    if all_trials is None:
        all_trials = _aggregate_trials_table()
    sess_trials = all_trials[all_trials['eid'] == str(eid)].copy()
    sess_trials.reset_index(drop=True, inplace=True)
    n_sess = trials.shape[0]
    if len(sess_trials) > n_sess:
        sess_trials = sess_trials.iloc[:n_sess]
    elif len(sess_trials) < n_sess:
        raise AssertionError(
            f'Trials table ({len(sess_trials)}) shorter than session ({n_sess}) for {eid}.'
        )
    intervals = (
        [saturation_intervals]
        if isinstance(saturation_intervals, str)
        else list(saturation_intervals)
    )
    mask = base_mask.to_numpy().copy()
    for interval in intervals:
        mask[sess_trials[interval].to_numpy() == True] = False
    return trials, mask


def load_trials_for_saturation(one, eid, saturation_intervals):
    '''Trials + mask for one saturation key; safe when truncate_to_pass applies.'''
    trials, base_mask = _session_trials_and_mask(eid)
    return _apply_saturation_mask(trials, base_mask, one, eid, saturation_intervals)


def build_insertion_cache(pid, satur_types=SATURATION_TYPES, save=True, restart=True,
                          eid=None, probe=None):
    '''
    Load an insertion's raw data ONCE (the expensive step) and cache it so every
    split reuses it instead of re-loading per split.

    Caches: spikes (times, clusters), clusters (cluster_id, atlas_id), and the
    bad-trial-masked trials table for each saturation type (one per alignment
    event: stim / move / feedback). Saved to manifold/insertion_cache/{eid_probe}.npy.

    Pass ``eid`` and ``probe`` when they are already known. ``one.pid2eid`` needs
    a remote Alyx connection and raises in ``mode='local'``.
    '''
    if eid is None or probe is None:
        eid, probe = one.pid2eid(pid)
    eid_probe = f'{eid}_{probe}'
    cpath = Path(one.cache_dir, 'manifold', 'insertion_cache', f'{eid_probe}.npy')
    if restart and cpath.exists():
        return np.load(cpath, allow_pickle=True).item()

    spikes, clusters = load_good_units(one, pid, eid=eid, pname=probe)
    trials, base_mask = _session_trials_and_mask(eid)
    trials_by_satur = {}
    for st in satur_types:
        _, mask = _apply_saturation_mask(trials, base_mask, one, eid, st)
        trials_by_satur[st] = trials[mask]

    cache = {
        'pid': pid,
        # UUID, as pid2eid returned when the existing caches were built.
        'eid': UUID(str(eid)),
        'probe': probe,
        'spikes': {'times': spikes['times'], 'clusters': spikes['clusters']},
        'clusters': {'cluster_id': clusters['cluster_id'], 'atlas_id': clusters['atlas_id']},
        'trials': trials_by_satur,
    }
    if save:
        # Atomic: shards of different splits may build the same insertion.
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_name(f'{cpath.name}.tmp{os.getpid()}')
        with open(tmp, 'wb') as fh:
            np.save(fh, cache, allow_pickle=True)
        os.replace(tmp, cpath)
    return cache


def get_d_vars(split, pid, mapping='Beryl', lowcontrast=False,
               control=True, nrand=2000, bycontrast=False, cached=None,
               null_batch_size=NULL_BATCH_SIZE, donor_bank=None,
               session_shuffle_null=False,
               actkernel_choice_null=False,
               actkernel_null_mode=None,
               actkernel_pseudo_len_factor=None,
               actkernel_late_sticky=False,
               exclude_sticky_trials=False,
               sticky_late_frac=STICKY_LATE_FRAC,
               sticky_min_run=STICKY_MIN_RUN,
               standard_act_prior=False):

    '''
    for a given session, probe, bin neural activity
    cut into trials, compute d_var per region

    ``cached``: optional per-insertion cache from build_insertion_cache. When
    provided, spikes/clusters/trials are reused (no per-split reload), which is
    the time-efficient path. When None, loads from ONE as before (identical result).

    ``actkernel_choice_null``: if True, use synthetic-choice / synthetic-prior
    nulls. ``*_act`` / ``act_block_*``: fitted ActionKernel choices.
    ``*bayes*``: IBL OptimalBayesian choices (no AK) except ITI unconstrained
    Bayes (stim sequence only; no choice model). Choice L–R: synthetic
    **choices**. Act/Bayes_block prior L–R: synthetic **priors** (act-binary
    from choices, or Bayes-binary from stim). ITI ``block_only`` with
    ``actkernel_null_mode='unconstrained'``: lagged pseudo-session block
    labels (no AK). Mode via ``actkernel_null_mode`` (default ``strat``).
    Takes precedence over session_shuffle_null.

    ``actkernel_pseudo_len_factor``: strat only — multiply BWM pseudo length
    vs the real session (default 3; env ``ACTKERNEL_PSEUDO_LEN_FACTOR``).
    On low accept rate the control loop doubles up to
    ``ACTKERNEL_PSEUDO_LEN_FACTOR_MAX``. Outputs always ``_pseudo_strat``
    (or ``_pseudo_strat_sticky`` if ``actkernel_late_sticky``).

    ``actkernel_late_sticky``: copy-last mixture so synthetic post-0.5
    quintile mean_run matches **this session's** real mean_run (not a
    cohort median). Default False = stationary α. Does not overwrite
    stationary AK files.

    ``session_shuffle_null``: if True and split is choice_stim* /
    choice_duringstim* **or** ``act_block_*`` / ``bayes_block_*`` **or**
    true-block ITI ``block_only``, use Harris unique-null session
    permutation (requires ``donor_bank``):
      - choice L–R: recipient stim×prior defines ``elig_idx``; null labels are
        another eid's choices from the same stim×prior stratum
      - act_block prior L–R: recipient stratum defines ``elig_idx`` (stim×choice
        ±contrast for f1/f2 splits; stim-side only for ``duringstim_{l,r}``;
        choice-side only for ``duringchoice_{l,r}``; none for ``*_fully_unsplit``
        / ``act_block_only``); null labels are another eid's **prior** labels
        from the same conditioning (or the full biased session if none)
      - ``block_only``: no stratum; donor true-block labels lagged to t−1
    Default False → label shuffle (``*block_only*`` still uses
    ``generate_pseudo_blocks``, including under ``standard_act_prior``).

    ``exclude_sticky_trials``: drop last ``sticky_late_frac`` of the session and
    the **tail** of perseveration runs (≥ ``sticky_min_run`` same choice poorly
    explained by non-0 contrast stim; keep first ``sticky_min_run - 1`` trials
    of each such run). Intended for choice L–R sensitivity analyses with
    label-shuffle nulls within stim×block.
    '''
    
    
    saturation_intervals = saturation_for_split(split)

    if cached is not None:
        # Reuse the once-loaded insertion data (spikes/clusters/masked trials).
        spikes = cached['spikes']
        clusters = cached['clusters']
        trials = cached['trials'][saturation_intervals].copy()
        eid = cached.get('eid')
        probe = cached.get('probe')
        if eid is None or probe is None:
            eid, probe = one.pid2eid(pid)
    else:
        eid, probe = one.pid2eid(pid)
        # load in spikes
        spikes, clusters = load_good_units(one, pid)

        # Load in trials data and mask bad trials (False if bad)
        trials, mask = load_trials_for_saturation(one, eid, saturation_intervals)
        if standard_act_prior:
            # Kernel on the full table (masked trials and the unbiased block
            # still in the sequence), then keep the masked rows.
            pack = _standard_act_pack(trials)
            trials = trials[mask]
            trials = apply_standard_act_prior(trials, pack)
        else:
            trials = trials[mask]
    if standard_act_prior and cached is not None:
        # No-op when the pack is current; refreshes packs from before the
        # full-session Bayes prior was added.
        attach_standard_act_prior(cached)
        trials = apply_standard_act_prior(trials, cached['standard_act'])
    # Bayes-optimal prior needs the full stimulus history (incl. 0.5 blocks).
    # Compute before dropping unbiased trials; labels are applied after.
    # Legacy path: this runs on the masked rows. The standard path already
    # attached the full-session Bayes prior (before the mask) above.
    if 'bayes' in split and not standard_act_prior:
        stim_is_left = ~np.isnan(trials['contrastLeft'].astype(float).values)
        bayes_cont, bayes_bin = bayesian_priors(stim_is_left)
        trials = trials.copy()
        trials['bayes_priors'] = bayes_cont
        trials['_bayes_binary'] = bayes_bin

    # Drop true 0.5 only for prior-distance *block_* splits. Choicestim family
    # keeps 0.5 trials (priors overwritten later for act/bayes).
    # Standard act prior already dropped true 0.5 after the full-session kernel.
    if (not standard_act_prior and 'block' in split
            and not is_choicestim_split(split)):
        trials = trials[trials['probabilityLeft']!=0.5] # remove trials without block bias
    if (standard_act_prior and not _split_uses_act_prior(split)
            and not _split_uses_bayes_prior(split)):
        # True-block standard split: same rows as the act version (mask,
        # then true 0.5 dropped), labelled with the task block. Before the
        # ITI lag, which reads probabilityLeft.
        trials = trials.copy()
        trials['probabilityLeft'] = trials['true_priors']
    # ITI true-block: label the pre-stimOn[t] window with pLeft[t-1].
    # Act / Bayes already include trial t-1's observation in priors[t].
    if _is_true_block_iti_split(split):
        trials = _apply_true_block_iti_previous_trial_label(trials)
    # rs_range = [0.08, 2]  # discard [long/short] reaction time trials
    # stim_diff = trials['firstMovement_times'] - trials['stimOn_times']
    if lowcontrast: # restrict to low contrast trials only (for block comparisons)
        rm_trials = np.bitwise_or.reduce([trials['contrastRight']>0.1,
                               trials['contrastLeft']>0.1])
        trials  = trials[~rm_trials]
        
    if standard_act_prior:
        if _split_uses_bayes_prior(split):
            if '_bayes_binary' not in trials:
                raise RuntimeError(
                    f'standard Bayes prior missing on trials for {split}')
            # Full-session Bayes labels, already on the masked, 0.5-dropped
            # rows; true_priors is the saved task block.
            trials = trials.copy()
            trials['probabilityLeft'] = trials['_bayes_binary'].values
    elif _split_uses_act_prior(split):
        # calculate action kernel prior to use for analysis
        trials['true_priors'] = trials['probabilityLeft']
        actions = list(trials['choice'])
        trials['act_priors'], trials['probabilityLeft'] = action_kernel_priors(alpha, actions)
    elif _split_uses_bayes_prior(split):
        # Bayes-optimal prior (stimulus-history inference); same 0.8/0.2 labels
        trials['true_priors'] = trials['probabilityLeft']
        trials['probabilityLeft'] = trials['_bayes_binary'].values

    excl_info = None
    if exclude_sticky_trials:
        trials, excl_info = apply_sticky_trial_exclusion(
            trials, late_frac=sticky_late_frac, min_run=sticky_min_run)
        if len(trials) == 0:
            raise InsufficientTrials('no trials left after sticky exclusion')

    # Structured nulls: choice L–R (Harris / AK) or act_block prior L–R
    # (Harris / AK). AK takes precedence over Harris for both families.
    # ITI true-block unconstrained uses the same block path (no stratum).
    ak_mode = _resolve_actkernel_null_mode(
        actkernel_choice_null, actkernel_null_mode)
    if is_act_prior_bycontrast_split(split) and (
            ak_mode is not None or session_shuffle_null):
        # Harris / AK paths would skip the contrast bins and count matching.
        raise ValueError(f'{split}: plain within-|c| shuffle only')
    if ak_mode is not None and (
            is_act_block_prior_split(split)
            or (_is_true_block_iti_split(split)
                and ak_mode == 'unconstrained')):
        D = _get_d_vars_block_harris(
            split, trials, spikes, clusters, mapping, control, nrand,
            null_batch_size, donor_bank, eid,
            actkernel_null_mode=ak_mode,
            actkernel_pseudo_len_factor=actkernel_pseudo_len_factor,
            actkernel_late_sticky=actkernel_late_sticky,
            standard_act_prior=standard_act_prior)
        if excl_info is not None and isinstance(D, dict):
            D = dict(D)
            D['trial_exclusion'] = excl_info
        return D
    if ((ak_mode is not None or session_shuffle_null)
            and is_choice_lr_split(split)):
        D = _get_d_vars_session_shuffle(
            split, trials, spikes, clusters, mapping, control, nrand,
            null_batch_size, donor_bank, eid,
            actkernel_choice_null=bool(actkernel_choice_null),
            actkernel_null_mode=actkernel_null_mode,
            actkernel_pseudo_len_factor=actkernel_pseudo_len_factor,
            actkernel_late_sticky=actkernel_late_sticky,
            standard_act_prior=standard_act_prior)
        if excl_info is not None and isinstance(D, dict):
            D = dict(D)
            D['trial_exclusion'] = excl_info
        return D
    if session_shuffle_null and (
            is_act_block_prior_split(split) or _is_true_block_iti_split(split)):
        D = _get_d_vars_block_harris(
            split, trials, spikes, clusters, mapping, control, nrand,
            null_batch_size, donor_bank, eid)
        if excl_info is not None and isinstance(D, dict):
            D = dict(D)
            D['trial_exclusion'] = excl_info
        return D

    # Contrast stratification from split name (..._0.125 / ..._c0.125) or legacy
    # bycontrast=True (same trailing-float convention).
    contrast = contrast_from_split(split)
    if bycontrast and contrast is None:
        try:
            contrast = float(split.split('_')[-1])
        except ValueError:
            contrast = None

    events = []
    null_strata_by_row = None  # per-row null sub-stratum (contrast bins)
    trn = []
    if contrast is not None and split == f'stim_{contrast}':
        for side in ['Left', 'Right']:
            events.append(trials['stimOn_times'][
                np.isclose(trials[f'contrast{side}'].astype(float), contrast)])
            trn.append(np.arange(len(trials['stimOn_times']))[
                np.isclose(trials[f'contrast{side}'].astype(float), contrast)])

    def _filter_stim_side(trials_df, side):
        '''Keep stim-side trials; if contrast set, restrict to that |contrast|.'''
        col = f'contrast{side}'
        if contrast is not None:
            return trials_df[np.isclose(trials_df[col].astype(float), contrast)]
        return trials_df[~np.isnan(trials_df[col])]

    # Choicestim family (stim L–R or choice L–R). Port of choicestim_analysis
    # get_d_vars substring dispatch — must run before prior-distance stim_l/stim_r.
    if is_choicestim_split(split):
        alignment = align[split]
        if 'stim_block' in split:
            # Fixed prior; stim L vs R; no choice filter (80 ms via pre_post).
            if 'block_l' in split:
                pleft = 0.8
            elif 'block_r' in split:
                pleft = 0.2
            else:
                print('what is the split?', split)
                return
            for side in ['Right', 'Left']:
                sel = np.bitwise_and.reduce([
                    trials['probabilityLeft'] == pleft,
                    np.isnan(trials[f'contrast{side}']),
                ])
                events.append(trials[alignment][sel])
                trn.append(np.arange(len(trials['choice']))[sel])
        elif 'stim_l' in split:
            # Fixed stim Left; choice L vs R (± fixed prior).
            # Matches choice_stim_l*, choice_duringstim_l* (substring stim_l).
            if 'block_l' in split:
                pleft = 0.8
            elif 'block_r' in split:
                pleft = 0.2
            else:
                pleft = None
            for choice in [1, -1]:
                conds = [
                    trials['choice'] == choice,
                    np.isnan(trials['contrastRight']),
                ]
                if pleft is not None:
                    conds.insert(0, trials['probabilityLeft'] == pleft)
                sel = np.bitwise_and.reduce(conds)
                events.append(trials[alignment][sel])
                trn.append(np.arange(len(trials['choice']))[sel])
        elif 'stim_r' in split:
            # Fixed stim Right; choice L vs R (± fixed prior).
            if 'block_l' in split:
                pleft = 0.8
            elif 'block_r' in split:
                pleft = 0.2
            else:
                pleft = None
            for choice in [1, -1]:
                conds = [
                    trials['choice'] == choice,
                    np.isnan(trials['contrastLeft']),
                ]
                if pleft is not None:
                    conds.insert(0, trials['probabilityLeft'] == pleft)
                sel = np.bitwise_and.reduce(conds)
                events.append(trials[alignment][sel])
                trn.append(np.arange(len(trials['choice']))[sel])
        elif 'choice_l' in split:
            # Fixed choice Left; stim L vs R (± fixed prior).
            # Matches stim_choice_l*, stim_duringchoice_l*.
            if 'block_l' in split:
                pleft = 0.8
            elif 'block_r' in split:
                pleft = 0.2
            else:
                pleft = None
            for side in ['Right', 'Left']:
                conds = [
                    np.isnan(trials[f'contrast{side}']),
                    trials['choice'] == 1,
                ]
                if pleft is not None:
                    conds.insert(0, trials['probabilityLeft'] == pleft)
                sel = np.bitwise_and.reduce(conds)
                events.append(trials[alignment][sel])
                trn.append(np.arange(len(trials['choice']))[sel])
        elif 'choice_r' in split:
            # Fixed choice Right; stim L vs R (± fixed prior).
            if 'block_l' in split:
                pleft = 0.8
            elif 'block_r' in split:
                pleft = 0.2
            else:
                pleft = None
            for side in ['Right', 'Left']:
                conds = [
                    np.isnan(trials[f'contrast{side}']),
                    trials['choice'] == -1,
                ]
                if pleft is not None:
                    conds.insert(0, trials['probabilityLeft'] == pleft)
                sel = np.bitwise_and.reduce(conds)
                events.append(trials[alignment][sel])
                trn.append(np.arange(len(trials['choice']))[sel])
        else:
            print('what is the split?', split)
            return

    elif is_act_prior_bycontrast_split(split):
        # Act prior L vs R by contrast bin / |c|=0, 0-80 ms (standard rows).
        if not standard_act_prior:
            raise ValueError(f'{split} runs only with --standard-act-prior')
        trials, is_l, cmag_rows = act_prior_bycontrast_rows(trials, split, eid)
        for lab in (True, False):
            sel = is_l == lab
            events.append(trials[align[split]][sel])
            trn.append(np.arange(len(trials))[sel])
        null_strata_by_row = cmag_rows

    elif is_goal3_c0_choice_split(split):
        # Revised Goal 3: block L vs R at 0% contrast, within a fixed choice.
        # Include both nominal stimulus sides and both feedback outcomes.
        trials = trials[goal3_c0_choice_mask(trials, split)]
        for pleft in [0.8, 0.2]:
            sel = trials['probabilityLeft'] == pleft
            events.append(trials[align[split]][sel])
            trn.append(np.arange(len(trials['choice']))[sel])

    elif is_choice_unsplit_bycontrast_split(split):
        # Choice L vs R at one |contrast|; both stim sides, priors and
        # outcomes pooled. Choice 1 (left) is the first class.
        cmag = np.nanmax(
            np.c_[trials['contrastLeft'].values.astype(float),
                  trials['contrastRight'].values.astype(float)], axis=1)
        trials = trials[np.isclose(cmag, contrast)]
        for choice in [1, -1]:
            sel = trials['choice'] == choice
            events.append(trials[align[split]][sel])
            trn.append(np.arange(len(trials['choice']))[sel])

    elif split in ACT_BLOCK_UNSPLIT_CHOICE or split in BAYES_BLOCK_UNSPLIT_CHOICE:
        # Prior L vs R within one choice side; firstMovement window; no stim/f1/f2.
        ch = 1 if split.endswith('_l') else -1
        trials = trials[trials['choice'] == ch]
        for pleft in [0.8, 0.2]:
            sel = trials['probabilityLeft'] == pleft
            events.append(trials[align[split]][sel])
            trn.append(np.arange(len(trials['choice']))[sel])

    elif is_act_block_fully_unsplit_split(split):
        # Prior L vs R on all biased trials; no stim/choice/f1/f2.
        # Window from 'durings' / 'duringc' in the name (150 ms post-stim /
        # 150 ms pre-move).
        for pleft in [0.8, 0.2]:
            sel = trials['probabilityLeft'] == pleft
            events.append(trials[align[split]][sel])
            trn.append(np.arange(len(trials['choice']))[sel])

    elif 'stim_l' in split:
        if split in ('act_block_duringstim_l', 'block_duringstim_l',
                     'bayes_block_duringstim_l'):
            # L vs R prior within left-stimulus trials (no choice filter);
            # post-stim window [0, 0.15] via 'durings' in name.
            trials = _filter_stim_side(trials, 'Left')
            for pleft in [0.8, 0.2]:
                events.append(trials[align[split]][trials['probabilityLeft'] == pleft])
                trn.append(np.arange(len(trials['choice']))[trials['probabilityLeft'] == pleft])
        elif 'choice_l' in split and 'f1' in split: # correct trials, f1
            trials = _filter_stim_side(trials, 'Left')
            trials = trials[trials['choice'] == 1]
            for pleft in [0.8, 0.2]:
                    events.append(trials[align[split]][np.bitwise_and.reduce([
                        trials['feedbackType'] == 1, trials['probabilityLeft'] == pleft])])
                    trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
                        trials['feedbackType'] == 1, trials['probabilityLeft'] == pleft])])
        elif 'choice_r' in split and 'f2' in split: 
            # choice_r trials, stim_l so these are incorrect trials, f2
            trials = _filter_stim_side(trials, 'Left')
            trials = trials[trials['choice'] == -1]
            for pleft in [0.8, 0.2]:
                    events.append(trials[align[split]][np.bitwise_and.reduce([
                        trials['feedbackType'] == -1,trials['probabilityLeft'] == pleft])])
                    trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
                        trials['feedbackType'] == -1,trials['probabilityLeft'] == pleft])])
        else:
            print('what is the split?', split)
            return
        
    elif 'stim_r' in split:
        if split in ('act_block_duringstim_r', 'block_duringstim_r',
                     'bayes_block_duringstim_r'):
            # L vs R prior within right-stimulus trials (no choice filter);
            # post-stim window [0, 0.15] via 'durings' in name.
            trials = _filter_stim_side(trials, 'Right')
            for pleft in [0.8, 0.2]:
                events.append(trials[align[split]][trials['probabilityLeft'] == pleft])
                trn.append(np.arange(len(trials['choice']))[trials['probabilityLeft'] == pleft])
        elif 'choice_l' in split and 'f2' in split: # incorrect trials, f2
            trials = _filter_stim_side(trials, 'Right')
            trials = trials[trials['choice'] == 1]
            for pleft in [0.8, 0.2]:
                    events.append(trials[align[split]][np.bitwise_and.reduce([
                        trials['feedbackType'] == -1,trials['probabilityLeft'] == pleft])])
                    trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
                        trials['feedbackType'] == -1,trials['probabilityLeft'] == pleft])])
        elif 'choice_r' in split and 'f1' in split: # choice_r trials, correct, f1
            trials = _filter_stim_side(trials, 'Right')
            trials = trials[trials['choice'] == -1]
            for pleft in [0.8, 0.2]:
                    events.append(trials[align[split]][np.bitwise_and.reduce([
                        trials['feedbackType'] == 1,trials['probabilityLeft'] == pleft])])
                    trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
                        trials['feedbackType'] == 1,trials['probabilityLeft'] == pleft])])
        else:
            print('what is the split?', split)
            return
   
    # elif 'srcrbl_slclbl' in split:
    #     trials = trials[trials['probabilityLeft'] == 0.8]
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                     trials['choice'] == -1,np.isnan(trials['contrastLeft'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                     trials['choice'] == -1,np.isnan(trials['contrastLeft'])])])
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                     trials['choice'] == 1,np.isnan(trials['contrastRight'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                     trials['choice'] == 1,np.isnan(trials['contrastRight'])])])
        
    # elif 'srcrbr_slclbr' in split:
    #     trials = trials[trials['probabilityLeft'] == 0.2]
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                     trials['choice'] == -1,np.isnan(trials['contrastLeft'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                     trials['choice'] == -1,np.isnan(trials['contrastLeft'])])])
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                     trials['choice'] == 1,np.isnan(trials['contrastRight'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                     trials['choice'] == 1,np.isnan(trials['contrastRight'])])])
        
    # elif 'srcrbl_slclbr' in split:
    #     #trials = trials[~rm_trials]
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                   trials['probabilityLeft'] == 0.8, 
    #                   trials['choice'] == -1,np.isnan(trials['contrastLeft'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                trials['probabilityLeft'] == 0.8, 
    #                trials['choice'] == -1,np.isnan(trials['contrastLeft'])])])
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                   trials['probabilityLeft'] == 0.2, 
    #                   trials['choice'] == 1,np.isnan(trials['contrastRight'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                trials['probabilityLeft'] == 0.2, 
    #                trials['choice'] == 1,np.isnan(trials['contrastRight'])])])
        
    # elif 'slclbl_srcrbr' in split:
    #     #trials = trials[~rm_trials]
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                   trials['probabilityLeft'] == 0.8, 
    #                   trials['choice'] == 1,np.isnan(trials['contrastRight'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                trials['probabilityLeft'] == 0.8, 
    #                trials['choice'] == 1,np.isnan(trials['contrastRight'])])])
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                   trials['probabilityLeft'] == 0.2, 
    #                   trials['choice'] == -1,np.isnan(trials['contrastLeft'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                trials['probabilityLeft'] == 0.2, 
    #                trials['choice'] == -1,np.isnan(trials['contrastLeft'])])])
        
    # elif 'slcrbl_srclbl' in split:
    #     trials = trials[trials['probabilityLeft'] == 0.8]
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                     trials['choice'] == -1,np.isnan(trials['contrastRight'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                     trials['choice'] == -1,np.isnan(trials['contrastRight'])])])
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                     trials['choice'] == 1,np.isnan(trials['contrastLeft'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                     trials['choice'] == 1,np.isnan(trials['contrastLeft'])])])
        
    # elif 'slcrbr_srclbr' in split:
    #     trials = trials[trials['probabilityLeft'] == 0.2]
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                     trials['choice'] == -1,np.isnan(trials['contrastRight'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                     trials['choice'] == -1,np.isnan(trials['contrastRight'])])])
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                     trials['choice'] == 1,np.isnan(trials['contrastLeft'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                     trials['choice'] == 1,np.isnan(trials['contrastLeft'])])])
        
    # elif 'slcrbr_srclbl' in split:
    #     #trials = trials[~rm_trials]
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                   trials['probabilityLeft'] == 0.2, 
    #                   trials['choice'] == -1,np.isnan(trials['contrastRight'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                trials['probabilityLeft'] == 0.2, 
    #                trials['choice'] == -1,np.isnan(trials['contrastRight'])])])
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                   trials['probabilityLeft'] == 0.8, 
    #                   trials['choice'] == 1,np.isnan(trials['contrastLeft'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                trials['probabilityLeft'] == 0.8, 
    #                trials['choice'] == 1,np.isnan(trials['contrastLeft'])])])
        
    # elif 'slcrbl_srclbr' in split:
    #     #trials = trials[~rm_trials]
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                   trials['probabilityLeft'] == 0.8, 
    #                   trials['choice'] == -1,np.isnan(trials['contrastRight'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                trials['probabilityLeft'] == 0.8, 
    #                trials['choice'] == -1,np.isnan(trials['contrastRight'])])])
    #     events.append(trials[align[split]][np.bitwise_and.reduce([
    #                   trials['probabilityLeft'] == 0.2, 
    #                   trials['choice'] == 1,np.isnan(trials['contrastLeft'])])])
    #     trn.append(np.arange(len(trials['choice']))[np.bitwise_and.reduce([
    #                trials['probabilityLeft'] == 0.2, 
    #                trials['choice'] == 1,np.isnan(trials['contrastLeft'])])])
    
    elif 'block_only' in split:
        # Optional contrast stratification via trailing _{c} / _c{c} on the name.
        cval = contrast_from_split(split)
        if cval is not None:
            cmag = np.nanmax(
                np.c_[trials['contrastLeft'].values.astype(float),
                      trials['contrastRight'].values.astype(float)], axis=1)
            trials = trials[np.isclose(cmag, cval)]
        for pleft in [0.8, 0.2]:
            events.append(trials[align[split]][trials['probabilityLeft'] == pleft])
            trn.append(np.arange(len(trials['choice']))[trials['probabilityLeft'] == pleft])

    else:
        print('what is the split?', split)
        return
    
    print('#trials per condition: ', len(trn[0]), len(trn[1]))
    if len(trn[0]) < min_trials_per_side or len(trn[1]) < min_trials_per_side:
        raise InsufficientTrials(
            f'need ≥{min_trials_per_side} trials/side, got {len(trn[0])}, {len(trn[1])}')

    assert len(spikes['times']) == len(spikes['clusters']), 'spikes != clusters'   
            
    # bin and cut into trials    
    bins = []

    for event in events:
    
        #  overlapping time bins, bin size = T_BIN, stride = sts 
        bis = []
        st = int(T_BIN(split)//sts) 
        
        for ts in range(st):
    
            bi, _ = bin_spikes2D(spikes['times'],
                               clusters['cluster_id'][spikes['clusters']],
                               clusters['cluster_id'],
                               np.array(event) + ts*sts, 
                               pre_post[split][0], pre_post[split][1], 
                               T_BIN(split))
            bis.append(bi)
            
        ntr, nn, nbin = bi.shape
        ar = np.zeros((ntr, nn, st*nbin))
        
        for ts in range(st):
            ar[:,:,ts::st] = bis[ts]
                           
        bins.append(ar)                   
                                              
    b = np.concatenate(bins)
    
    # recreate temporal trial order              
    dx = np.concatenate([list(zip([True]*len(trn[0]),trn[0])),
                    list(zip([False]*len(trn[1]),trn[1]))])

    b = b[np.argsort(dx[:, 1])]    
    # --- split-halves mask for crossnobis (independent halves) ---
    half1 = (np.arange(b.shape[0]) % 2 == 0)   # trials in split 1
    half2 = ~half1                              # trials in split 2
           
    ntr, nclus, nbins = b.shape 
    
    acs = br.id2acronym(clusters['atlas_id'],mapping=mapping)
               
    acs = np.array(acs)
    wsc = np.concatenate(b,axis=1)

    # Discard cells with any nan or 0 for all bins
    ## currently not doing this - keeping all cells in order to make sure
    ## same cells are included in both manifold & decoding analysis
    ## so that we can project traj onto decoded variable's direction
    goodcells = [k for k in range(wsc.shape[0]) if 
                 (not np.isnan(wsc[k]).any()
                 and wsc[k].any())]
    
    # only count the good cells, later used for normalization
    acs1 = acs[goodcells]
    #b = b[:,goodcells,:]
    #bins2 = [x[:,goodcells,:] for x in bins]
    #bins = bins2    

    # Discard cells in ill-defined regions
    goodcells = ~np.bitwise_or.reduce([acs == reg for 
                     reg in ['void','root']])
    goodcells1 = ~np.bitwise_or.reduce([acs1 == reg for 
                     reg in ['void','root']])
    
    acs = acs[goodcells]
    acs1 = acs1[goodcells1]
    b = b[:,goodcells,:]
    bins2 = [x[:,goodcells,:] for x in bins]
    bins = bins2

    if control:
        # Temporal-order choices for stim_block within-choice null shuffle.
        order = np.argsort(dx[:, 1])
        choices_ord = trials['choice'].to_numpy()[dx[order, 1].astype(int)]
        strata_ord = None
        if null_strata_by_row is not None:
            strata_ord = np.round(
                np.asarray(null_strata_by_row)[dx[order, 1].astype(int)], 4)
        iti_pos_ord, n_full = None, None
        if 'block_only' in split and standard_act_prior:
            iti_pos, n_full = _iti_full_label_pos(trials)
            if iti_pos is None:
                raise RuntimeError(
                    f'standard ITI null [{split}]: no full-session rows')
            iti_pos_ord = iti_pos[dx[order, 1].astype(int)]
        D = _compute_control_D(
            b, bins, acs, acs1, dx, half1, half2, ntr, nrand, split,
            null_batch_size=null_batch_size,
            choices=choices_ord if 'stim_block' in split else None,
            strata=strata_ord, iti_pos=iti_pos_ord, n_full=n_full,
        )
        if excl_info is not None:
            D = dict(D)
            D['trial_exclusion'] = excl_info
            D['null_scheme'] = 'label_shuffle_excl_sticky'
        return D

    # average trials per condition (no null)
    print('all trials')
    w0 = [bi.mean(axis=0) for bi in bins]
    s0 = [bi.var(axis=0) for bi in bins]

    ws = np.array(w0)
    ss = np.array(s0)

    # strictly standardized mean difference (single-cell, true split only)
    d_var = (((ws[0] - ws[1]) / ((ss[0] + ss[1]) ** 0.5)) ** 2)
    d_euc = (ws[0] - ws[1]) ** 2

    return {
        'acs': acs,
        'acs1': acs1,
        'd_vars': d_var,
        'd_eucs': d_euc,
        'ws': ws[:ntravis],
    }


def _pool_scale():
    return 1.0 / b_size if b_size else 1.0


class SplitPoolAccumulator:
    '''
    Streaming pool across insertions for one split (replaces per-insertion
    manifold/{split}/*.npy + separate d_var_stacked pass).

    shard: optional int. When set, checkpoints go to {split}.shard{k}.npy so
    multiple Slurm jobs can process disjoint insertion subsets in parallel,
    then merge_shards() + finalize().
    '''

    def __init__(self, split, min_reg=min_reg, shard=None):
        self.split = split
        self.min_reg = min_reg
        self.shard = shard
        self.pooled_keys = set()
        self.key_order = []
        self.acs = []
        self.acs1 = []
        self.ws = []
        self.regdv0 = {}
        self.regde0 = {}
        self.uperms = {}

    def _path(self):
        return _stream_acc_path(self.split, shard=self.shard)

    @classmethod
    def load(cls, split, min_reg=min_reg, shard=None):
        path = _stream_acc_path(split, shard=shard)
        if not path.exists():
            return cls(split, min_reg=min_reg, shard=shard)
        try:
            state = np.load(path, allow_pickle=True).item()
        except Exception as exc:
            # Truncated/corrupt checkpoint (e.g. job killed mid-np.save before
            # atomic-write fix). Quarantine and start fresh rather than crash.
            bad = path.with_suffix(path.suffix + f'.corrupt.{os.getpid()}')
            try:
                path.rename(bad)
                print(f'WARNING: corrupt stream_acc for {split}: {exc}')
                print(f'  quarantined -> {bad}; restarting accumulator from empty')
            except OSError:
                print(f'WARNING: corrupt stream_acc for {split}: {exc}; starting empty')
            return cls(split, min_reg=min_reg, shard=shard)
        acc = cls(split, min_reg=min_reg, shard=shard)
        acc.pooled_keys = set(state['pooled_keys'])
        acc.key_order = list(state.get('key_order') or [])
        if len(acc.key_order) != len(state['acs']):
            if state.get('uperms') and len(state['uperms']) == len(state['acs']):
                acc.key_order = list(state['uperms'].keys())
            else:
                acc.key_order = [f'ins_{i}' for i in range(len(state['acs']))]
        acc.acs = state['acs']
        acc.acs1 = state['acs1']
        acc.ws = state['ws']
        acc.regdv0 = state['regdv0']
        acc.regde0 = state['regde0']
        acc.uperms = state['uperms']
        return acc

    def add(self, eid_probe, D_):
        if eid_probe in self.pooled_keys:
            return False
        if not hasattr(self, 'key_order') or self.key_order is None:
            self.key_order = []
        if 'uperms' in D_:
            self.uperms[eid_probe] = D_['uperms']
        self.acs.append(D_['acs'])
        self.acs1.append(D_['acs1'])
        self.ws.append(D_['ws'])
        self.key_order.append(eid_probe)
        scale = _pool_scale()
        if 'D' not in D_:
            raise ValueError('stream_pool requires control=True (regional null curves in D_)')
        for reg in D_['D']:
            self.regdv0.setdefault(reg, []).append(
                np.array(D_['D'][reg]['d_vars']) * scale)
            self.regde0.setdefault(reg, []).append(
                np.array(D_['D'][reg]['d_eucs']) * scale)
        self.pooled_keys.add(eid_probe)
        return True

    def save(self):
        '''Atomic checkpoint: write to a temp *.npy then os.replace so a kill
        mid-write cannot leave a truncated file at the real path.'''
        path = self._path()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Must end in .npy so np.save does not append another .npy suffix.
        tmp = path.parent / f'.{path.stem}.tmp.{os.getpid()}.npy'
        key_order = getattr(self, 'key_order', None)
        if key_order is None or len(key_order) != len(self.acs):
            if self.uperms and len(self.uperms) == len(self.acs):
                key_order = list(self.uperms.keys())
            else:
                key_order = [f'ins_{i}' for i in range(len(self.acs))]
            self.key_order = key_order
        payload = {
            'pooled_keys': list(self.pooled_keys),
            'key_order': list(self.key_order),
            'acs': self.acs,
            'acs1': self.acs1,
            'ws': self.ws,
            'regdv0': self.regdv0,
            'regde0': self.regde0,
            'uperms': self.uperms,
        }
        try:
            np.save(tmp, payload, allow_pickle=True)
            os.replace(tmp, path)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    def finalize(self, save=True, cleanup_checkpoint=True):
        '''Write manifold/res/{split}*.npy (same layout as d_var_stacked).

        After a successful write, remove stream_acc checkpoints for this split
        (unsharded + shards).
        '''
        out = _finalize_pooled_split(
            self.split, self.acs, self.acs1, self.ws,
            self.regdv0, self.regde0, self.min_reg, save=save,
        )
        if save:
            _write_skip_summary(self.split, self.pooled_keys)
        if save and cleanup_checkpoint:
            final = Path(pth_res, f'{output_split_name(self.split)}.npy')
            if final.exists():
                for path in [_stream_acc_path(self.split)] + _stream_acc_shard_paths(self.split):
                    if path.exists():
                        path.unlink()
                        print(f'removed stream_acc checkpoint {path}')
        return out


def merge_stream_acc_shards(split, min_reg=min_reg, include_unsharded=True):
    '''
    Merge {split}.shard*.npy (and optional {split}.npy) into one accumulator.
    Shards must be insertion-disjoint. Returns the merged SplitPoolAccumulator.
    '''
    paths = []
    if include_unsharded:
        p0 = _stream_acc_path(split)
        if p0.exists():
            paths.append(p0)
    paths.extend(_stream_acc_shard_paths(split))
    if not paths:
        return SplitPoolAccumulator(split, min_reg=min_reg)

    merged = SplitPoolAccumulator(split, min_reg=min_reg)
    merged.key_order = []
    for path in paths:
        try:
            state = np.load(path, allow_pickle=True).item()
        except Exception as exc:
            raise RuntimeError(f'Cannot load shard {path}: {exc}') from exc
        key_order = state.get('key_order')
        if not key_order or len(key_order) != len(state['acs']):
            if state.get('uperms') and len(state['uperms']) == len(state['acs']):
                key_order = list(state['uperms'].keys())
            else:
                key_order = [f'{path.stem}_{i}' for i in range(len(state['acs']))]
        n_before = len(merged.acs)
        skipped = 0
        for i, key in enumerate(key_order):
            if key in merged.pooled_keys:
                skipped += 1
                continue
            merged.acs.append(state['acs'][i])
            merged.acs1.append(state['acs1'][i])
            merged.ws.append(state['ws'][i])
            merged.pooled_keys.add(key)
            merged.key_order.append(key)
            if key in state.get('uperms', {}):
                merged.uperms[key] = state['uperms'][key]
        n_added = len(merged.acs) - n_before
        if skipped:
            raise RuntimeError(
                f'Overlap merging {path}: {skipped} duplicate keys. '
                f'Shards must be insertion-disjoint.'
            )
        if n_added != len(state['acs']):
            raise RuntimeError(f'Unexpected merge size for {path}')
        for reg, arrs in state.get('regdv0', {}).items():
            merged.regdv0.setdefault(reg, []).extend(arrs)
        for reg, arrs in state.get('regde0', {}).items():
            merged.regde0.setdefault(reg, []).extend(arrs)
        print(f'merged {path.name}: +{n_added} insertions '
              f'(total {len(merged.pooled_keys)})')
    return merged


def finalize_stream_shards(split, min_reg=min_reg, cleanup=None):
    '''Merge all shards for ``split`` and write manifold/res/{split}*.npy.

    ``cleanup``: remove stream_acc after a successful write. Default: keep
    checkpoints for Harris unique-null (``RES_FILE_SUFFIX=_harris_unique`` or
    env ``KEEP_STREAM_ACC=1``) so unique counts remain inspectable; otherwise
    delete (legacy).
    '''
    if cleanup is None:
        keep = (
            str(os.environ.get('KEEP_STREAM_ACC', '')).lower() in (
                '1', 'true', 'yes')
            or RES_FILE_SUFFIX == '_harris_unique'
            or str(RES_FILE_SUFFIX).startswith('_harris')
        )
        cleanup = not keep
    acc = merge_stream_acc_shards(split, min_reg=min_reg)
    print(f'finalize {split}: {len(acc.pooled_keys)} insertions pooled '
          f'(cleanup_stream_acc={cleanup})')
    return acc.finalize(save=True, cleanup_checkpoint=cleanup)


def _accumulate_from_D(D_, regdv0, regde0, acs, acs1, ws, uperms, key):
    '''Add one insertion result into pool lists (used by d_var_stacked).'''
    if 'uperms' in D_:
        uperms[key] = D_['uperms']
    acs.append(D_['acs'])
    acs1.append(D_['acs1'])
    ws.append(D_['ws'])
    scale = _pool_scale()
    for reg in D_.get('D', {}):
        regdv0.setdefault(reg, []).append(np.array(D_['D'][reg]['d_vars']) * scale)
        regde0.setdefault(reg, []).append(np.array(D_['D'][reg]['d_eucs']) * scale)


def _euc_curve_summary(curves, split):
    '''Summary statistics for one true curve followed by its null curves.'''
    curves = np.asarray(curves)
    amps = np.ptp(curves, axis=1)
    n_null = max(int(curves.shape[0]) - 1, 0)
    # Exact-style p on the stored null set: (1 + #null≥obs) / (1 + n_null).
    # Equivalent to mean(amps >= amps[0]) when row 0 is the observed curve.
    p_euc = float(np.mean(amps >= amps[0])) if curves.shape[0] else np.nan
    d_euc = curves[0] - np.mean(curves[1:], axis=0) if n_null else curves[0].copy()
    d_euc = d_euc - np.min(d_euc)
    amp_euc = float(np.max(d_euc))
    loc = np.where(d_euc > 0.7 * amp_euc)[0]
    lat_euc = (
        float(np.linspace(
            -pre_post[split][0], pre_post[split][1], len(d_euc))[loc[0]])
        if len(loc) else np.nan
    )
    return {
        'p_euc': p_euc,
        'd_euc': d_euc,
        'amp_euc': amp_euc,
        'lat_euc': lat_euc,
        'n_null': n_null,
    }


def _pool_insertion_curve_arrays(arrays, n_mc_null=None, rng_seed=0, exact=True):
    '''Sum per-insertion (1+U_i, T) curve stacks into one (1+n_null, T) stack.

    Index-aligned ``nansum`` only when every insertion has the **full**
    ``nrand`` nulls (classic equal-length MC). If any insertion saturated its
    unique-null pool (``U_i < nrand``) or lengths differ, the pooled null is
    the product of per-insertion unique sets: each pooled null is the sum of
    one null per insertion. ``n_mc_null`` (default ``nrand``) draws are taken
    from that product. With ``exact`` and ∏U_i ≤ ``n_mc_null``, every
    combination is listed instead, so the p-value is exact. The resolution
    is set by the product, not by the smallest U_i (alternative_null_fixes
    2026-10-30, problem 3). Observed = sum of obs.
    '''
    arrays = [np.asarray(a, dtype=float) for a in arrays if a is not None]
    if not arrays:
        raise ValueError('no curve arrays to pool')
    lengths = [a.shape[0] for a in arrays]
    T = arrays[0].shape[-1]
    obs = np.sum([a[0] for a in arrays], axis=0)
    null_counts = [max(a.shape[0] - 1, 0) for a in arrays]
    if any(c < 1 for c in null_counts):
        raise ValueError('pool requires ≥1 null curve per insertion')
    # Aligned sum only for a complete equal-length null stack (all filled nrand).
    if len(set(lengths)) == 1 and null_counts[0] >= int(nrand):
        stacked = np.nansum(arrays, axis=0)
        stacked[0] = obs
        return stacked
    n_mc = int(n_mc_null if n_mc_null is not None else nrand)
    n_mc = max(n_mc, 1)
    n_prod = 1
    for c in null_counts:
        n_prod *= c
        if n_prod > n_mc:
            break
    if exact and n_prod <= n_mc:
        import itertools
        combos = list(itertools.product(*[range(1, c + 1) for c in null_counts]))
        out = np.zeros((1 + len(combos), T), dtype=float)
        out[0] = obs
        for k, idx in enumerate(combos):
            out[k + 1] = np.sum([a[i] for a, i in zip(arrays, idx)], axis=0)
        return out
    out = np.zeros((1 + n_mc, T), dtype=float)
    out[0] = obs
    rng = np.random.default_rng(rng_seed)
    for k in range(n_mc):
        acc = np.zeros(T, dtype=float)
        for a, n_u in zip(arrays, null_counts):
            acc += a[1 + int(rng.integers(0, n_u))]
        out[k + 1] = acc
    return out


def _finalize_pooled_split(split, acs, acs1, ws, regdv0, regde0, min_reg=min_reg,
                         save=True):
    if not acs:
        return {}, {}
    acs_cat = np.concatenate(acs)
    acs1_cat = np.concatenate(acs1)
    ws_cat = np.concatenate(ws, axis=1)
    regs0 = Counter(acs1_cat)
    regs = {reg: regs0[reg] for reg in regs0 if regs0[reg] > min_reg}

    # Stable seed per split so ragged Harris product-MC is reproducible.
    import hashlib
    split_seed = int(hashlib.md5(str(split).encode()).hexdigest()[:8], 16)
    regdv = {
        reg: (_pool_insertion_curve_arrays(
            regdv0[reg], rng_seed=split_seed + 17) / regs[reg]) ** 0.5
        for reg in regs
    }
    regde = {
        reg: _euc_root(_pool_insertion_curve_arrays(
            regde0[reg], rng_seed=split_seed + 31) / regs[reg])
        for reg in regs
    }

    r = {}
    for reg in regs:
        res = _euc_curve_summary(regde[reg], split)
        dat = ws_cat[:, acs_cat == reg, :]
        res['nclus'] = regs[reg]
        # Unique nulls per insertion: the smallest one bounds how far a
        # region dominated by that insertion can go (Harris, problem 3).
        u = [max(np.asarray(a).shape[0] - 1, 0) for a in regde0[reg]]
        res['n_insertions'] = len(u)
        res['min_insertion_nulls'] = int(min(u)) if u else 0
        res['ws'] = dat[:2]
        r[reg] = res

    # Pool raw squared distances over every valid neuron before normalization.
    # This is a literal all-region population result, not an average of regional
    # RMS curves. It also includes regions below the per-region min_reg cutoff.
    all_nclus = len(acs1_cat)
    all_regde = None
    all_result = {}
    if all_nclus and regde0:
        # Per-region raw stacks (pre-normalization), then neuron-weighted pool.
        # Use the same pooling rule as regde (aligned or ragged product-MC).
        per_reg_raw = []
        for reg, arrs in regde0.items():
            per_reg_raw.append(_pool_insertion_curve_arrays(
                arrs, rng_seed=split_seed + 47, exact=False))
        # Align null counts if product-MC lengths differ across regions
        # (should match when using the same n_mc); truncate to min.
        n_rows = min(a.shape[0] for a in per_reg_raw)
        all_raw = np.sum([a[:n_rows] for a in per_reg_raw], axis=0)
        all_regde = _euc_root(all_raw / all_nclus)
        all_result = _euc_curve_summary(all_regde, split)
        all_result['nclus'] = all_nclus
        all_result['n_regions'] = len(regde0)

    if save:
        out_base = output_split_name(split)
        np.save(Path(pth_res, f'{out_base}.npy'), r, allow_pickle=True)
        np.save(Path(pth_res, f'{out_base}_regde.npy'), regde, allow_pickle=True)
        np.save(Path(pth_res, f'{out_base}_all.npy'), all_result, allow_pickle=True)
        if all_regde is not None:
            np.save(
                Path(pth_res, f'{out_base}_all_regde.npy'),
                all_regde,
                allow_pickle=True,
            )
    return r, regde


def identify_good_session(eid):
    #sess_loader = SessionLoader(one, eid)
    #sess_loader.load_trials()
    #trials = sess_loader.trials
    trials, mask = load_trials_and_mask(one, eid)
    
    #remove sessions with less than 400 trials
    if len(trials) < 400:
        return 0
    
    else:        
        #identify overall performance
        performance = len(trials[trials['feedbackType']==1.0])/len(trials)
        #identify performance in zero contrast trials
        zeroleft_trials = trials[trials['contrastLeft']==0]
        zeroright_trials = trials[trials['contrastRight']==0]
        zero_trials = pd.concat([zeroleft_trials, zeroright_trials])
        #remove trials that had no bias at the beginning of a session
        zero_trials = zero_trials[zero_trials['probabilityLeft']!=0.5]
        nocontrast_performance = len(zero_trials[zero_trials['feedbackType']==1.0])/len(zero_trials)
        if performance > 0.8 and nocontrast_performance > 0.6:
            return 1
        else:
            return 0

'''    
###
### bulk processing 
###    
''' 

def get_all_d_vars(split, eids_plus = None, control = True,
                   mapping='Beryl', bycontrast=True, restart=True):

    '''
    for all BWM insertions, get the PSTHs and acronyms
    '''
    
    time00 = time.perf_counter()
    
    print('split', split, 'control', control)
    
    if eids_plus is None:
        df = bwm_query(one)
        eids_plus = df[['eid','probe_name', 'pid']].values

    def pid__(eid,probe_name):
        return df[np.bitwise_and(df['eid'] == eid, 
                          df['probe_name'] == probe_name
                          )]['pid'].values[0]

    # save results per insertion (eid_probe) in FlatIron folder
    pth = Path(one.cache_dir, 'manifold', split) 
    pth.mkdir(parents=True, exist_ok=True)

    if restart: # only go through all the insertions not already stored in pth
        ss = [f for f in os.listdir(pth) if f.endswith(".npy")]  # get insertions
        current_pids = [pid__(s.split('_')[0], s.split('_')[1].split('.')[0]) for s in ss]
        eids_plus = np.array([entry for entry in eids_plus if entry[2] not in current_pids])
 
    Fs = []   
    k=0
    print(f'Processing {len(eids_plus)} insertions')
    for i in eids_plus:
        eid, probe, pid = i
        k+=1
          
        time0 = time.perf_counter()
        try:
            D_ = get_d_vars(split, pid, control=control, mapping=mapping, bycontrast=bycontrast)
            eid_probe = eid+'_'+probe
            
            np.save(Path(pth,f'{eid_probe}.npy'), D_, allow_pickle=True)
                                         
            gc.collect() 
            print(k, 'of', len(eids_plus), 'ok') 
        except:
            Fs.append(pid)
            gc.collect()
            print(k, 'of', len(eids_plus), 'fail', pid)
            
        time1 = time.perf_counter()
        print(time1 - time0, 'sec')
                                
               
    time11 = time.perf_counter()
    print((time11 - time00)/60, f'min for the complete bwm set, {split}')
    print(f'{len(Fs)}, load failures:')
    print(Fs)

    
def get_all_d_vars_goodsession(split, eids_plus = None, control = True,
                   mapping='Beryl', bycontrast=True):

    '''
    for all BWM insertions, get the PSTHs and acronyms
    '''
    
    time00 = time.perf_counter()
    
    print('split', split, 'control', control)
    
    if eids_plus is None:
        df = bwm_query(one)
        eids_plus = df[['eid','probe_name', 'pid']].values

    # save results per insertion (eid_probe) in FlatIron folder
    pth = Path(one.cache_dir, 'manifold', split) 
    pth.mkdir(parents=True, exist_ok=True)
 
    Fs = []   
    k=0
    print(f'Processing {len(eids_plus)} insertions')
    for i in eids_plus:
        eid, probe, pid = i
        k+=1
          
        time0 = time.perf_counter()
        try:
            goodsession = identify_good_session(eid)
            if goodsession==0:
                print(k, 'of', len(eids_plus), 'notgoodperformance') 
                continue
            D_ = get_d_vars(split, pid, control=control, mapping=mapping, bycontrast=bycontrast)
            eid_probe = eid+'_'+probe
            
            np.save(Path(pth,f'{eid_probe}.npy'), D_, allow_pickle=True)
                                         
            gc.collect() 
            print(k, 'of', len(eids_plus), 'ok') 
        except:
            Fs.append(pid)
            gc.collect()
            print(k, 'of', len(eids_plus), 'fail', pid)
            
        time1 = time.perf_counter()
        print(time1 - time0, 'sec')
                                
               
    time11 = time.perf_counter()
    print((time11 - time00)/60, f'min for the complete bwm set, {split}')
    print(f'{len(Fs)}, load failures:')
    print(Fs)

    
def get_all_d_vars_badsession(split, eids_plus = None, control = True,
                   mapping='Beryl', bycontrast=True):

    '''
    for all BWM insertions, get the PSTHs and acronyms
    '''
    
    time00 = time.perf_counter()
    
    print('split', split, 'control', control)
    
    if eids_plus is None:
        df = bwm_query(one)
        eids_plus = df[['eid','probe_name', 'pid']].values

    # save results per insertion (eid_probe) in FlatIron folder
    pth = Path(one.cache_dir, 'manifold', split) 
    pth.mkdir(parents=True, exist_ok=True)
 
    Fs = []   
    k=0
    print(f'Processing {len(eids_plus)} insertions')
    for i in eids_plus:
        eid, probe, pid = i
        k+=1
          
        time0 = time.perf_counter()
        try:
            goodsession = identify_good_session(eid)
            if goodsession==1:
                print(k, 'of', len(eids_plus), 'skip,goodperformance') 
                continue
            D_ = get_d_vars(split, pid, control=control, mapping=mapping, bycontrast=bycontrast)
            eid_probe = eid+'_'+probe
            
            np.save(Path(pth,f'{eid_probe}.npy'), D_, allow_pickle=True)
                                         
            gc.collect() 
            print(k, 'of', len(eids_plus), 'ok') 
        except:
            Fs.append(pid)
            gc.collect()
            print(k, 'of', len(eids_plus), 'fail', pid)
            
        time1 = time.perf_counter()
        print(time1 - time0, 'sec')
                                
               
    time11 = time.perf_counter()
    print((time11 - time00)/60, f'min for the complete bwm set, {split}')
    print(f'{len(Fs)}, load failures:')
    print(Fs)

    
def get_all_d_vars_allsplits(splits_list, eids_plus=None, control=True,
                             mapping='Beryl', bycontrast=False, restart=True,
                             use_cache=True, save_cache=True,
                             stream_pool=False, save_per_insertion=None,
                             null_batch_size=NULL_BATCH_SIZE, nrand=nrand,
                             shard_idx=None, n_shards=None, finalize=True,
                             session_shuffle_null=False,
                             actkernel_choice_null=False,
                             actkernel_null_mode=None,
                             actkernel_pseudo_len_factor=None,
                             actkernel_late_sticky=False,
                             exclude_sticky_trials=False,
                             sticky_late_frac=STICKY_LATE_FRAC,
                             sticky_min_run=STICKY_MIN_RUN,
                             standard_act_prior=False):
    '''
    Time-efficient driver: iterate insertions in the OUTER loop, load each
    insertion's raw data ONCE (build_insertion_cache), then compute ALL splits
    for that insertion from the cached data. Replaces calling get_all_d_vars per
    split (which reloaded spikes/trials for every split).

    When ``stream_pool=True``, results are accumulated into
    ``manifold/res/_stream_acc/{split}.npy`` and finalized to
    ``manifold/res/{split}*.npy`` without writing per-insertion
    ``manifold/{split}/{eid_probe}.npy`` (major disk savings).

    Sharding (parallel Slurm jobs for one split):
      shard_idx, n_shards — process eids_plus[shard_idx::n_shards], write
      ``{split}.shard{k}.npy``. Set finalize=False on shard workers; run
      finalize_stream_shards(split) after all shards complete.

  ``save_per_insertion``: write manifold/{split}/{eid_probe}.npy (default False
    when stream_pool else True). ``restart``: skip (split, insertion) already done.

    ``actkernel_choice_null``: if True, choice_stim* / choice_duringstim* use
    BWM-style ActionKernel synthetic-session nulls
    (``scripts/simulate_synthetic_choices.synthetic_sessions_from_trials``).
    Takes precedence over session_shuffle_null.

    ``session_shuffle_null``: if True, choice_stim* / choice_duringstim* **or**
    ``act_block_*`` use Harris unique-null session-permutation (loads donor
    bank). Choice: donor choices in stim×prior stratum. Act_block: donor
    **prior** labels in stim×choice×feedback (±contrast) stratum.
    Default False.

    ``exclude_sticky_trials``: drop late-session + perseveration trials before
    distance/null (see ``apply_sticky_trial_exclusion``). Prefer directing
    outputs to ``manifold/res_excl_sticky`` via ``configure_excl_sticky_output_dirs``.
    '''
    if exclude_sticky_trials and standard_act_prior:
        raise ValueError(
            'standard_act_prior and exclude_sticky_trials use different output dirs')
    if standard_act_prior:
        configure_standard_output_dirs()
    elif exclude_sticky_trials:
        configure_excl_sticky_output_dirs()
    ak_mode = _resolve_actkernel_null_mode(
        actkernel_choice_null, actkernel_null_mode)
    configure_null_file_suffix(
        actkernel_choice_null=actkernel_choice_null,
        session_shuffle_null=session_shuffle_null and ak_mode is None,
        actkernel_null_mode=actkernel_null_mode,
        actkernel_pseudo_len_factor=actkernel_pseudo_len_factor,
        actkernel_late_sticky=actkernel_late_sticky,
    )
    if save_per_insertion is None:
        save_per_insertion = not stream_pool
    if (shard_idx is None) ^ (n_shards is None):
        raise ValueError('Provide both shard_idx and n_shards, or neither')
    if n_shards is not None:
        n_shards = int(n_shards)
        shard_idx = int(shard_idx)
        if not (0 <= shard_idx < n_shards):
            raise ValueError(f'shard_idx must be in [0, {n_shards})')
        if not stream_pool:
            raise ValueError('Sharding requires stream_pool=True')
        if finalize and n_shards > 1:
            print('NOTE: shard worker with finalize=True will only finalize '
                  'this shard\'s insertions; prefer finalize=False + '
                  'finalize_stream_shards after all shards finish')

    time00 = time.perf_counter()
    print('splits', splits_list, 'control', control, 'use_cache', use_cache,
          'stream_pool', stream_pool, 'null_batch_size', null_batch_size,
          'shard', shard_idx, '/', n_shards, 'finalize', finalize,
          'session_shuffle_null', session_shuffle_null,
          'actkernel_choice_null', actkernel_choice_null,
          'actkernel_null_mode', actkernel_null_mode,
          'actkernel_pseudo_len_factor', actkernel_pseudo_len_factor,
          'actkernel_late_sticky', actkernel_late_sticky,
          'exclude_sticky_trials', exclude_sticky_trials,
          'standard_act_prior', standard_act_prior)

    donor_bank = None
    use_donor = (session_shuffle_null
                 and ak_mode is None
                 and any(is_harris_eligible_split(sp) for sp in splits_list))
    if use_donor:
        donor_bank = load_choice_donor_bank(
            standard_act=bool(standard_act_prior))
        print(f'harris donor bank: {len(donor_bank)} eids'
              f'{" (standard act)" if standard_act_prior else ""}')
    elif session_shuffle_null and ak_mode is None:
        print('WARNING: --session-shuffle-null set but no choice_stim*/'
              'choice_duringstim*/act_block* splits in list')
    elif ak_mode is not None and any(
            is_choice_lr_split(sp) or is_act_block_prior_split(sp)
            for sp in splits_list):
        print(f'actkernel null mode={ak_mode} enabled'
              f' (pseudo_len_factor='
              f'{_actkernel_pseudo_len_factor(actkernel_pseudo_len_factor):g}'
              f', late_sticky={bool(actkernel_late_sticky)})')
    elif ak_mode is not None:
        print('WARNING: actkernel null set but no choice_stim*/'
              'choice_duringstim*/act_block* splits in list')

    if eids_plus is None:
        df = bwm_query(one)
        eids_plus = df[['eid', 'probe_name', 'pid']].values
    eids_plus = np.asarray(eids_plus)
    if n_shards is not None:
        eids_plus = eids_plus[shard_idx::n_shards]
        print(f'Shard {shard_idx}/{n_shards}: {len(eids_plus)} insertions')

    accumulators = {}
    if stream_pool:
        for split in splits_list:
            accumulators[split] = SplitPoolAccumulator.load(
                split, shard=shard_idx)
    elif save_per_insertion:
        for split in splits_list:
            Path(one.cache_dir, 'manifold', split).mkdir(parents=True, exist_ok=True)

    Fs = []
    k = 0
    print(f'Processing {len(eids_plus)} insertions x {len(splits_list)} splits')
    for eid, probe, pid in eids_plus:
        k += 1
        eid_probe = f'{eid}_{probe}'
        time0 = time.perf_counter()

        pending = []
        for split in splits_list:
            if stream_pool:
                if restart and eid_probe in accumulators[split].pooled_keys:
                    continue
            elif restart and save_per_insertion:
                outp = Path(one.cache_dir, 'manifold', split, f'{eid_probe}.npy')
                if outp.exists():
                    continue
            pending.append(split)
        if not pending:
            print(k, 'of', len(eids_plus), 'all splits done, skip')
            continue

        try:
            cache = (build_insertion_cache(pid, save=save_cache, restart=restart,
                                           eid=eid, probe=probe)
                     if use_cache else None)
            if standard_act_prior and cache is not None:
                attach_standard_act_prior(cache)
        except Exception as exc:
            if is_missing_local_data(exc, one):
                raise
            Fs.append(pid)
            gc.collect()
            print(k, 'of', len(eids_plus), 'fail (load)', pid, exc)
            continue

        n_ok = 0
        n_skip = 0
        for split in pending:
            try:
                D_ = get_d_vars(split, pid, control=control, mapping=mapping,
                                bycontrast=bycontrast, cached=cache,
                                null_batch_size=null_batch_size, nrand=nrand,
                                donor_bank=donor_bank,
                                session_shuffle_null=session_shuffle_null,
                                actkernel_choice_null=actkernel_choice_null,
                                actkernel_null_mode=actkernel_null_mode,
                                actkernel_pseudo_len_factor=actkernel_pseudo_len_factor,
                                actkernel_late_sticky=actkernel_late_sticky,
                                exclude_sticky_trials=exclude_sticky_trials,
                                sticky_late_frac=sticky_late_frac,
                                sticky_min_run=sticky_min_run,
                                standard_act_prior=standard_act_prior)
                if stream_pool:
                    accumulators[split].add(eid_probe, D_)
                    accumulators[split].save()
                if save_per_insertion:
                    outp = Path(one.cache_dir, 'manifold', split, f'{eid_probe}.npy')
                    np.save(outp, D_, allow_pickle=True)
                n_ok += 1
            except InsufficientTrials as exc:
                n_skip += 1
                print('   split skip', split, pid, exc)
                if stream_pool:
                    _record_skip(split, eid_probe, exc, shard=shard_idx)
            except Exception as exc:
                if is_missing_local_data(exc, one):
                    raise
                print('   split fail', split, pid, exc)
        del cache
        gc.collect()
        time1 = time.perf_counter()
        print(k, 'of', len(eids_plus),
              f'ok {n_ok}/{len(pending)} splits',
              f'skip {n_skip}',
              round(time1 - time0, 1), 'sec')

    if stream_pool and finalize:
        for split in splits_list:
            if n_shards is not None and n_shards > 1:
                print('shard done — skipping finalize (run finalize_stream_shards later)')
                print(f'  {split} shard{shard_idx}: {len(accumulators[split].pooled_keys)} insertions')
            else:
                print('finalize stream pool', split, f'({len(accumulators[split].pooled_keys)} insertions)')
                accumulators[split].finalize()

    time11 = time.perf_counter()
    print((time11 - time00) / 60, f'min for {len(eids_plus)} insertions x {len(splits_list)} splits')
    print(f'{len(Fs)} load failures:')
    print(Fs)


def cache_all_insertions(eids_plus=None, restart=True):
    '''Build (and persist) the per-insertion raw-data cache for all BWM insertions.'''
    if eids_plus is None:
        df = bwm_query(one)
        eids_plus = df[['eid', 'probe_name', 'pid']].values
    Fs = []
    for k, (eid, probe, pid) in enumerate(eids_plus, 1):
        t0 = time.perf_counter()
        try:
            build_insertion_cache(pid, restart=restart, eid=eid, probe=probe)
            print(k, 'of', len(eids_plus), 'cached', round(time.perf_counter() - t0, 1), 'sec')
        except Exception as exc:
            Fs.append(pid)
            print(k, 'of', len(eids_plus), 'fail', pid, exc)
        gc.collect()
    print(f'{len(Fs)} cache failures:', Fs)


def _ols_slope(x, y):
    '''OLS slope of y on x. Matches ``np.polyfit(..., 1)[0]`` for finite inputs.'''
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or x.size != y.size or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return np.nan
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom <= 0:
        return np.nan
    return float(np.dot(xc, y - y.mean()) / denom)


def _ols_slope_rows(x, Y):
    '''OLS slope of each row of ``Y`` (n, k) on ``x`` (k,).'''
    x = np.asarray(x, dtype=float)
    Y = np.asarray(Y, dtype=float)
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom <= 0 or Y.ndim != 2 or Y.shape[1] != x.size:
        return np.full(Y.shape[0] if Y.ndim == 2 else 0, np.nan)
    yc = Y - Y.mean(axis=1, keepdims=True)
    return (yc @ xc) / denom


def _two_sided_perm_p(obs, null):
    '''Two-sided permutation p: (1 + #{|null| ≥ |obs|}) / (1 + n_null).

    The +1 keeps p off zero so BH-FDR at α=0.01 is not passed by an empty tail.
    '''
    if not np.isfinite(obs):
        return np.nan
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    if null.size == 0:
        return np.nan
    return float((1.0 + np.sum(np.abs(null) >= abs(float(obs)))) / (1.0 + null.size))


def _crf_side_cells(cond, contrasts, reg_mask):
    '''Per stim side, contrast cells that have both prior groups.

    Each cell stores the neuron-averaged spike count per trial (``r``) and the
    true concordant mask. Group sizes are invariant under a label shuffle, so
    the same cells enter the true slope and every null draw.
    '''
    sides = []
    for side in ('L', 'R'):
        cells = []
        for c in contrasts:
            block = cond.get((side, c))
            if block is None:
                continue
            conc = np.asarray(block['conc'], dtype=bool)
            n_c = int(conc.sum())
            n_d = int(conc.size - n_c)
            if n_c == 0 or n_d == 0:
                continue
            r = np.asarray(block['R'][:, reg_mask], dtype=float).mean(axis=1)
            if r.shape != conc.shape or not np.all(np.isfinite(r)):
                continue
            cells.append({'c': float(c), 'r': r, 'conc': conc, 'n_c': n_c})
        if len(cells) >= 2:
            sides.append(cells)
    return sides


def _crf_true_slopes(sides):
    '''Side-averaged concordant slope, discordant slope, and their difference.'''
    scs, sds, mods = [], [], []
    for cells in sides:
        xs = [cell['c'] for cell in cells]
        rc = [float(cell['r'][cell['conc']].mean()) for cell in cells]
        rd = [float(cell['r'][~cell['conc']].mean()) for cell in cells]
        sc = _ols_slope(xs, rc)
        sd = _ols_slope(xs, rd)
        if not np.isfinite(sc) or not np.isfinite(sd):
            continue
        scs.append(sc)
        sds.append(sd)
        mods.append(sc - sd)
    if not mods:
        return np.nan, np.nan, np.nan
    return float(np.mean(scs)), float(np.mean(sds)), float(np.mean(mods))


def _crf_null_slope_mods(sides, nrand, rng):
    '''Null distribution of the side-averaged slope difference.

    Within each (side, contrast) cell, concordant labels are a random subset
    of the true concordant count (a label shuffle). Spike counts stay put.
    '''
    nrand = int(nrand)
    if nrand < 1 or not sides:
        return np.full(max(nrand, 0), np.nan)
    side_mods = []
    for cells in sides:
        xs = np.array([cell['c'] for cell in cells], dtype=float)
        mc = np.empty((nrand, len(cells)))
        md = np.empty((nrand, len(cells)))
        for j, cell in enumerate(cells):
            r = cell['r']
            n_c = int(cell['n_c'])
            n = int(r.size)
            n_d = n - n_c
            noise = rng.random((nrand, n))
            idx = np.argpartition(noise, n_c - 1, axis=1)[:, :n_c]
            gathered = r[idx]
            mc[:, j] = gathered.mean(axis=1)
            md[:, j] = (float(r.sum()) - gathered.sum(axis=1)) / n_d
        side_mods.append(_ols_slope_rows(xs, mc) - _ols_slope_rows(xs, md))
    return np.mean(np.stack(side_mods, axis=0), axis=0)


def _crf_nominal_side_mask(contrast_l, contrast_r, side, contrast):
    '''Trials whose only finite contrast column is ``side`` at ``contrast``.

    A trial with both contrast columns finite is on neither side, so a 0% trial
    coded in both columns is not used twice with opposite concordant labels.
    '''
    if side == 'L':
        cvals, other = contrast_l, contrast_r
    elif side == 'R':
        cvals, other = contrast_r, contrast_l
    else:
        raise ValueError(f'side must be L or R, got {side!r}')
    cvals = np.asarray(cvals, dtype=float)
    other = np.asarray(other, dtype=float)
    nominal = np.isfinite(cvals) & ~np.isfinite(other)
    return nominal & np.isclose(cvals, float(contrast))


def _crf_curves(cond, contrasts, reg_mask):
    '''Side-averaged region-mean rate at each contrast, for each prior group.'''
    out = {'conc': [], 'disc': []}
    for which, dest in (('conc', out['conc']), ('disc', out['disc'])):
        for c in contrasts:
            vals = []
            for side in ('L', 'R'):
                block = cond.get((side, c))
                if block is None:
                    continue
                conc = np.asarray(block['conc'], dtype=bool)
                m = conc if which == 'conc' else ~conc
                if m.sum() == 0:
                    continue
                R = np.asarray(block['R'][:, reg_mask], dtype=float)
                vals.append(float(R[m].mean()))
            dest.append(float(np.mean(vals)) if vals else np.nan)
    return out['conc'], out['disc']


def get_crf_slope(pid, cached=None, mapping='Beryl', window=(0.0, 0.15),
                  contrasts=CONTRASTS, nrand=1000, min_reg=min_reg):
    '''
    Contrast-response slope per region, split by true-block prior.

    For each stimulus side and |contrast|, take the spike count in one bin
    covering ``window`` (default 0–150 ms from stimOn) and average neurons in
    the region. Concordant = true block favors that stimulus side
    (``probabilityLeft`` 0.8 on the left, 0.2 on the right). 0.5-blocks are
    dropped. 0% contrast is included on its nominal side (the column that is
    0; the other column is NaN).

    Gain statistic = OLS slope(response vs raw contrast | concordant)
    minus the discordant slope, averaged over sides that have ≥2 contrasts
    with both prior groups. Linear in contrast, not log.

    Null: shuffle concordant labels inside each (side, contrast) cell.
    ``p_slope_mod`` = (1 + #{|null| ≥ |obs|}) / (1 + nrand).
    ``null_slope_mod`` is saved so insertions can be combined without
    averaging p-values.
    '''
    satur = 'saturation_stim_plus04'
    eid = None
    probe = None
    if cached is not None:
        spikes = cached['spikes']
        clusters = cached['clusters']
        trials = cached['trials'][satur].copy()
        eid = cached.get('eid')
        probe = cached.get('probe')
    if eid is None:
        eid, probe = one.pid2eid(pid)
    if cached is None:
        spikes, clusters = load_good_units(one, pid)
        trials, mask = load_trials_for_saturation(one, eid, satur)
        trials = trials[mask]

    pl_all = trials['probabilityLeft'].to_numpy(dtype=float)
    stim_ok = np.isfinite(trials['stimOn_times'].to_numpy(dtype=float))
    keep = stim_ok & np.isfinite(pl_all) & ~np.isclose(pl_all, 0.5)
    trials = trials.iloc[np.flatnonzero(keep)].reset_index(drop=True)

    acs = np.array(br.id2acronym(clusters['atlas_id'], mapping=mapping))
    good = ~np.bitwise_or.reduce([acs == r for r in ['void', 'root']])
    acs = acs[good]

    contrasts = sorted(set(float(c) for c in contrasts))
    pre_t = float(window[0])
    post_t = float(window[1])
    bin_size = post_t - pre_t
    if pre_t != 0.0 or bin_size <= 0:
        raise ValueError(
            f'CRF window must be a single bin starting at stimOn, got {window}')

    # One nominal side per trial: the contrast column that is finite.
    # A trial with both columns finite would be double-counted (and, at 0%,
    # labeled concordant on one side and discordant on the other).
    contrast_l = trials['contrastLeft'].to_numpy(dtype=float)
    contrast_r = trials['contrastRight'].to_numpy(dtype=float)
    stim_on = trials['stimOn_times'].to_numpy(dtype=float)
    pl = trials['probabilityLeft'].to_numpy(dtype=float)
    cond = {}
    for side in ('L', 'R'):
        conc_pleft = 0.8 if side == 'L' else 0.2
        for c in contrasts:
            sel = _crf_nominal_side_mask(contrast_l, contrast_r, side, c)
            if int(sel.sum()) == 0:
                continue
            ev = np.asarray(stim_on[sel], dtype=float)
            bi, _ = bin_spikes2D(
                spikes['times'],
                clusters['cluster_id'][spikes['clusters']],
                clusters['cluster_id'],
                ev, pre_t, post_t, bin_size)
            if bi.ndim != 3 or bi.shape[0] != ev.shape[0] or bi.shape[2] != 1:
                raise RuntimeError(
                    f'CRF bin for {side} c={c} has shape {getattr(bi, "shape", None)}; '
                    f'expected (n_trials, n_clusters, 1)')
            cond[(side, c)] = {
                'R': np.asarray(bi[:, :, 0][:, good], dtype=float),
                'conc': np.isclose(pl[sel], conc_pleft),
            }

    import hashlib
    seed_key = f'{pid}|{eid}|{probe}|crf|{nrand}|{pre_t}|{post_t}|{contrasts}'
    seed = int(hashlib.md5(seed_key.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    regs = Counter(acs)
    D = {}
    for reg, n in regs.items():
        if n < min_reg:
            continue
        rm = (acs == reg)
        sides = _crf_side_cells(cond, contrasts, rm)
        slope_conc, slope_disc, true_mod = _crf_true_slopes(sides)
        if not np.isfinite(true_mod):
            continue
        null = _crf_null_slope_mods(sides, nrand, rng)
        crf_c, crf_d = _crf_curves(cond, contrasts, rm)
        D[reg] = {
            'nclus': int(n),
            'contrasts': list(contrasts),
            'crf_conc': crf_c,
            'crf_disc': crf_d,
            'slope_conc': slope_conc,
            'slope_disc': slope_disc,
            'slope_mod': true_mod,
            'p_slope_mod': _two_sided_perm_p(true_mod, null),
            'null_slope_mod': np.asarray(null, dtype=np.float32),
        }
    return {
        'pid': pid, 'eid': eid, 'probe': probe, 'D': D,
        'contrasts': list(contrasts), 'nrand': int(nrand),
        'window': [pre_t, post_t], 'prior': 'true_block',
    }


def get_all_crf_slope(eids_plus=None, control=True, mapping='Beryl',
                      nrand=1000, restart=True, use_cache=True,
                      window=(0.0, 0.15)):
    '''Driver: per-insertion CRF slope + prior-modulation test; save per insertion.

    ``restart=True`` skips insertions whose output file already exists.
    The insertion cache is always reused (``build_insertion_cache(restart=True)``);
    ``restart=False`` recomputes the CRF file without reloading spikes.
    '''
    del control  # retained so older call sites keep working
    if eids_plus is None:
        df = bwm_query(one)
        eids_plus = df[['eid', 'probe_name', 'pid']].values
    pth = Path(one.cache_dir, 'manifold', 'crf_slope')
    pth.mkdir(parents=True, exist_ok=True)
    Fs = []
    n_skip = 0
    n_ok = 0
    for k, (eid, probe, pid) in enumerate(eids_plus, 1):
        eid_probe = f'{eid}_{probe}'
        outp = Path(pth, f'{eid_probe}.npy')
        if restart and outp.exists():
            n_skip += 1
            continue
        t0 = time.perf_counter()
        try:
            cache = (
                build_insertion_cache(pid, restart=True, eid=eid, probe=probe)
                if use_cache else None)
            D_ = get_crf_slope(
                pid, cached=cache, mapping=mapping, nrand=nrand, window=window)
            np.save(outp, D_, allow_pickle=True)
            del cache
            gc.collect()
            n_ok += 1
            print(k, 'of', len(eids_plus), 'ok', round(time.perf_counter() - t0, 1), 'sec')
        except Exception as exc:
            Fs.append(pid)
            gc.collect()
            print(k, 'of', len(eids_plus), 'fail', pid, exc)
            import traceback
            traceback.print_exc()
    print(f'{len(Fs)} failures, {n_ok} ok, {n_skip} skipped (existing):', Fs)
    if Fs and n_ok == 0 and n_skip == 0:
        raise RuntimeError(
            f'all {len(Fs)} insertions failed; no crf_slope files written')


def crf_slope_stacked(min_reg=min_reg, alpha_sig=0.05):
    '''
    Pool CRF slope modulation across insertions per region.

    The region statistic is the mean of per-insertion ``slope_mod``.
    Its null is the mean of the saved per-insertion null draws (same draw
    index; draws are independent across insertions). Region p is two-sided
    with the +1 correction. BH-FDR across regions is written beside the npy.

    Averaging per-insertion p-values is not the region test.
    '''
    pth = Path(one.cache_dir, 'manifold', 'crf_slope')
    files = sorted(f for f in os.listdir(pth) if f.endswith('.npy'))
    agg = {}
    n_missing_null = 0
    for f in files:
        try:
            D_ = np.load(Path(pth, f), allow_pickle=True).item()
        except Exception as exc:
            print('crf_slope_stacked skip', f, exc)
            continue
        if not isinstance(D_, dict) or not isinstance(D_.get('D'), dict):
            print('crf_slope_stacked skip', f, 'missing D')
            continue
        contrasts = D_.get('contrasts')
        for reg, r in D_['D'].items():
            a = agg.setdefault(reg, {
                'slope_mod': [], 'p': [], 'nclus': [],
                'crf_conc': [], 'crf_disc': [], 'nulls': [],
                'contrasts': contrasts,
            })
            a['slope_mod'].append(r['slope_mod'])
            a['p'].append(r['p_slope_mod'])
            a['nclus'].append(r['nclus'])
            a['crf_conc'].append(r['crf_conc'])
            a['crf_disc'].append(r['crf_disc'])
            null = r.get('null_slope_mod')
            if null is None:
                n_missing_null += 1
            else:
                a['nulls'].append(np.asarray(null, dtype=float))
    res = {}
    for reg, a in agg.items():
        if np.nansum(a['nclus']) < min_reg or len(a['slope_mod']) == 0:
            continue
        obs = float(np.nanmean(a['slope_mod']))
        p_region = np.nan
        n_draws = 0
        if a['nulls'] and len(a['nulls']) == len(a['slope_mod']):
            n_draws = min(int(v.size) for v in a['nulls'])
            if n_draws > 0:
                stacked = np.vstack([v[:n_draws] for v in a['nulls']])
                p_region = _two_sided_perm_p(obs, np.nanmean(stacked, axis=0))
        p_ins = np.asarray(a['p'], dtype=float)
        res[reg] = {
            'n_insertions': len(a['slope_mod']),
            'nclus_total': int(np.nansum(a['nclus'])),
            'slope_mod_mean': obs,
            'p_region': p_region,
            'n_null': int(n_draws),
            'frac_sig': float(np.nanmean(p_ins < alpha_sig)),
            'crf_conc_mean': np.nanmean(np.array(a['crf_conc'], dtype=float), axis=0).tolist(),
            'crf_disc_mean': np.nanmean(np.array(a['crf_disc'], dtype=float), axis=0).tolist(),
            'contrasts': a['contrasts'],
        }
    if n_missing_null:
        print(f'crf_slope_stacked: {n_missing_null} region-rows had no null draws')

    regs = list(res)
    pvals = np.array([res[reg]['p_region'] for reg in regs], dtype=float)
    from statsmodels.stats.multitest import multipletests
    for alpha, key in ((0.05, 'p_fdr_0.05'), (0.01, 'p_fdr_0.01')):
        adj = np.full(len(regs), np.nan)
        ok = np.isfinite(pvals)
        if int(ok.sum()) > 0:
            _, padj, _, _ = multipletests(pvals[ok], alpha=alpha, method='fdr_bh')
            adj[ok] = padj
        for reg, p_adj in zip(regs, adj):
            res[reg][key] = float(p_adj) if np.isfinite(p_adj) else np.nan

    outp = Path(one.cache_dir, 'manifold', 'res', 'crf_slope_stacked.npy')
    outp.parent.mkdir(parents=True, exist_ok=True)
    np.save(outp, res, allow_pickle=True)
    csvp = outp.with_name('crf_slope_by_region.csv')
    import csv
    with csvp.open('w', newline='') as fh:
        fields = [
            'region', 'n_insertions', 'nclus_total', 'slope_mod_mean',
            'p_region', 'p_fdr_0.05', 'p_fdr_0.01', 'frac_sig', 'n_null',
        ]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for reg in sorted(res, key=lambda g: (not np.isfinite(res[g]['p_region']),
                                               res[g]['p_region'])):
            row = {k: res[reg].get(k, '') for k in fields if k != 'region'}
            row['region'] = reg
            writer.writerow(row)
    n05 = sum(np.isfinite(res[g]['p_fdr_0.05']) and res[g]['p_fdr_0.05'] <= 0.05
              for g in res)
    n01 = sum(np.isfinite(res[g]['p_fdr_0.01']) and res[g]['p_fdr_0.01'] <= 0.01
              for g in res)
    print(f'crf_slope_stacked: {len(res)} regions -> {outp}')
    print(f'FDR 0.05: {n05} regions; FDR 0.01: {n01} regions -> {csvp}')
    return res


def _ols_r2_multi(X, Y):
    '''Vectorized OLS R² for shared design ``X`` (n×p) and responses ``Y`` (n×m).'''
    n = X.shape[0]
    if n < X.shape[1] + 1:
        return np.full(Y.shape[1], np.nan)
    beta, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    ss_res = np.sum(resid * resid, axis=0)
    y_c = Y - Y.mean(axis=0, keepdims=True)
    ss_tot = np.sum(y_c * y_c, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        r2 = 1.0 - ss_res / ss_tot
    r2 = np.where(ss_tot > 1e-12, r2, np.nan)
    return r2


def _signed_contrast(trials):
    '''Signed stimulus contrast: +c for left, −c for right.'''
    cl = trials['contrastLeft'].to_numpy(dtype=float)
    cr = trials['contrastRight'].to_numpy(dtype=float)
    return np.nan_to_num(cl, nan=0.0) - np.nan_to_num(cr, nan=0.0)


def _prior_shuffle_perms(stim, nrand, rng, mode='contrast'):
    '''Permutation indices that reassign ``prior`` across trials.

    ``mode='contrast'`` (default): shuffle within |stim| bins so the prior
    marginal at each contrast level is preserved (manifold-style stratification).
    ``mode='global'``: unrestricted within-insertion shuffle.
    '''
    n_trials = int(len(stim))
    idx = np.arange(n_trials)
    perms = np.empty((int(nrand), n_trials), dtype=np.int64)
    mode = str(mode).lower()
    if mode == 'global':
        for i in range(int(nrand)):
            perms[i] = rng.permutation(idx)
        return perms
    if mode not in ('contrast', 'contrast_matched', 'stratified'):
        raise ValueError(
            f"null mode must be 'contrast' or 'global', got {mode!r}")
    abs_c = np.round(np.abs(np.asarray(stim, dtype=float)), decimals=5)
    groups = [np.flatnonzero(abs_c == c) for c in np.unique(abs_c)]
    for i in range(int(nrand)):
        perm = idx.copy()
        for g in groups:
            if g.size > 1:
                perm[g] = rng.permutation(g)
        perms[i] = perm
    return perms


def _perm_pvalue(obs, nulls):
    '''Exact-style one-sided p: (1 + #null ≥ obs) / (1 + n_null).'''
    obs = np.asarray(obs, dtype=float)
    nulls = np.asarray(nulls, dtype=float)
    if nulls.ndim != 2:
        raise ValueError('nulls must be (nrand, n_neurons)')
    n_null = nulls.shape[0]
    if n_null == 0:
        return np.full(obs.shape, np.nan)
    ge = np.sum(nulls >= obs[np.newaxis, :], axis=0)
    return (1.0 + ge) / (1.0 + n_null)


def _region_mean_null_p(obs_mean, null_parts):
    '''Region p for observed mean R² vs null means over neurons.

    ``null_parts``: list of (nrand_i, n_local) arrays. Truncates to the
    common ``min(nrand_i)`` so mixed-length caches do not crash finalize.
    Returns dict with p, null mean-of-means, n_draws, n_neurons_null — or
    None if unusable.
    '''
    if not null_parts:
        return None
    n_draws = min(int(a.shape[0]) for a in null_parts)
    if n_draws < 1:
        return None
    cols = [np.asarray(a[:n_draws], dtype=float) for a in null_parts]
    if any(c.ndim != 2 or c.shape[1] < 1 for c in cols):
        return None
    stacked = np.concatenate(cols, axis=1)
    null_means = np.nanmean(stacked, axis=1)
    obs = float(obs_mean)
    return {
        'p': float((1.0 + np.sum(null_means >= obs)) / (1.0 + n_draws)),
        'null_mean': float(np.nanmean(null_means)),
        'n_draws': int(n_draws),
        'n_neurons_null': int(stacked.shape[1]),
    }


def get_var_partition(pid, cached=None, mapping='Beryl',
                      window=(0.0, SHORT_DURINGSTIM_WINDOW_S),
                      regions=None, min_trials=30, prior_type='act',
                      act_alpha=None, nrand=0, null_mode='contrast',
                      null_seed=None):
    '''
    Per-neuron OLS variance partition in the early duringstim window
    (default 0–80 ms post-stimOn, ``SHORT_DURINGSTIM_WINDOW_S``).

    Model: y ~ 1 + stim + choice + prior + stim×prior, where
      stim  = signed contrast (+left / −right),
      choice = ±1,
      prior  = action-kernel prior − 0.5 (default ``prior_type='act'``),
               via ``action_kernel_priors`` (same as act SC splits).

    Unique main-effect R² are Type-II relative to the additive model
    (stim+choice+prior); interaction ΔR² = R²(full) − R²(additive).

    Neuron-level null (``nrand`` > 0): keep y, stim, choice fixed; shuffle
    ``prior`` across trials within the insertion (default contrast-stratified
    by |stim|). Refit full vs additive under each draw. Per-neuron p-values:
      p = (1 + #{null ≥ obs}) / (1 + nrand)
    for ``R²_stim×prior`` and unique prior.

    ``regions``: optional set/list of Beryl acronyms to keep; if None, all
    non-void/root regions with ≥1 neuron are fit.

    Returns dict with per-neuron arrays under key ``neurons`` plus metadata.
    '''
    satur = 'saturation_stim_plus04'
    eid = None
    probe = None
    if cached is not None:
        spikes = cached['spikes']
        clusters = cached['clusters']
        trials = cached['trials'][satur].copy()
        eid = cached.get('eid')
        probe = cached.get('probe')
    if eid is None:
        eid, probe = one.pid2eid(pid)
    if cached is None:
        spikes, clusters = load_good_units(one, pid)
        trials, mask = load_trials_for_saturation(one, eid, satur)
        trials = trials[mask]

    # Keep full trial order (incl. true-block 0.5) so the action kernel matches
    # act SC splits; drop only invalid choices.
    choice = trials['choice'].to_numpy(dtype=float)
    valid = np.isin(choice, [-1.0, 1.0])
    trials = trials.loc[valid].reset_index(drop=True)
    choice = trials['choice'].to_numpy(dtype=float)

    if len(trials) < min_trials:
        raise InsufficientTrials(
            f'pid {pid}: only {len(trials)} trials (need ≥{min_trials})')

    prior_type = str(prior_type).lower()
    if prior_type == 'act':
        # Same transform as get_d_vars for '*_act' splits.
        a = float(alpha if act_alpha is None else act_alpha)
        trials = trials.copy()
        trials['true_priors'] = trials['probabilityLeft']
        act_cont, act_bin = action_kernel_priors(a, list(choice))
        trials['act_priors'] = act_cont
        trials['probabilityLeft'] = act_bin
        # Continuous EMA for encoding (graded action-kernel belief).
        prior = np.asarray(act_cont, dtype=float) - 0.5
    elif prior_type in ('block', 'true'):
        trials = trials[trials['probabilityLeft'] != 0.5].reset_index(drop=True)
        choice = trials['choice'].to_numpy(dtype=float)
        if len(trials) < min_trials:
            raise InsufficientTrials(
                f'pid {pid}: only {len(trials)} block-biased trials '
                f'(need ≥{min_trials})')
        prior = trials['probabilityLeft'].to_numpy(dtype=float) - 0.5
    else:
        raise ValueError(
            f"prior_type must be 'act' or 'block', got {prior_type!r}")

    stim = _signed_contrast(trials)
    choice = trials['choice'].to_numpy(dtype=float)
    inter = stim * prior
    ones = np.ones(len(trials), dtype=float)

    X_full = np.column_stack([ones, stim, choice, prior, inter])
    X_add = np.column_stack([ones, stim, choice, prior])
    X_no_stim = np.column_stack([ones, choice, prior])
    X_no_choice = np.column_stack([ones, stim, prior])
    X_no_prior = np.column_stack([ones, stim, choice])

    acs = np.array(br.id2acronym(clusters['atlas_id'], mapping=mapping))
    good = ~np.bitwise_or.reduce([acs == r for r in ['void', 'root']])
    acs = acs[good]
    cluster_ids_good = np.asarray(clusters['cluster_id'])[good]
    if regions is not None:
        region_set = set(regions)
        keep_reg = np.array([a in region_set for a in acs], dtype=bool)
    else:
        keep_reg = np.ones(len(acs), dtype=bool)
    if keep_reg.sum() == 0:
        return {
            'pid': pid, 'eid': eid, 'probe': probe,
            'n_trials': int(len(trials)), 'neurons': {},
            'skipped': 'no_target_regions',
            'prior_type': prior_type,
            'nrand': int(nrand),
            'null_mode': str(null_mode),
        }

    acs_fit = acs[keep_reg]
    cluster_ids = cluster_ids_good[keep_reg]

    pre_t = 0.0
    post_t = float(window[1] - window[0])
    stim_on = trials['stimOn_times'].to_numpy(dtype=float)
    # Bin all clusters then slice to targets (same pattern as get_crf_slope /
    # get_d_vars). Passing a subset of cluster_ids into bin_spikes2D causes
    # shape-mismatch failures on some insertions.
    bi, _ = bin_spikes2D(
        spikes['times'],
        clusters['cluster_id'][spikes['clusters']],
        clusters['cluster_id'],
        stim_on, pre_t, post_t, post_t)
    R = (bi[:, :, 0][:, good][:, keep_reg] / post_t).astype(float)

    r2_full = _ols_r2_multi(X_full, R)
    r2_add = _ols_r2_multi(X_add, R)
    r2_no_stim = _ols_r2_multi(X_no_stim, R)
    r2_no_choice = _ols_r2_multi(X_no_choice, R)
    r2_no_prior = _ols_r2_multi(X_no_prior, R)

    r2_unique_stim = r2_add - r2_no_stim
    r2_unique_choice = r2_add - r2_no_choice
    r2_unique_prior = r2_add - r2_no_prior
    r2_stim_x_prior = r2_full - r2_add

    beta_full, _, _, _ = np.linalg.lstsq(X_full, R, rcond=None)
    # beta rows: intercept, stim, choice, prior, stim×prior

    neurons = {
        'cluster_id': cluster_ids,
        'region': acs_fit,
        'r2_full': r2_full,
        'r2_additive': r2_add,
        'r2_unique_stim': r2_unique_stim,
        'r2_unique_choice': r2_unique_choice,
        'r2_unique_prior': r2_unique_prior,
        'r2_stim_x_prior': r2_stim_x_prior,
        'beta_stim': beta_full[1],
        'beta_choice': beta_full[2],
        'beta_prior': beta_full[3],
        'beta_stim_x_prior': beta_full[4],
    }

    nrand = int(nrand)
    null_mode = str(null_mode).lower()
    if nrand > 0:
        if null_seed is None:
            # Stable per-insertion seed (reproducible across reruns).
            import hashlib
            seed_key = f'{pid}|{eid}|{probe}|{null_mode}|{nrand}'
            null_seed = int(
                hashlib.md5(seed_key.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(int(null_seed))
        perms = _prior_shuffle_perms(stim, nrand, rng, mode=null_mode)
        null_sxp = np.empty((nrand, R.shape[1]), dtype=float)
        null_prior = np.empty((nrand, R.shape[1]), dtype=float)
        for i in range(nrand):
            prior_n = prior[perms[i]]
            inter_n = stim * prior_n
            X_full_n = np.column_stack(
                [ones, stim, choice, prior_n, inter_n])
            X_add_n = np.column_stack([ones, stim, choice, prior_n])
            r2_full_n = _ols_r2_multi(X_full_n, R)
            r2_add_n = _ols_r2_multi(X_add_n, R)
            null_sxp[i] = r2_full_n - r2_add_n
            # X_no_prior is invariant under prior shuffle.
            null_prior[i] = r2_add_n - r2_no_prior
        neurons['p_stim_x_prior'] = _perm_pvalue(r2_stim_x_prior, null_sxp)
        neurons['p_unique_prior'] = _perm_pvalue(r2_unique_prior, null_prior)
        neurons['r2_stim_x_prior_null_mean'] = np.nanmean(null_sxp, axis=0)
        neurons['r2_unique_prior_null_mean'] = np.nanmean(null_prior, axis=0)
        # Full null draws (float32): needed to build region-level mean-R² nulls.
        neurons['r2_stim_x_prior_null'] = null_sxp.astype(np.float32, copy=False)
        neurons['r2_unique_prior_null'] = null_prior.astype(np.float32, copy=False)

    return {
        'pid': pid,
        'eid': eid,
        'probe': probe,
        'n_trials': int(len(trials)),
        'window': list(window),
        'n_neurons': int(R.shape[1]),
        'prior_type': prior_type,
        'nrand': nrand,
        'null_mode': null_mode if nrand > 0 else None,
        'null_seed': int(null_seed) if nrand > 0 else None,
        'neurons': neurons,
    }


def get_all_var_partition(eids_plus=None, regions=None, mapping='Beryl',
                          window=(0.0, SHORT_DURINGSTIM_WINDOW_S),
                          restart=True, use_cache=True,
                          min_trials=30, prior_type='act',
                          nrand=0, null_mode='contrast', null_seed=None):
    '''Driver: per-insertion variance partition (default early 0–80 ms,
    action-kernel prior); save under manifold/var_partition.

    ``nrand`` > 0 enables neuron-level prior-shuffle nulls (see
    ``get_var_partition``).
    '''
    if eids_plus is None:
        df = bwm_query(one)
        eids_plus = df[['eid', 'probe_name', 'pid']].values
    pth = Path(one.cache_dir, 'manifold', 'var_partition')
    pth.mkdir(parents=True, exist_ok=True)
    Fs = []
    nrand = int(nrand)
    null_mode = str(null_mode).lower()
    for k, (eid, probe, pid) in enumerate(eids_plus, 1):
        eid_probe = f'{eid}_{probe}'
        outp = Path(pth, f'{eid_probe}.npy')
        if restart and outp.exists():
            # Re-run if cached file lacks the requested null settings.
            try:
                prev = np.load(outp, allow_pickle=True).item()
                prev_nrand = int(prev.get('nrand') or 0)
                prev_mode = prev.get('null_mode')
                need_null = nrand > 0
                neu_prev = prev.get('neurons') or {}
                null_arr = neu_prev.get('r2_stim_x_prior_null')
                null_ok = False
                if need_null and null_arr is not None:
                    try:
                        a = np.asarray(null_arr)
                        null_ok = (
                            a.ndim == 2
                            and a.shape[0] >= nrand
                            and a.shape[1] == len(neu_prev.get('region', []))
                        )
                    except Exception:
                        null_ok = False
                have_null = (
                    prev_nrand >= nrand
                    and (prev_mode == null_mode if need_null else True)
                    and (not need_null or (
                        'p_stim_x_prior' in neu_prev and null_ok))
                )
                if have_null or (nrand == 0 and prev_nrand == 0):
                    continue
                print(k, 'of', len(eids_plus), 're-run (null mismatch)',
                      eid_probe, f'have nrand={prev_nrand}/{prev_mode}',
                      f'want {nrand}/{null_mode}')
            except Exception as exc:
                print(k, 'of', len(eids_plus), 're-run (bad cache)',
                      eid_probe, exc)
        t0 = time.perf_counter()
        try:
            cache = None
            if use_cache:
                cpath = Path(one.cache_dir, 'manifold', 'insertion_cache',
                             f'{eid_probe}.npy')
                # Always reuse an existing insertion cache (avoids pid2eid offline).
                if cpath.exists():
                    cache = np.load(cpath, allow_pickle=True).item()
                else:
                    cache = build_insertion_cache(pid, restart=False,
                                                  eid=eid, probe=probe)
            # Skip early if cache has no overlap with target regions.
            if cache is not None and regions is not None:
                acs = np.array(br.id2acronym(cache['clusters']['atlas_id'],
                                             mapping=mapping))
                if not any(a in set(regions) for a in acs):
                    print(k, 'of', len(eids_plus), 'skip (no target regions)',
                          eid_probe)
                    continue
            D_ = get_var_partition(
                pid, cached=cache, mapping=mapping, window=window,
                regions=regions, min_trials=min_trials, prior_type=prior_type,
                nrand=nrand, null_mode=null_mode, null_seed=null_seed)
            if D_.get('skipped') or not D_.get('neurons'):
                print(k, 'of', len(eids_plus), 'skip (empty)',
                      eid_probe, D_.get('skipped', ''))
                del cache
                gc.collect()
                continue
            np.save(outp, D_, allow_pickle=True)
            del cache
            gc.collect()
            print(k, 'of', len(eids_plus), 'ok',
                  D_.get('n_neurons', 0), 'neu',
                  f"nrand={D_.get('nrand', 0)}",
                  round(time.perf_counter() - t0, 1), 'sec')
        except InsufficientTrials as exc:
            Fs.append(pid)
            gc.collect()
            print(k, 'of', len(eids_plus), 'skip', pid, exc)
        except Exception as exc:
            Fs.append(pid)
            gc.collect()
            print(k, 'of', len(eids_plus), 'fail', pid, exc)
    print(f'{len(Fs)} failures/skips:', Fs)
    return Fs


def var_partition_stacked(regtype_csv=None, regtypes=(0.0, 0.5, 1.0),
                          min_neurons=5, alpha_sig=0.05, mixed_only=False):
    '''
    Pool per-neuron variance-partition stats across insertions by region.

    If ``regtype_csv`` is given (from export_stimchoice_regtypes), join
    ``sc_duringstim_regtype`` / ``mixed_stim_choice`` and optionally restrict.

    When per-neuron ``p_stim_x_prior`` / ``p_unique_prior`` are present,
    also report mean p and fraction significant at ``alpha_sig``.

    When per-draw null arrays ``r2_*_null`` are present, also report
    **region-level** p-values: observed mean R² vs the null distribution of
    mean R² (average over neurons in the region on each prior-shuffle draw;
    draws aligned across insertions as an independent product null).
    BH-FDR across regions is applied to those region p-values
    (``p_region_*_c``, same convention as trajectory ``p_mean_c``).

    Writes manifold/res/var_partition_stacked.npy and meta CSV under cache.
    '''
    from collections import defaultdict

    pth = Path(one.cache_dir, 'manifold', 'var_partition')
    if not pth.exists():
        raise FileNotFoundError(pth)
    files = [f for f in os.listdir(pth) if f.endswith('.npy')]
    rows = []
    # reg -> list of (nrand, n_local) null arrays (product null across insertions)
    null_sxp_parts = defaultdict(list)
    null_prior_parts = defaultdict(list)
    n_files_with_draws = 0
    for f in files:
        D_ = np.load(Path(pth, f), allow_pickle=True).item()
        neu = D_.get('neurons') or {}
        if not neu or 'region' not in neu:
            continue
        regs = np.asarray(neu['region'])
        has_p_sxp = 'p_stim_x_prior' in neu
        has_p_prior = 'p_unique_prior' in neu
        has_draws_sxp = 'r2_stim_x_prior_null' in neu
        has_draws_prior = 'r2_unique_prior_null' in neu
        if has_draws_sxp:
            n_files_with_draws += 1
            null_sxp = np.asarray(neu['r2_stim_x_prior_null'], dtype=float)
            if null_sxp.ndim != 2 or null_sxp.shape[1] != len(regs):
                print(f'var_partition_stacked: bad sxp null shape in {f}: '
                      f'{getattr(null_sxp, "shape", None)} vs n={len(regs)}')
            else:
                for reg in np.unique(regs):
                    m = regs == reg
                    if np.any(m):
                        null_sxp_parts[str(reg)].append(null_sxp[:, m])
        if has_draws_prior:
            null_pr = np.asarray(neu['r2_unique_prior_null'], dtype=float)
            if null_pr.ndim != 2 or null_pr.shape[1] != len(regs):
                print(f'var_partition_stacked: bad prior null shape in {f}: '
                      f'{getattr(null_pr, "shape", None)} vs n={len(regs)}')
            else:
                for reg in np.unique(regs):
                    m = regs == reg
                    if np.any(m):
                        null_prior_parts[str(reg)].append(null_pr[:, m])
        for i in range(len(regs)):
            row = {
                'eid': D_.get('eid'),
                'probe': D_.get('probe'),
                'pid': D_.get('pid'),
                'cluster_id': int(neu['cluster_id'][i]),
                'region': regs[i],
                'r2_full': float(neu['r2_full'][i]),
                'r2_additive': float(neu['r2_additive'][i]),
                'r2_unique_stim': float(neu['r2_unique_stim'][i]),
                'r2_unique_choice': float(neu['r2_unique_choice'][i]),
                'r2_unique_prior': float(neu['r2_unique_prior'][i]),
                'r2_stim_x_prior': float(neu['r2_stim_x_prior'][i]),
                'beta_stim': float(neu['beta_stim'][i]),
                'beta_choice': float(neu['beta_choice'][i]),
                'beta_prior': float(neu['beta_prior'][i]),
                'beta_stim_x_prior': float(neu['beta_stim_x_prior'][i]),
                'n_trials': D_.get('n_trials'),
                'nrand': D_.get('nrand'),
                'null_mode': D_.get('null_mode'),
            }
            if has_p_sxp:
                row['p_stim_x_prior'] = float(neu['p_stim_x_prior'][i])
            if has_p_prior:
                row['p_unique_prior'] = float(neu['p_unique_prior'][i])
            rows.append(row)
    if not rows:
        print('var_partition_stacked: no neurons found')
        return {}
    df = pd.DataFrame(rows)

    regtype_col = None
    if regtype_csv is not None:
        rt = pd.read_csv(regtype_csv)
        keep_cols = ['region', 'sc_duringstim_regtype', 'sc_duringchoice_regtype']
        for c in ('mixed_stim_choice', 'has_stim', 'has_choice',
                  'stim_processor', 'stim_processor_loose',
                  'sigma_stim_s', 'sigma_stim_s_prime'):
            if c in rt.columns:
                keep_cols.append(c)
        rt = rt[keep_cols].drop_duplicates('region')
        df = df.merge(rt, on='region', how='left')
        regtype_col = 'sc_duringstim_regtype'
        if mixed_only and 'mixed_stim_choice' in df.columns:
            mixed = df['mixed_stim_choice']
            if mixed.dtype == object:
                mixed = mixed.astype(str).str.lower().isin(('true', '1', '1.0'))
            else:
                mixed = mixed.fillna(False).astype(bool)
            df = df[mixed]
        elif regtypes is not None:
            allowed = set(float(x) for x in regtypes)
            df = df[df[regtype_col].isin(allowed)]

    alpha_sig = 0.05 if alpha_sig is None else float(alpha_sig)
    if n_files_with_draws:
        print(f'var_partition_stacked: region mean-null draws from '
              f'{n_files_with_draws}/{len(files)} insertion files')
    else:
        print('var_partition_stacked: no per-draw null arrays — '
              'region-level p not computed (re-run with nrand>0 on updated code)')

    agg = {}
    for reg, g in df.groupby('region'):
        if len(g) < min_neurons:
            continue
        entry = {
            'n_neurons': int(len(g)),
            'n_insertions': int(g[['eid', 'probe']].drop_duplicates().shape[0]),
            'r2_full_mean': float(np.nanmean(g['r2_full'])),
            'r2_unique_stim_mean': float(np.nanmean(g['r2_unique_stim'])),
            'r2_unique_choice_mean': float(np.nanmean(g['r2_unique_choice'])),
            'r2_unique_prior_mean': float(np.nanmean(g['r2_unique_prior'])),
            'r2_stim_x_prior_mean': float(np.nanmean(g['r2_stim_x_prior'])),
            'r2_unique_stim_median': float(np.nanmedian(g['r2_unique_stim'])),
            'r2_unique_choice_median': float(np.nanmedian(g['r2_unique_choice'])),
            'r2_stim_x_prior_median': float(np.nanmedian(g['r2_stim_x_prior'])),
        }
        if 'p_stim_x_prior' in g.columns and g['p_stim_x_prior'].notna().any():
            p = g['p_stim_x_prior'].astype(float)
            entry['p_stim_x_prior_mean'] = float(np.nanmean(p))
            entry['frac_sig_stim_x_prior'] = float(np.nanmean(p < alpha_sig))
            entry['alpha_sig'] = alpha_sig
        if 'p_unique_prior' in g.columns and g['p_unique_prior'].notna().any():
            p = g['p_unique_prior'].astype(float)
            entry['p_unique_prior_mean'] = float(np.nanmean(p))
            entry['frac_sig_unique_prior'] = float(np.nanmean(p < alpha_sig))

        reg_key = str(reg)
        if reg_key in null_sxp_parts:
            rp = _region_mean_null_p(
                np.nanmean(g['r2_stim_x_prior']), null_sxp_parts[reg_key])
            if rp is not None:
                entry['p_region_stim_x_prior'] = rp['p']
                entry['r2_stim_x_prior_null_mean'] = rp['null_mean']
                entry['n_null_draws'] = rp['n_draws']
                entry['n_neurons_null'] = rp['n_neurons_null']
                if rp['n_neurons_null'] != entry['n_neurons']:
                    print(f'var_partition_stacked: {reg} sxp null neurons '
                          f'{rp["n_neurons_null"]} != obs {entry["n_neurons"]} '
                          f'(partial draw coverage)')
        if reg_key in null_prior_parts:
            rp = _region_mean_null_p(
                np.nanmean(g['r2_unique_prior']), null_prior_parts[reg_key])
            if rp is not None:
                entry['p_region_unique_prior'] = rp['p']
                entry['r2_unique_prior_null_mean'] = rp['null_mean']

        if regtype_col and regtype_col in g.columns:
            entry['sc_duringstim_regtype'] = float(g[regtype_col].iloc[0])
            if 'sc_duringchoice_regtype' in g.columns:
                entry['sc_duringchoice_regtype'] = float(
                    g['sc_duringchoice_regtype'].iloc[0])
        agg[reg] = entry

    # BH-FDR across regions (same as trajectory p_mean → p_mean_c).
    from statsmodels.stats.multitest import multipletests
    for pkey in ('p_region_stim_x_prior', 'p_region_unique_prior'):
        regs = [r for r in agg if pkey in agg[r]
                and np.isfinite(agg[r][pkey])]
        if len(regs) < 2:
            continue
        pvals = [float(agg[r][pkey]) for r in regs]
        _, p_c, _, _ = multipletests(pvals, alpha=alpha_sig, method='fdr_bh')
        for r, pc in zip(regs, p_c):
            agg[r][f'{pkey}_c'] = float(pc)
            agg[r][f'sig_{pkey}_c'] = bool(pc < alpha_sig)
        n_sig = int(np.sum(p_c < alpha_sig))
        print(f'var_partition_stacked: BH-FDR {pkey} '
              f'{n_sig}/{len(regs)} sig at α={alpha_sig}')

    outp = Path(one.cache_dir, 'manifold', 'res', 'var_partition_stacked.npy')
    outp.parent.mkdir(parents=True, exist_ok=True)
    np.save(outp, agg, allow_pickle=True)

    meta = Path(one.cache_dir, 'meta')
    meta.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([
        {'region': reg, **vals} for reg, vals in agg.items()
    ]).sort_values('region')
    csv_path = meta / 'var_partition_by_region.csv'
    summary.to_csv(csv_path, index=False)
    print(f'var_partition_stacked: {len(agg)} regions -> {outp}\n  CSV {csv_path}')
    return agg


def d_var_stacked(split, min_reg = min_reg, uperms_ = False):
                  
    time0 = time.perf_counter()

    '''
    average d_var_m via nanmean across insertions,
    remove regions with too few neurons (min_reg)
    compute maxes, latencies and p-values
  '''
    
    print(split)
    pth = Path(one.cache_dir, 'manifold', split) 
    ss = os.listdir(pth)  # get insertions
    
    acs = []
    acs1 = []
    ws = [] 
    regdv0 = {}
    regde0 = {}
    uperms = {}
    
    for s in ss:
        D_ = np.load(Path(pth, s), allow_pickle=True).flat[0]
        key = s.split('.')[0]
        if 'uperms' in D_:
            uperms[key] = D_['uperms']
        if uperms_:
            continue
        _accumulate_from_D(D_, regdv0, regde0, acs, acs1, ws, uperms, key)
    
    if uperms_:
        return uperms

    _finalize_pooled_split(split, acs, acs1, ws, regdv0, regde0, min_reg=min_reg, save=True)
           
    time1 = time.perf_counter()    
    print('total time:', time1 - time0, 'sec')



def curves_params_all(split, control=True, goodsession=None, bycontrast=True):

    if goodsession==1:
        get_all_d_vars_goodsession(split, control=control, bycontrast=bycontrast)
    elif goodsession==0:
        get_all_d_vars_badsession(split, control=control, bycontrast=bycontrast)
    else:
        get_all_d_vars(split, control=control, bycontrast=bycontrast)
        
    d_var_stacked(split)        

    
def get_average_peth():

    res = {}
    
    for split in align:
        r = {}
    
        pth = Path(one.cache_dir, 'manifold', split) 
        ss = os.listdir(pth)  # get insertions
        
        ws = [] 
        
        # group results across insertions
        for s in ss:
        
            D_ = np.load(Path(pth,s), 
                        allow_pickle=True).flat[0]
                           
            ws.append(D_['ws'])        
            

        ws = np.concatenate(ws, axis=1)
        ntr, ncells, nt = ws.shape

        r['m0'] = np.mean(ws[0], axis=0)
        r['m1'] = np.mean(ws[1], axis=0)
        r['ms'] = np.mean(ws[2:], axis=(0,1))

        r['v0'] = np.std(ws[0], axis=0)/(ncells**0.5)
        r['v1'] = np.std(ws[1], axis=0)/(ncells**0.5)
        r['vs'] = np.std(ws[2:], axis=(0,1))/(ncells**0.5)
        
        r['euc'] = np.mean((ws[0] - ws[1])**2, axis=0)**0.5
        r['nclus'] = ncells
        
        pca = PCA(n_components = 3)
        wsc = pca.fit_transform(np.concatenate(ws,axis=1).T).T        
        r['pcs'] = wsc


        res[split] = r

    np.save(Path(pth_res,'grand_averages.npy'), res,
                allow_pickle=True)
    
    
def d_var_stacked_single_session(eid, split, min_reg = 10):
    time0 = time.perf_counter()

    '''
    average d_var_m via nanmean across insertions in the same session/animal,
    remove regions with too few neurons (min_reg)
    compute maxes, latencies and p-values
    '''
    
    print(split)
    pth = Path(one.cache_dir, 'manifold', split) 
    ss = os.listdir(pth)  # get insertions
    

    # pool data for illustrative PCA
    acs = []
    ws = [] 
    regdv0 = {}
    regde0 = {}
    
    # group results across insertions
    for s in ss:
        if s.split('_')[0]==eid:
            D_ = np.load(Path(pth,s), allow_pickle=True).flat[0]
            acs.append(D_['acs'])
            ws.append(D_['ws'])        
        
            for reg in D_['D']:
                if reg not in regdv0:
                    regdv0[reg] = []
                regdv0[reg].append(np.array(D_['D'][reg]['d_vars'])/b_size)
                if reg not in regde0:
                    regde0[reg] = []            
                regde0[reg].append(np.array(D_['D'][reg]['d_eucs'])/b_size)

    acs = np.concatenate(acs)
    ws = np.concatenate(ws, axis=1)
    regs0 = Counter(acs)
    regs = {reg: regs0[reg] for reg in regs0 if regs0[reg] > min_reg}
        
    # nansum across insertions and take sqrt
    regdv = {reg: (np.nansum(regdv0[reg],axis=0)/regs[reg])**0.5 
                  for reg in regs }         
    regde = {reg: (np.nansum(regde0[reg],axis=0)/regs[reg])**0.5
                  for reg in regs}
        
    r = {}
    for reg in regs:         
        res = {}        
    
        # get PCA for 3d trajectories
        dat = ws[:,acs == reg,:]
        pca = PCA(n_components = 3)
        wsc = pca.fit_transform(np.concatenate(dat,axis=1).T).T

        res['pcs'] = wsc
        res['nclus'] = regs[reg]

        '''
        var
        '''        
        # amplitudes
        ampsv = [np.max(x) - np.min(x) for x in regdv[reg]]                

        # p value
        res['p_var'] = np.mean(np.array(ampsv) >= ampsv[0])      

        # full curve, subtract null-d mean
        d_var = regdv[reg][0] - np.mean(regdv[reg][1:], axis=0)
        res['d_var'] = d_var - min(d_var)
        res['amp_var'] = max(res['d_var'])
    
        # latency  
        if np.max(res['d_var']) == np.inf:
            loc = np.where(res['d_var'] == np.inf)[0]  
        else:
            loc = np.where(res['d_var'] > 0.7*(np.max(res['d_var'])))[0]
        
        res['lat_var'] = np.linspace(-pre_post[split][0], 
                        pre_post[split][1], len(res['d_var']))[loc[0]]
                      
        '''
        euc
        '''          
        # amplitudes
        ampse = [np.max(x) - np.min(x) for x in regde[reg]]                

        # p value
        res['p_euc'] = np.mean(np.array(ampse) >= ampse[0])      

        # full curve, subtract null-d mean
        d_euc = regde[reg][0] - np.mean(regde[reg][1:], axis=0)
        res['d_euc'] = d_euc - min(d_euc)
        res['amp_euc'] = max(res['d_euc'])
    
        # latency  
        loc = np.where(res['d_euc'] > 0.7*(np.max(res['d_euc'])))[0]
        
        res['lat_euc'] = np.linspace(-pre_post[split][0], 
                        pre_post[split][1], len(res['d_euc']))[loc[0]]   

        r[reg] = res        
    
    np.save(Path(pth_res,f'{split}_{eid}.npy'), r, allow_pickle=True)
           
    time1 = time.perf_counter()    
    print('total time:', time1 - time0, 'sec')
              

def get_average_peth_by_reg(reg):
    
    for split in align:
        pth = Path(one.cache_dir, 'manifold', split) 
        ss = os.listdir(pth)  # get insertions
        
        ws = [] 
        
        # group results across insertions
        for s in ss:
            D_ = np.load(Path(pth,s), 
                    allow_pickle=True).flat[0]        
            if reg not in D_['acs']:
                continue
        
            w = []
            for i in range(len(D_['acs'])):
                if D_['acs'][i]==reg:
                    w.append(D_['ws'][:2, i])
            w = np.array(w)                
            ws.append(w)    
    
        try:
            ws = np.concatenate(ws)
            np.save(Path(pth_res,f'traj_{reg}_{split}.npy'), ws,
                    allow_pickle=True)
        except:
            print(split, 'does not have', reg)

            
def d_with_controls(split, min_reg = min_reg):
    
    print(split)
    pth = Path(one.cache_dir, 'manifold', split) 
    ss = os.listdir(pth)
    
    # pool data for illustrative PCA
    acs = []
    # ws = [] 
    regde0 = {}
    
    # group results across insertions
    for s in ss:
    
        D_ = np.load(Path(pth,s), 
                    allow_pickle=True).flat[0]
                       
        acs.append(D_['acs'])
        # ws.append(D_['ws'])        
        
        for reg in D_['D']:
            if reg not in regde0:
                regde0[reg] = []            
            regde0[reg].append(np.array(D_['D'][reg]['d_eucs'])/b_size)
            
    acs = np.concatenate(acs)
    # ws = np.concatenate(ws, axis=1)
    regs0 = Counter(acs)
    regs = {reg: regs0[reg] for reg in regs0 if regs0[reg] > min_reg}
        
    # nansum across insertions and take sqrt
    regde = {reg: (np.nansum(regde0[reg],axis=0)/regs[reg])**0.5
                  for reg in regs}
        
    r = {}
    for reg in regs:
        # full curves, subtract null-d mean, including curves for control
        d_euc = {}
        for i in range(len(regde[reg])):
            d_euc[i] = regde[reg][i] - np.mean(regde[reg][1:], axis=0)
            d_euc[i] = d_euc[i] - min(d_euc[i])
        
        r[reg] = d_euc
        
    np.save(Path(pth_res,f'd_with_controls_{split}.npy'), r, allow_pickle=True)


def d_var_stacked_multi(splits, min_reg=min_reg, uperms_=False):
    """
    Like d_var_stacked, but takes a list of splits, processes each, and also computes
    combined metrics across all splits. Only uses Euclidean distance (regde) and crossnobis (regxn).
    """
    import time
    time0 = time.perf_counter()
    print("Processing splits:", splits)
    all_uperms = {}

    # Process each split as before, and pool for combined
    for split in splits:
        out = output_split_name(split)
        if (Path(pth_res, f'{out}.npy').exists()
                and Path(pth_res, f'{out}_regde.npy').exists()):
            print(f'Skipping {split}: already finalized in res/ as {out}')
            continue
        print(f"Processing split: {split}")
        pth = Path(one.cache_dir, 'manifold', split)
        ss = os.listdir(pth)
        acs = []
        acs1 = []
        ws = []
        regde0 = {}
        regxn0 = {}
        uperms = {}
        
        for s in ss:
            D_ = np.load(Path(pth, s), allow_pickle=True).flat[0]
            uperms[s.split('.')[0]] = D_['uperms']
            if uperms_:
                continue
            acs.append(D_['acs'])
            acs1.append(D_['acs1'])
            ws.append(D_['ws'])
            
            for reg in D_['D']:
                if reg not in regde0:
                    regde0[reg] = []
                if reg not in regxn0:
                    regxn0[reg] = []
                regde0[reg].append(np.array(D_['D'][reg]['d_eucs']) / b_size)
                # crossnobis across insertions (no sqrt later; already linear)
                if 'd_xnobis' in D_['D'][reg]:
                    regxn0[reg].append(np.array(D_['D'][reg]['d_xnobis']) / b_size)
        
        if uperms_:
            all_uperms[split] = uperms
            continue
            
        # Process individual split results
        acs = np.concatenate(acs)
        acs1 = np.concatenate(acs1)
        ws = np.concatenate(ws, axis=1)
        regs0 = Counter(acs1)
        regs = {reg: regs0[reg] for reg in regs0 if regs0[reg] > min_reg}
        regde = {reg: (np.nansum(regde0[reg], axis=0) / regs[reg]) ** 0.5 for reg in regs}
        regxn = {reg:  (np.nansum(regxn0.get(reg, []), axis=0) / regs[reg]) if reg in regxn0 else None
                 for reg in regs}
        
        r = {}
        for reg in regs:
            res = {}
            dat = ws[:, acs == reg, :]
            pca = PCA(n_components=3)
            wsc = pca.fit_transform(np.concatenate(dat, axis=1).T).T
            res['pcs'] = wsc
            res['nclus'] = regs[reg]
            res['ws'] = dat[:2]
            ampse = [np.max(x) - np.min(x) for x in regde[reg]]
            res['p_euc'] = np.mean(np.array(ampse) >= ampse[0])
            d_euc = regde[reg][0] - np.mean(regde[reg][1:], axis=0)
            res['d_euc'] = d_euc - min(d_euc)
            res['amp_euc'] = max(res['d_euc'])
            loc = np.where(res['d_euc'] > 0.7 * (np.max(res['d_euc'])))[0]
            res['lat_euc'] = np.linspace(-pre_post[split][0], pre_post[split][1], len(res['d_euc']))[loc[0]]

            # --- crossnobis metrics (mirror Euclidean pipeline) ---
            if (regxn[reg] is not None) and (len(regxn[reg]) >= 1):
                amp_x = [np.max(x) - np.min(x) for x in regxn[reg]]
                res['p_xnobis'] = np.mean(np.array(amp_x) >= amp_x[0])
                d_x = regxn[reg][0] - np.mean(regxn[reg][1:], axis=0) if len(regxn[reg]) > 1 else regxn[reg][0]
                res['d_xnobis'] = d_x - np.min(d_x)
                res['amp_xnobis'] = np.max(res['d_xnobis'])
                locx = np.where(res['d_xnobis'] > 0.7 * (np.max(res['d_xnobis'])))[0]
                res['lat_xnobis'] = (np.linspace(-pre_post[split][0], pre_post[split][1], len(res['d_xnobis']))[locx[0]]
                                     if len(locx) else np.nan)
            else:
                res['p_xnobis'] = np.nan
                res['d_xnobis'] = None
                res['amp_xnobis'] = np.nan
                res['lat_xnobis'] = np.nan

            r[reg] = res
            
        # Save regde for this split
        out = output_split_name(split)
        np.save(Path(pth_res, f'{out}_regde.npy'), regde, allow_pickle=True)
        np.save(Path(pth_res, f'{out}_regxn.npy'), regxn, allow_pickle=True)
        np.save(Path(pth_res, f'{out}.npy'), r, allow_pickle=True)

    if uperms_:
        return all_uperms

    # Combine all splits for a grand analysis
    combined_regde = {}
    combined_regxn = {}
    for split in splits:
        # Euclidean aggregation
        out = output_split_name(split)
        split_regde_file = Path(pth_res, f"{out}_regde.npy")
        if split_regde_file.exists():
            split_regde = np.load(split_regde_file, allow_pickle=True).item()
            for reg, curves in split_regde.items():
                if reg not in combined_regde:
                    combined_regde[reg] = [curves[0], np.array(curves[1:])]
                else:
                    combined_regde[reg][0] += curves[0]
                    combined_regde[reg][1] += np.array(curves[1:])
        # Crossnobis aggregation
        split_regxn_file = Path(pth_res, f"{out}_regxn.npy")
        if split_regxn_file.exists():
            split_regxn = np.load(split_regxn_file, allow_pickle=True).item()
            for reg, curves in split_regxn.items():
                if curves is None:
                    continue
                if reg not in combined_regxn:
                    combined_regxn[reg] = [curves[0], np.array(curves[1:]) if len(curves) > 1 else np.empty((0, len(curves[0])))]
                else:
                    combined_regxn[reg][0] += curves[0]
                    if len(curves) > 1:
                        if combined_regxn[reg][1].size == 0:
                            combined_regxn[reg][1] = np.array(curves[1:])
                        else:
                            combined_regxn[reg][1] += np.array(curves[1:])

    # Calculate combined metrics
    r = {}
    for reg, (sum_real_curve, control_curves) in combined_regde.items():
        # Calculate amplitude for real
        amp_real = np.max(sum_real_curve) - np.min(sum_real_curve)
        # Calculate amplitude for controls
        amp_controls = [np.max(c) - np.min(c) for c in control_curves]
        # Calculate p-value
        p_euc = (1 + np.sum(np.array(amp_controls) >= amp_real)) / (1 + len(amp_controls))
        # Latency: where does the real curve cross 0.7*max?
        d_euc = sum_real_curve - np.min(sum_real_curve)
        amp_euc = np.max(d_euc)
        loc = np.where(d_euc > 0.7 * amp_euc)[0]
        if len(loc) == 0:
            lat_euc = np.nan
        else:
            lat_euc = np.linspace(-pre_post[splits[0]][0], pre_post[splits[0]][1], len(d_euc))[loc[0]]
        res = {}
        res['d_euc'] = d_euc
        res['amp_euc'] = amp_euc
        res['p_euc'] = p_euc
        res['lat_euc'] = lat_euc

        # Crossnobis combined metrics (if available)
        if reg in combined_regxn:
            xn_real, xn_ctrl = combined_regxn[reg]
            amp_x_real = np.max(xn_real) - np.min(xn_real)
            amp_x_ctrl = [np.max(c) - np.min(c) for c in xn_ctrl] if xn_ctrl.size else []
            p_x = np.mean(np.array(amp_x_ctrl) >= amp_x_real) if len(amp_x_ctrl) else np.nan
            d_x = xn_real - np.min(xn_real)
            amp_x = np.max(d_x)
            locx = np.where(d_x > 0.7 * amp_x)[0]
            lat_x = (np.linspace(-pre_post[splits[0]][0], pre_post[splits[0]][1], len(d_x))[locx[0]]
                     if len(locx) else np.nan)

            res['d_xnobis'] = d_x
            res['amp_xnobis'] = amp_x
            res['p_xnobis'] = p_x
            res['lat_xnobis'] = lat_x
        r[reg] = res

    combined_name = "_".join(splits)
    np.save(Path(pth_res, f'combined_{combined_name}.npy'), r, allow_pickle=True)
    np.save(Path(pth_res, f'combined_regde_{combined_name}.npy'), combined_regde, allow_pickle=True)
    np.save(Path(pth_res, f'combined_regxn_{combined_name}.npy'), combined_regxn, allow_pickle=True)    
    time1 = time.perf_counter()
    print('total time:', time1 - time0, 'sec')


"""
Usage
"""

# run_align = {
#      'block_duringstim_r_choice_r_f1_1.0': 'stimOn_times',
#      'block_duringstim_r_choice_r_f1_0.25': 'stimOn_times',
#      'block_duringstim_r_choice_r_f1_0.125': 'stimOn_times',
#      'block_duringstim_r_choice_r_f1_0.0625': 'stimOn_times',
#      'block_duringstim_r_choice_r_f1_0.0': 'stimOn_times',
#      'block_duringstim_l_choice_l_f1_1.0': 'stimOn_times',
#      'block_duringstim_l_choice_l_f1_0.25': 'stimOn_times',
#      'block_duringstim_l_choice_l_f1_0.125': 'stimOn_times',
#      'block_duringstim_l_choice_l_f1_0.0625': 'stimOn_times',
#      'block_duringstim_l_choice_l_f1_0.0': 'stimOn_times',
#      'block_duringstim_l_choice_r_f2_1.0': 'stimOn_times',
#      'block_duringstim_l_choice_r_f2_0.25': 'stimOn_times',
#      'block_duringstim_l_choice_r_f2_0.125': 'stimOn_times',
#      'block_duringstim_l_choice_r_f2_0.0625': 'stimOn_times',
#      'block_duringstim_l_choice_r_f2_0.0': 'stimOn_times',
#      'block_duringstim_r_choice_l_f2_1.0': 'stimOn_times',
#      'block_duringstim_r_choice_l_f2_0.25': 'stimOn_times',
#      'block_duringstim_r_choice_l_f2_0.125': 'stimOn_times',
#      'block_duringstim_r_choice_l_f2_0.0625': 'stimOn_times',
#      'block_duringstim_r_choice_l_f2_0.0': 'stimOn_times',

# }

# run_align = {
#      'stim_1.0': 'stimOn_times',
#      # 'stim_0.25': 'stimOn_times',
#      'stim_0.125': 'stimOn_times',
#      # 'stim_0.0625': 'stimOn_times',
#      # 'stim_0.0': 'stimOn_times'       
# }

run_align = {
    # 'intertrial': ['act_block_stim_r_choice_r_f1', 'act_block_stim_l_choice_l_f1', 
    #                'act_block_stim_l_choice_r_f2', 'act_block_stim_r_choice_l_f2'
    #                ],
    'stimOn_times': ['act_block_duringstim_r_choice_r_f1', 'act_block_duringstim_l_choice_l_f1', 
                     'act_block_duringstim_l_choice_r_f2', 'act_block_duringstim_r_choice_l_f2'
                     ],
    'firstMovement_times': ['act_block_stim_r_duringchoice_r_f1', 'act_block_stim_l_duringchoice_l_f1', 
                            'act_block_stim_l_duringchoice_r_f2', 'act_block_stim_r_duringchoice_l_f2'
                            ],
    'intertrial1': ['block_stim_r_choice_r_f1', 'block_stim_l_choice_l_f1', 
                   ],
    'stimOn_times1': ['block_duringstim_r_choice_r_f1', 'block_duringstim_l_choice_l_f1', 
                     'block_duringstim_l_choice_r_f2', 'block_duringstim_r_choice_l_f2'
                     ],
    'firstMovement_times1': ['block_stim_r_duringchoice_r_f1', 'block_stim_l_duringchoice_l_f1', 
                            'block_stim_l_duringchoice_r_f2', 'block_stim_r_duringchoice_l_f2'
                            ],
}

if __name__ == '__main__':
    restart = True

    # All active splits. Loaded ONCE per insertion via the reordered driver
    # (outer loop = insertions), instead of reloading spikes/trials per split.
    intertrial_splits = ['block_only', 'act_block_only', 'bayes_block_only']
    duringtrial_splits = [s for splits in run_align.values() for s in splits]
    all_splits = intertrial_splits + duringtrial_splits

    get_all_d_vars_allsplits(all_splits, bycontrast=False, restart=restart,
                             stream_pool=True)

    # Pool across insertions per split / split-group (skip splits already finalized).
    for split in intertrial_splits:
        out = output_split_name(split)
        if not Path(pth_res, f'{out}.npy').exists():
            d_var_stacked(split)
    for timeframe, splits in run_align.items():
        d_var_stacked_multi(splits)

