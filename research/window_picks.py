"""Picks model (multifactor.py): last season as the old fixed prior vs the sliding window (one week of last season
drops out per week played), refit each way on the same games: train 2014-24, frozen test 2025-26.

  python research/window_picks.py           # writes research/window_picks_<version>.json, prints the comparison
  python research/window_picks.py --write   # also copies the half-weight window fit to sam_params.json
"""
import json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
os.chdir(os.path.join(HERE, '..'))
import multifactor as MF, extras

VERSIONS = (('old', False, None), ('window_full', True, 1.0), ('window_half', True, 0.5))
out, lines = {}, []
for name, flag, ww in VERSIONS:
    MF.WINDOW = extras.WINDOW = flag
    if ww is not None:
        MF.WINDOW_WEIGHT = extras.WINDOW_WEIGHT = ww
    MF.PARAMS = os.path.join(HERE, f'window_picks_{name}.json')
    MF.fit()
    out[name] = json.load(open(MF.PARAMS))
for name, *_ in VERSIONS:
    t = out[name]['test']
    lines.append(f"{name:12s} 2014-24 leave-one-season-out error {out[name]['train_loso_mse']:.2f} | 2025-26: {t['sam']} | SAM+market {t['sam_plus_market']}")
lines.append(f"closing line 2025-26 {out['old']['test']['closing_line']}")
print('\n'.join(lines))
open(os.path.join(HERE, 'window_picks_results.txt'), 'w').write('\n'.join(lines) + '\n')
if '--write' in sys.argv:
    shutil.copy(os.path.join(HERE, 'window_picks_window_half.json'), 'sam_params.json')
    print('wrote sam_params.json')
