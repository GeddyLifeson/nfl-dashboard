"""Kicker and defense projections with the game weather features against without them, walk-forward.

  python research/kdst_weather.py

The schedule file holds the observed wind and temperature, which are unknown before kickoff; live games have none, so
the old model was trained on observed weather and then fed a constant 8 mph outdoors and no cold.
"""
import subprocess, types
import numpy as np
from fantasy_bench import ROOT, OLD_COMMIT, boot, old_module, fantasy


def old_kdst():
    src = subprocess.run(['git', '-C', ROOT, 'show', f'{OLD_COMMIT}:fantasy_kdst.py'], capture_output=True, check=True, encoding='utf-8').stdout
    m = types.ModuleType('kdst_old')
    m.__file__ = fantasy.__file__
    exec(compile(src, 'kdst_old', 'exec'), m.__dict__)
    m.schedule = old_module().schedule
    return m


def fit(rows, feats):
    return fantasy.Ridge(100).fit(np.array([[x[k] for k in feats] for _, x, _ in rows]), np.array([y for *_, y in rows]))


if __name__ == '__main__':
    old = old_kdst()
    td = old.TeamData(range(2016, 2027))
    for kind, feats in (('K', old.TeamData.K_FEAT), ('DEF', old.TeamData.D_FEAT)):
        rows = {s: td.rows(kind, s) for s in range(2017, 2027)}
        for _, x, _ in (r for rs in rows.values() for r in rs):
            x.setdefault('dome', 0.0 if x['wind'] else 1.0)   # DEF rows carry it only as wind 0
        # no weather: what is left of wind before kickoff is the dome flag, which DEF rows did not have
        clean = [f for f in feats if f not in ('wind', 'cold')] + (['dome'] if kind == 'DEF' else [])
        err = []      # season, week, |old as live|, |old given observed weather|, |no weather|
        for s in range(2019, 2027):
            tr = [r for t in range(2017, s) for r in rows[t]]
            a, b = fit(tr, feats), fit(tr, clean)
            for wk, x, y in rows[s]:
                live = dict(x, wind=8.0 if x['wind'] else 0.0, cold=0.0)
                err.append([s, wk] + [abs(m.predict(np.array([[v[k] for k in f]]))[0] - y)
                                      for m, v, f in ((a, live, feats), (a, x, feats), (b, x, clean))])
        err = np.array(err)
        for label, lo, hi in (('choose 2019-22', 2019, 2022), ('confirm 2023-24', 2023, 2024), ('pooled 2019-24', 2019, 2024), ('2025-26', 2025, 2026)):
            e = err[(err[:, 0] >= lo) & (err[:, 0] <= hi)]
            wk = e[:, 0] * 100 + e[:, 1]
            for name, col in (('as used live', 2), ('given observed weather', 3)):
                d = e[:, 4] - e[:, col]
                v = boot(np.array([[d[wk == w].sum(), (wk == w).sum()] for w in np.unique(wk)]), lambda t: t[0] / t[1])
                print(f'{kind:3s} {label:15s} n={len(e):4d} no weather {e[:, 4].mean():.3f} vs old {name} {e[:, col].mean():.3f}: '
                      f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]')
