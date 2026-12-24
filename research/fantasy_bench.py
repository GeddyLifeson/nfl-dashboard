"""Old fantasy projections against new, walk-forward: each season is predicted by a fit on earlier seasons only.

  python research/fantasy_bench.py        # about 5 minutes; write-up in research/fantasy_2026-12.md

Ideas were chosen on 2019-22 and confirmed on 2023-24; 2025-26 is a sanity check. Intervals are 95%, resampling
whole weeks. Start/sit: share of same-position, same-week pairs ordered right, among players averaging 8+, on the
same pairs for every method. Only player-games that have a stat line are scored, so missed games are not tested.
"""
import os, subprocess, sys, types
import numpy as np
import pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
import fantasy

OLD_COMMIT = 'afc7f33'
PERIODS = (('choose 2019-22', range(2019, 2023)), ('confirm 2023-24', range(2023, 2025)), ('2025-26 (sanity)', range(2025, 2027)))
FIRST_TRAIN = 2014


def blind_rows(season, sc):
    """season_rows with no starter announced: the passer is whoever threw most in the team's last game."""
    real = fantasy.schedule
    fantasy.schedule = lambda *a: {k: dict(g, qb='') for k, g in real(*a).items()}
    try:
        return fantasy.season_rows(season, sc)
    finally:
        fantasy.schedule = real


def old_module():
    src = subprocess.run(['git', '-C', ROOT, 'show', f'{OLD_COMMIT}:fantasy.py'], capture_output=True, check=True, encoding='utf-8').stdout
    m = types.ModuleType('fantasy_old')
    m.__file__ = os.path.join(ROOT, 'fantasy.py')
    exec(compile(src, 'fantasy_old', 'exec'), m.__dict__)
    return m


def tables():
    """One row per player-game: the old and new features, the points scored and the rest-of-season target."""
    old, sc = old_module(), fantasy.SCORING['league']
    old_rows, new_rows, blind = [], [], []
    for s in range(FIRST_TRAIN, 2027):
        for pid, week, x, y in fantasy.season_rows(s, sc):
            new_rows.append(dict(x, pid=pid, season=s, week=week, y=y))
        for pid, week, x, y in blind_rows(s, sc):
            blind.append(dict(x, pid=pid, season=s, week=week, y=y))
        d = old.Data(range(s - 1, s + 1), sc)
        for pid, week, x, _ in d.instances(s):
            old_rows.append(dict(x, pid=pid, season=s, week=week))
    new = pd.DataFrame(new_rows)
    keys = ['pid', 'season', 'week']
    prev = pd.DataFrame(old_rows).merge(new[keys + ['y', '_pos', '_ros']], on=keys)
    new = prev[keys].merge(new, on=keys)        # same rows in the same order
    blind = prev[keys].merge(pd.DataFrame(blind), on=keys)
    assert len(blind) == len(new)
    return prev, new, blind, old.Data.FEATURES


def ridge(tr, te, feats, target='y'):
    """fantasy.backtest's fit: ridge strength picked on the last training season."""
    tr = tr[tr[target].notna()]
    a, b = tr[tr.season < tr.season.max()], tr[tr.season == tr.season.max()]
    fit = lambda t, lam: fantasy.Ridge(lam).fit(t[feats].values, t[target].values.astype(float))
    lam = min((np.abs(fit(a, l).predict(b[feats].values) - b[target].values.astype(float)).mean(), l)
              for l in (1, 10, 100, 1000, 10000))[1]
    m = fit(tr, lam)
    return m, m.predict(te[feats].values)


def walk(prev, new, blind, old_feats):
    test = new.season >= 2019
    te = new[test].reset_index(drop=True)
    pred = {k: np.zeros(len(te)) for k in ('old', 'new', 'no_starter', 'lo', 'hi', 'ros', 'ros_avg')}
    for s in range(2019, 2027):
        for pos in fantasy.POS:
            m = ((te.season == s) & (te._pos == pos)).values
            past = (new.season < s) & (new._pos == pos)
            model, pred['new'][m] = ridge(new[past], te[m], fantasy.Data.FEATURES)
            pred['old'][m] = ridge(prev[past], prev[test].reset_index(drop=True)[m], old_feats)[1]
            pred['no_starter'][m] = ridge(blind[past], blind[test].reset_index(drop=True)[m], fantasy.Data.FEATURES)[1]
            tr = new[past]
            band = {'band': fantasy.fit_band(model.predict(tr[fantasy.Data.FEATURES].values), tr.y.values)}
            pred['lo'][m], pred['hi'][m] = np.array([fantasy.band(band, p) for p in pred['new'][m]]).T
            pred['ros'][m] = ridge(tr, te[m], fantasy.Data.ROS_FEATURES, '_ros')[1]
    pred['ros_avg'] = te.season_avg.values
    return te, pred


def pair_hits(te, a, b, y, rel):
    """Per week, same-position pairs only: pairs compared, pairs a orders right, pairs b orders right."""
    out = []
    wk, pos = (te.season * 100 + te.week).values, te._pos.values
    for w in np.unique(wk):
        i = np.where((wk == w) & rel)[0]
        u, v = np.triu_indices(len(i), 1)
        u, v = i[u], i[v]
        keep = (pos[u] == pos[v]) & (y[u] != y[v]) & (a[u] != a[v]) & (b[u] != b[v])
        u, v = u[keep], v[keep]
        truth = y[u] > y[v]
        out.append([len(u), ((a[u] > a[v]) == truth).sum(), ((b[u] > b[v]) == truth).sum()])
    return np.array(out, float)


def boot(cols, stat, n=2000):
    rng = np.random.RandomState(1)
    draws = [stat(cols[rng.randint(0, len(cols), len(cols))].sum(0)) for _ in range(n)]
    return (stat(cols.sum(0)), *np.percentile(draws, [2.5, 97.5]))


def compare(te, a, b, y):
    """MAE and start/sit of a and b, with paired differences a - b."""
    wk = (te.season * 100 + te.week).values
    diff = np.abs(a - y) - np.abs(b - y)
    d = boot(np.array([[diff[wk == w].sum(), (wk == w).sum()] for w in np.unique(wk)]), lambda s: s[0] / s[1])
    h = pair_hits(te, a, b, y, (te.season_avg >= 8).values)
    s = boot(h, lambda s: 100 * (s[1] - s[2]) / s[0])
    return (f"n={len(y):5d} MAE {np.abs(a - y).mean():.3f} vs {np.abs(b - y).mean():.3f} diff {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
            f"  start/sit {h[:, 1].sum() / h[:, 0].sum():.1%} vs {h[:, 2].sum() / h[:, 0].sum():.1%} diff {s[0]:+.2f} [{s[1]:+.2f}, {s[2]:+.2f}]")


def report(te, pred):
    pooled = ('pooled 2019-24', range(2019, 2025))
    for title, a, b, target in (('This game: new against old', 'new', 'old', 'y'),
                                ('New without knowing the starting QB, against old', 'no_starter', 'old', 'y'),
                                ('Rest of season (points per game, weeks 2-13): against reusing the next-week model', 'ros', 'new', '_ros'),
                                ('Rest of season: against the season average', 'ros', 'ros_avg', '_ros')):
        print(f'\n== {title}')
        for label, years in PERIODS + (pooled,):
            for pos in ('ALL',) + fantasy.POS:
                m = (te.season.isin(years) & te[target].notna() & ((te._pos == pos) | (pos == 'ALL'))).values
                sub = te[m].reset_index(drop=True)
                print(f'{label:17s} {pos:3s} ' + compare(sub, pred[a][m], pred[b][m], sub[target].values.astype(float)), flush=True)
    print('\n== Range: share of player-games between floor and ceiling (aim 80%), below floor, above ceiling')
    for label, years in PERIODS:
        for pos in fantasy.POS:
            m = (te.season.isin(years) & (te._pos == pos)).values
            y, lo, hi = te.y.values[m], pred['lo'][m], pred['hi'][m]
            rel = te.season_avg.values[m] >= 8
            print(f'{label:17s} {pos:3s} {((y >= lo) & (y <= hi)).mean():.1%} below {(y < lo).mean():.1%} above {(y > hi).mean():.1%}'
                  f'   8+ scorers {((y >= lo) & (y <= hi))[rel].mean():.1%}')


if __name__ == '__main__':
    report(*walk(*tables()))
