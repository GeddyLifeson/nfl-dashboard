"""Test, and with --write refit, the team rating in teamrate.py.

  python research/structure_eval.py            # bench.report() against the live baseline, then the checks below
  python teamrate.py fit                       # the same, and writes rating_params.json

Every number is walk-forward: a season is rated by weights fitted on earlier seasons only. No sportsbook number is
read by the fit. Write-up and the ideas that failed: research/structure_2026-12.md.
"""
import datetime, json, os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import bench, ratings_lib as L, teamrate
from teams import ABBRS

NAMES = teamrate.FEATURES + ['home']
RIDGE, HORIZON = 100, 6


def rows(gl, R, qb):
    """Game rows for bench.walk_forward, plus {(season, week): team buckets}, {(season, week, team): QB level} and
    {(season, week): {team: minus the regulars missing}}."""
    feats, level, gone, out = {}, {}, {}, []
    for s in {g['season'] for g in gl}:
        for (w, t), v in teamrate.absences(s).items():
            gone.setdefault((s, w), {})[t] = v
    for g in gl:
        key = (g['season'], g['week'])
        if key not in feats:
            feats[key] = {t: teamrate.derive(f) for t, f in R.features(*key).items()}
        q = qb.get(g['id'], (0.0, 0.0))
        level[key + (g['home'],)], level[key + (g['away'],)] = q
        fh, fa = feats[key][g['home']], feats[key][g['away']]
        f = {n: fh[n] - fa[n] for n in teamrate.FEATURES if n not in ('qb', 'out')}
        m = gone.get(key, {})
        f['out'] = m.get(g['home'], 0.0) - m.get(g['away'], 0.0)
        f['qb'], f['home'] = q[0] - q[1], 0.0 if g['neutral'] else 1.0
        out.append(dict(g, f=f))
    return out, feats, level, gone


def fit(rs):
    c = L.fit(rs, NAMES, RIDGE)
    coef = {p + k[2:]: v for k, v in c.items() if k[2:] in teamrate.SHARED for p in ('o_', 'd_')}
    coef.update({k: v for k, v in c.items() if k[2:] not in teamrate.SHARED})
    return dict(coef=coef, game=c, hfa=c['home'])


def future_errors(gl, feats, level, gone, models):
    """For the rating made before each week: {(season, week): {team: [(margin - expected, opponent), ...]}} over the
    team's next HORIZON weeks, with the rating frozen."""
    by, out = {}, {}
    for g in gl:
        by.setdefault((g['season'], g['week']), []).append(g)
    for (s, w) in by:
        if s not in models:
            continue
        q = {t: next((level[(s, x, t)] for x in range(w, w + 3) if (s, x, t) in level), 0.0) for t in ABBRS}
        r = {t: v['rating'] for t, v in teamrate.team_points(feats[(s, w)], models[s], q, gone.get((s, w))).items()}
        e = out[(s, w)] = {t: [] for t in ABBRS}
        for x in range(w, w + HORIZON):
            for g in by.get((s, x), []):
                d = g['margin'] - (r[g['home']] - r[g['away']]) - (0.0 if g['neutral'] else models[s]['hfa'])
                e[g['home']].append((d, g['away'])); e[g['away']].append((-d, g['home']))
    return out


def sd_by_week(errs, seasons):
    """A team's errors in two different games share only the error of its own rating, so their average product is that
    error's variance. A straight line over the weeks smooths it. Returns ({week: sd}, sd of a game around true strength)."""
    num, one = {}, []
    for (s, w), e in errs.items():
        if s in seasons:
            for v in e.values():
                d = np.array([x for x, _ in v])
                if len(d) >= 2:
                    num.setdefault(w, []).append((d.sum() ** 2 - (d ** 2).sum(), len(d) * (len(d) - 1)))
                one += [(w, x * x) for x in d[:1]]
    ws = sorted(num); v = [sum(a for a, _ in num[w]) / sum(b for _, b in num[w]) for w in ws]; n = [sum(b for _, b in num[w]) for w in ws]
    b, a = np.polyfit(ws, v, 1, w=np.sqrt(n))
    var = {w: max(a + b * min(w, ws[-1]), 1.0) for w in range(1, 19)}
    noise = float(np.mean([x - 2 * var[min(w, 18)] for w, x in one]))
    return {w: round(float(var[w]) ** 0.5, 2) for w in var}, noise ** 0.5, dict(zip(ws, np.round(v, 1).tolist()))


def coverage(errs, sd, noise, seasons, weeks):
    """Share of teams whose average error over their next games is inside the 80% and 95% range the sd implies."""
    z = []
    for (s, w), e in errs.items():
        if s in seasons and w in weeks:
            for v in e.values():
                if len(v) >= 3:
                    m = len(v); z.append(np.mean([x for x, _ in v]) / (sd[w] ** 2 + (sd[w] ** 2 + noise ** 2) / m) ** 0.5)
    z = np.abs(z)
    return dict(n=len(z), in80=round(float(np.mean(z < 1.282)), 3), in95=round(float(np.mean(z < 1.96)), 3))


def split_check(gl, feats, models):
    """Regress points scored and allowed in each game on the team's own Offense and Defense parts: Offense should move
    points scored only, Defense points allowed only."""
    sc = pd.read_csv(teamrate.ALL_GAMES, usecols=['game_id', 'home_score', 'away_score']).set_index('game_id')
    X, Y, memo = [], [], {}
    for g in gl:
        s, w = g['season'], g['week']
        if s not in models or s > 2024:
            continue
        if (s, w) not in memo:
            memo[(s, w)] = teamrate.team_points(feats[(s, w)], models[s])
        p = memo[(s, w)]; h, a = (p[g[k]]['parts'] for k in ('home', 'away')); site = 0.0 if g['neutral'] else 1.0
        hs, as_ = sc.home_score[g['id']], sc.away_score[g['id']]
        for me, op, x, pf, pa in ((h, a, site, hs, as_), (a, h, -site, as_, hs)):
            X.append([1.0, x, me['Offense'], me['Defense'], op['Offense'], op['Defense']]); Y.append([pf, pa])
    b = np.linalg.lstsq(np.array(X), np.array(Y, float), rcond=None)[0]
    X = np.array(X)
    b = b.round(2).tolist()
    return dict(scored_per_point_of=dict(own_offense=b[2][0], own_defense=b[3][0]), allowed_per_point_of=dict(own_offense=b[2][1], own_defense=b[3][1]),
                offense_defense_correlation=round(float(np.corrcoef(X[:, 2], X[:, 3])[0, 1]), 2))


def main(write=False):
    G = bench.games(); gl = list(G.values()); sp = teamrate.load()
    qb, _ = teamrate.qb_values()
    R = teamrate.Ratings(range(teamrate.FIRST, 2027), sp['k'], sp['carry'], sp['decay'], window=sp['window'], window_weight=sp['window_weight'])
    rs, feats, level, gone = rows(gl, R, qb)
    models = {}

    def fit_season(tr):
        models[tr[-1]['season'] + 1] = m = fit(tr)
        return m
    rs.sort(key=lambda r: (r['season'], r['week']))
    new = bench.walk_forward(rs, fit_season, lambda m, te: L.pred(m['game'], te))
    models[2026] = models[2025]
    res = bench.report(new, 'final rating against the live baseline')
    print('slope of margin on the predicted rating gap, 2008-24, by weeks (1 = a gap of 7 is worth 7):')
    for lo, hi in ((1, 2), (3, 6), (7, 12), (13, 18)):
        print(f"  weeks {lo:2d}-{hi:2d}: new {bench.compare(new, bench.baseline(), 2008, 2024, (lo, hi))['slope']}  live {bench.compare(bench.baseline(), new, 2008, 2024, (lo, hi))['slope']}")
    print('split check 2008-24:', split_check(gl, feats, models))
    print('weights by fit year:', {s: {k: round(v, 2) for k, v in models[s]['game'].items()} for s in (2008, 2014, 2019, 2025)})

    errs = future_errors(gl, feats, level, gone, models)
    sd, noise, raw = sd_by_week(errs, range(2008, 2019))
    print('rating sd by week from 2008-18:', sd, ' raw variances:', raw, ' one game around true strength:', round(noise, 2))
    for lo, hi in ((1, 4), (5, 9), (10, 15)):
        print(f'  coverage on 2019-24, weeks {lo}-{hi}:', coverage(errs, sd, noise, range(2019, 2025), range(lo, hi + 1)), '(targets 0.80, 0.95)')
    sd, noise, raw = sd_by_week(errs, range(2008, 2025))
    print('rating sd by week from 2008-24:', sd, ' one game:', round(noise, 2))
    if write:
        m = fit([r for r in rs if r['season'] <= bench.LAST])
        d = [new[r['id']] - r['margin'] for r in rs if 2008 <= r['season'] <= bench.LAST]
        out = dict({k: sp[k] for k in ('k', 'carry', 'decay', 'window', 'window_weight')}, made=str(datetime.date.today()), trained_on=[2000, bench.LAST], tested_on=[2025, 2026],
                   ridge=RIDGE, coef=m['coef'], hfa=m['hfa'], sd_by_week={str(w): v for w, v in sd.items()}, sigma=round(float(np.std(d)), 2),
                   book_inputs='none', test={name: dict(cv=res['walk-forward 2008-24'][k], test=res['2025-26 (sanity only)'][k]) for name, k in (('SAM rating', 'new'), ('SAM rating before December 2026', 'old'))})
        json.dump(out, open(teamrate.PARAMS, 'w'), indent=1)
        print('wrote', teamrate.PARAMS)


if __name__ == '__main__':
    main('--write' in sys.argv)
