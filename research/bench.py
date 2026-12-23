"""One yardstick for every change to the team rating or the game picks.

  import bench; bench.report({game_id: predicted home margin}, 'my idea')
  python research/bench.py        # rebuild the baseline and print its scores

Walk-forward is the deciding test: each season is predicted by weights fitted only on earlier seasons. Pick between
ideas on 2008-18, then look at 2019-24 once to confirm. Seasons
2025-26 have been looked at many times already, so they are a sanity check and never a reason to pick a change."""
import os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import ratings_lib as L
import teamrate

BASE = os.path.join(HERE, '..', 'cache', 'bench_baseline.pkl')
FIRST_FIT, FIRST_WF, LAST = 2000, 2008, 2024


def walk_forward(rs, fit, predict, first=FIRST_WF, last=2026):
    """{game_id: prediction}; rs are game rows with season and id, fit(rows) -> model, predict(model, rows) -> array.
    2025 and 2026 use the model fitted through 2024."""
    out = {}
    for s in range(first, last + 1):
        te = [r for r in rs if r['season'] == s]
        if te:
            m = fit([r for r in rs if r['season'] < min(s, LAST + 1)])
            out.update(zip((r['id'] for r in te), map(float, predict(m, te))))
    return out


def games():
    teamrate.ensure_all_games()
    return {g['id']: g for g in L.load_games(teamrate.ALL_GAMES) if g['margin'] is not None and g['season'] >= FIRST_FIT}


def interval(d, groups, n=4000, seed=1):
    """Mean of d with a 95% interval, resampling whole weeks because games in a week share ratings."""
    _, g = np.unique(groups, return_inverse=True)
    s, c = np.bincount(g, d), np.bincount(g)
    ix = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    b = s[ix].sum(1) / c[ix].sum(1)
    return round(float(d.mean()), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)


def compare(new, old, lo, hi, weeks=(1, 18)):
    """Scores of both on the games they share, and the squared-error difference new - old (negative = new is better)."""
    G = games()
    rs = [G[i] for i in new if i in old and i in G and lo <= G[i]['season'] <= hi and weeks[0] <= G[i]['week'] <= weeks[1]]
    if not rs:
        return None
    y = np.array([r['margin'] for r in rs], float)
    a, b = (np.array([p[r['id']] for r in rs]) for p in (new, old))
    return dict(new=L.score(a, rs, float(np.std(a - y))), old=L.score(b, rs, float(np.std(b - y))),
                diff=interval((a - y) ** 2 - (b - y) ** 2, [r['season'] * 100 + r['week'] for r in rs]),
                slope=round(float(np.polyfit(a, y, 1)[0]), 3))


def report(new, name, old=None):
    old = old or baseline()
    print(f'== {name}')
    res = {}
    for label, lo, hi, wk in (('walk-forward 2008-24', 2008, 2024, (1, 18)), ('  weeks 1-6', 2008, 2024, (1, 6)), ('  weeks 7-18', 2008, 2024, (7, 18)),
                              ('  choose 2008-18', 2008, 2018, (1, 18)), ('  confirm 2019-24', 2019, 2024, (1, 18)), ('2025-26 (sanity only)', 2025, 2026, (1, 18))):
        c = res[label.strip()] = compare(new, old, lo, hi, wk)
        if c:
            print(f"{label:23s} n={c['new']['n']:4d} mse {c['new']['mse']:7.2f} vs {c['old']['mse']:7.2f}  diff {c['diff'][0]:+.2f} [{c['diff'][1]:+.2f}, {c['diff'][2]:+.2f}]"
                  f"  winners {c['new']['winners']:.3f} vs {c['old']['winners']:.3f}  logloss {c['new']['log_loss']:.4f} vs {c['old']['log_loss']:.4f}  slope {c['slope']}")
    return res


def baseline(rebuild=False):
    """Walk-forward predictions of the rating that was live on 2026-12-23."""
    if os.path.exists(BASE) and not rebuild:
        return pickle.load(open(BASE, 'rb'))
    import window_eval as W
    gl = list(games().values())
    names = ['o_drop', 'd_drop', 'o_rush', 'd_rush', 'o_succ', 'd_succ', 'o_int', 'd_int', 'o_pts', 'd_pts', 'o_cap', 'd_cap', 'o_st', 'n_pen', 'qb', 'home']
    qb, _ = teamrate.qb_values()
    rs = W.build(9, 0.0, 0.97, True, gl, qb, 0.5)
    out = walk_forward(rs, lambda tr: L.fit(tr, names, 300), L.pred)
    pickle.dump(out, open(BASE, 'wb'))
    return out


if __name__ == '__main__':
    b = baseline(rebuild=True)
    G = games()
    report(b, 'live rating against itself')
    report({i: G[i]['spread'] for i in b if G[i]['spread'] is not None}, 'closing line, for scale only')
