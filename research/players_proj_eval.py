"""Walk-forward test of the next-game projections, old method against new, for every position and stat.

  python research/players_proj_eval.py          # writes research/players_proj_results.txt
  python research/players_proj_eval.py choose   # the 2014-2020 ablations only, nothing from later seasons

Each season is projected by lines fitted on 2013 up to the season before. Choose on 2014-2020, confirm on 2021-2024,
2025-26 is a sanity check. Old = the formula and settings that were live (tuned on 2023-24, which favours it in
2021-24) and the same formula re-tuned on 2014-2020 only."""
import csv, itertools, json, os, pickle, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path[:0] = [ROOT, HERE]
os.chdir(ROOT)
import players as P
from bench import interval

FIRST, LAST = 2013, 2026
GRID = list(itertools.product((0.7, 0.85, 1.0), (0.0, 2.0, 5.0), (0.0, 0.5, 1.0)))
KEYS = [f'{p} {k}' for p in P.PROJ for k in P.PROJ[p]]
# columns of players.features, in order
NAMES = ['simple', 'season_avg', 'last_game', 'prior', 'usage', 'snaps', 'simple_per_game', 'mean_per_game', 
         'usage_yards', 'opponent', 'implied_x', 'implied']
BASE = NAMES[:4] + ['simple_per_game', 'mean_per_game', 'opponent']
SETS = {'blend only': BASE,
        '+usage share x volume x efficiency': BASE + ['usage', 'usage_yards'],
        '+snap share': BASE + ['usage', 'usage_yards', 'snaps'],
        '+implied points (uses sportsbook lines)': BASE + ['usage', 'usage_yards', 'snaps', 'implied_x', 'implied']}
SHIPPED = '+snap share'


def schedule():
    """Implied team points from the closing lines, {(season, week, team): points}."""
    import teamrate
    out = {}
    for r in csv.DictReader(open(teamrate.ALL_GAMES, encoding='utf-8')):
        if r['total_line'] and r['spread_line']:
            t, s = float(r['total_line']), float(r['spread_line'])
            for side, sign in (('home', 1), ('away', -1)):
                out[int(r['season']), int(r['week']), P.FIX.get(r[side + '_team'], r[side + '_team'])] = (t + sign * s) / 2
    return out


def cases():
    path = os.path.join(ROOT, 'cache', 'proj_cases.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    starters, lines = P.starting_qbs(), schedule()
    out = []
    for season in range(FIRST, LAST + 1):
        rows = P.load(season)
        hist = {}
        for r in sorted(rows, key=lambda r: -int(r['week'])):
            hist.setdefault(r['player_id'], []).append(r)
        prev = P.totals(P.load(season - 1))
        has = {(r['player_id'], int(r['week'])) for r in rows}
        opp = {}
        for pos, X, simple, g, _ in P.training_cases(season, starters):
            w = g['week']
            h = [r for r in hist.get(g['id'], []) if int(r['week']) < w]        # the old method never saw the zero games
            if w not in opp:
                opp[w] = P.opponent_factors(rows, w)
            p = prev.get(g['id'])
            imp = lines.get((season, w, g['team']), 22.0)
            old = {}
            for k in P.PROJ[pos]:
                prior = p['s'][k] / p['games'] if p and p['games'] >= 4 else None
                sums = [sum(d ** i * P.f(r[k]) for i, r in enumerate(h)) for d in (0.7, 0.85, 1.0)]
                weights = [sum(d ** i for i in range(len(h))) for d in (0.7, 0.85, 1.0)]
                old[k] = (sums, weights, prior, opp[w].get((g['opp'], pos), {}).get(k, 1.0))
            X = {k: x + [(imp - 22) * x[0] / 22, imp - 22] for k, x in X.items()}
            out.append(dict(season=season, week=w, pos=pos, id=g['id'], row=(g['id'], w) in has, X=X, y={k: g[k] for k in P.PROJ[pos]}, old=old))
        print(season, len(out), flush=True)
    pickle.dump(out, open(path, 'wb'), protocol=4)
    return out


def formula(c, k, combo):
    """players.project_from, from stored weighted sums."""
    sums, weights, prior, oppf = c['old'][k]
    decay, prior_games, opp_w = combo
    i = (0.7, 0.85, 1.0).index(decay)
    num, den = sums[i], weights[i]
    if prior is not None:
        num += prior_games * prior; den += prior_games
    return round((num / den if den else 0.0) * (1 + opp_w * (oppf - 1)), 2)


class Table:
    """All cases of one position and stat as arrays."""

    def __init__(self, C, key):
        pos, k = key.split()
        c = [c for c in C if c['pos'] == pos]
        self.season = np.array([r['season'] for r in c]); self.group = self.season * 100 + np.array([r['week'] for r in c])
        self.row = np.array([r['row'] for r in c])
        self.y = np.array([r['y'][k] for r in c])
        self.X = np.array([r['X'][k] for r in c])
        self.case = c; self.k = k

    def old(self, combo):
        return np.array([formula(c, self.k, combo) for c in self.case])

    def new(self, names, ridge=0.01):
        cols = [NAMES.index(n) for n in names]
        out = np.full(len(self.y), np.nan)
        for s in range(FIRST + 1, LAST + 1):
            tr, te = self.season < min(s, 2025), self.season == s
            if te.any():
                line = P.fit_line(self.X[tr][:, cols], self.y[tr], ridge)
                out[te] = np.maximum(0, line[0] + self.X[te][:, cols] @ np.array(line[1:]))
        return out


def scores(t, a, b, lo, hi, mask=None):
    """RMSE and MAE of a and b over seasons lo..hi, with the interval of the MSE difference (negative = a is better)."""
    m = (t.season >= lo) & (t.season <= hi)
    if mask is not None:
        m &= mask
    ea, eb = a[m] - t.y[m], b[m] - t.y[m]
    return dict(n=int(m.sum()), rmse=(float(np.sqrt(np.mean(ea ** 2))), float(np.sqrt(np.mean(eb ** 2)))),
                mae=(float(np.mean(np.abs(ea))), float(np.mean(np.abs(eb)))), diff=interval(ea ** 2 - eb ** 2, t.group[m], 2000))


def pooled(tables, a, b, lo, hi):
    """All stats together: each stat's squared-error difference as a share of the old method's error, averaged."""
    d, g = [], []
    for key, t in tables.items():
        m = (t.season >= lo) & (t.season <= hi)
        ea, eb = (a[key][m] - t.y[m]) ** 2, (b[key][m] - t.y[m]) ** 2
        d.append((ea - eb) / eb.mean()); g.append(t.group[m])
    return interval(100 * np.concatenate(d), np.concatenate(g), 2000)


def main(choose_only=False):
    C = cases()
    if choose_only:
        C = [c for c in C if c['season'] <= 2020]
    T = {key: Table(C, key) for key in KEYS}
    lines = []
    def say(s=''):
        print(s, flush=True); lines.append(s)
    live = json.loads(subprocess.check_output(['git', 'show', 'afc7f33:projection_params.json'], text=True))['params']
    old_live = {key: t.old(tuple(live[key])) for key, t in T.items()}
    combos = {key: min(GRID, key=lambda c: scores(t, t.old(c), old_live[key], 2014, 2020)['rmse'][0]) for key, t in T.items()}
    old_fair = {key: t.old(combos[key]) for key, t in T.items()}
    say('Choose years 2014-2020: change in squared error against the old formula re-tuned on those years, % (negative = better), 95% interval by week')
    preds = {}
    for name, names in SETS.items():
        for ridge in (0.001, 0.01):
            preds[name, ridge] = {key: t.new(names, ridge) for key, t in T.items()}
            d = pooled(T, preds[name, ridge], old_fair, 2014, 2020)
            say(f'  {name:42s} ridge {ridge:<6} {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]')
    d = pooled(T, old_live, old_fair, 2014, 2020)
    say(f"  {'live old settings':42s}              {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]")
    if choose_only:
        return
    new = preds[SHIPPED, 0.01]
    for label, lo, hi in (('choose 2014-2020', 2014, 2020), ('confirm 2021-2024', 2021, 2024), ('sanity 2025-2026', 2025, 2026)):
        say(f'\n== {label}: shipped set against the live settings and the re-tuned old formula')
        for name, other in (('live old', old_live), ('re-tuned old', old_fair)):
            d = pooled(T, new, other, lo, hi)
            say(f'  pooled squared error vs {name}: {d[0]:+.2f}% [{d[1]:+.2f}, {d[2]:+.2f}]')
        d = pooled(T, preds['+implied points (uses sportsbook lines)', 0.01], new, lo, hi)
        say(f'  adding sportsbook implied points (not shipped) vs new: {d[0]:+.2f}% [{d[1]:+.2f}, {d[2]:+.2f}]')
        say(f"  {'stat':28s}{'n':>6s} {'RMSE new':>9s} {'live':>8s} {'MAE new':>8s} {'live':>8s}  squared error new - live [95%]")
        for key, t in T.items():
            r = scores(t, new[key], old_live[key], lo, hi)
            say(f"  {key:28s}{r['n']:6d} {r['rmse'][0]:9.3f} {r['rmse'][1]:8.3f} {r['mae'][0]:8.3f} {r['mae'][1]:8.3f}  {r['diff'][0]:+.4f} [{r['diff'][1]:+.4f}, {r['diff'][2]:+.4f}]")
        say('  only games with a stat line (the old test population):')
        for name, other in (('live old', old_live),):
            d = [scores(t, new[key], other[key], lo, hi, t.row)['diff'] for key, t in T.items()]
            say(f"  stats better than {name}: {sum(x[0] < 0 for x in d)} of {len(d)}, clearly better {sum(x[2] < 0 for x in d)}, clearly worse {sum(x[1] > 0 for x in d)}")
    open(os.path.join(HERE, 'players_proj_results.txt'), 'w').write('\n'.join(lines) + '\n')


def write_report():
    """The accuracy table on the dashboard: 2025, fitted on earlier seasons only, against a season average."""
    C = cases()
    report = {}
    for key in KEYS:
        t = Table(C, key)
        new, m = t.new(SETS[SHIPPED]), t.season == 2025
        avg = t.X[:, NAMES.index('season_avg')]
        a, b = float(np.abs(new[m] - t.y[m]).mean()), float(np.abs(avg[m] - t.y[m]).mean())
        ra, rb = float(np.sqrt(((new[m] - t.y[m]) ** 2).mean())), float(np.sqrt(((avg[m] - t.y[m]) ** 2).mean()))
        report[key] = dict(n=int(m.sum()), model_mae=round(a, 2), season_avg_mae=round(b, 2), model_rmse=round(ra, 2), season_avg_rmse=round(rb, 2), better=ra < rb)
    old = json.load(open('projection_params.json'))
    old.pop('params', None)
    old.update(tested_on=2025, test=report)
    json.dump(old, open('projection_params.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:] == ['choose'])
    if sys.argv[1:] != ['choose']:
        write_report()
