"""Backtest of simulate.py: chances given at a midseason week against what happened.

  python research/simulate_eval.py fit     # rating error, drift and game noise from 2004-14
  python research/simulate_eval.py         # calibration and Brier scores 2015-24 -> research/simulate_results.txt

Walk-forward: the rating weights for a season are fitted on earlier seasons only, and the ratings use only games before
the checkpoint week. The outcomes are the real playoff fields from the nflverse schedule (cache/schedule.csv)."""
import csv, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import bench
import ratings_lib as L
import simulate as S
import teamrate
import window_eval as W
from lineup import FIX
from model import load_games
from teams import ABBRS, IDX

NAMES = ['o_drop', 'd_drop', 'o_rush', 'd_rush', 'o_succ', 'd_succ', 'o_int', 'd_int', 'o_pts', 'd_pts', 'o_cap', 'd_cap', 'o_st', 'n_pen', 'qb', 'home']
CACHE = os.path.join(HERE, '..', 'cache', 'sim_ratings.pkl')
SCHEDULE = os.path.join(HERE, '..', 'cache', 'schedule.csv')
FIT, TEST, WEEKS = range(2004, 2015), range(2015, 2025), (5, 9, 11, 14)      # a checkpoint of 11 means after week 10


def ratings():
    """{(season, week): (rating of every team, home edge)} for every checkpoint week."""
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, 'rb'))
    gl = list(bench.games().values())
    qb, _ = teamrate.qb_values()
    rs = W.build(9, 0.0, 0.97, True, gl, qb, 0.5)
    R = teamrate.Ratings(range(teamrate.FIRST, 2025), 9, 0.0, 0.97, window=True, window_weight=0.5)
    out = {}
    for s in (*FIT, *TEST):
        coef = L.fit([r for r in rs if r['season'] < s], NAMES, 300)
        season = sorted((g for g in gl if g['season'] == s), key=lambda g: g['week'])
        for w in WEEKS:
            level = {}                                            # QB value going into the team's next game
            for g in season:
                if g['week'] >= w:
                    level.setdefault(g['home'], qb[g['id']][0]); level.setdefault(g['away'], qb[g['id']][1])
            f = {t: dict(teamrate.derive(x), qb=level[t]) for t, x in R.features(s, w).items()}
            v = np.array([sum(c * f[t][n] for n, c in coef.items() if n != 'home') for t in ABBRS])
            out[s, w] = (v - v.mean(), coef['home'])
    pickle.dump(out, open(CACHE, 'wb'))
    return out


def fit(R, seasons=FIT):
    """How wrong a rating is (sd), how fast teams drift and how noisy one game is, from how a team's misses move together."""
    pairs, sq, xy = [], [], []
    for (s, w), (v, hfa) in R.items():
        if s not in seasons:
            continue
        miss = {t: [] for t in ABBRS}
        for g in bench.games().values():
            if g['season'] == s and g['week'] >= w:
                gap = v[IDX[g['home']]] - v[IDX[g['away']]]
                e = g['margin'] - gap - (0 if g['neutral'] else hfa)
                miss[g['home']].append((g['week'], e, g['away'])); miss[g['away']].append((g['week'], -e, g['home']))
                sq.append((g['week'] - w, e * e)); xy.append((g['week'] - w, gap, e + gap))
        for m in miss.values():
            for i in range(len(m)):
                for j in range(i):
                    if m[i][2] != m[j][2]:
                        pairs.append((min(m[i][0], m[j][0]) - w, m[i][1] * m[j][1], s))
    p, q, z = np.array(pairs), np.array(sq), np.array(xy)
    print(f'{len(p)} pairs of games by one team; covariance of its misses = squared rating error at the earlier game')
    for lo, hi in ((0, 2), (3, 5), (6, 12)):
        a, b, c = (x[(x[:, 0] >= lo) & (x[:, 0] <= hi)] for x in (p, q, z))
        print(f'  {lo:2d}-{hi:2d} weeks ahead: covariance {a[:, 1].mean():6.2f}  mean squared miss {b[:, 1].mean():6.1f}  slope of margin on rating gap {np.polyfit(c[:, 1], c[:, 2], 1)[0]:.3f}')
    cov, per_season = p[:, 1].mean(), [p[p[:, 2] == s, 1].mean() for s in seasons]
    slope, at0 = np.polyfit(p[:, 0], p[:, 1], 1)
    print(f'covariance overall {cov:.2f} (per season {np.round(per_season, 1).tolist()}); line {at0:.2f} + {slope:.2f} a week')
    print(f'rating sd {np.sqrt(max(cov, 0)):.2f}; one-game noise {np.sqrt(q[:, 1].mean() - 2 * cov):.2f}')


def fields():
    """{season: (playoff teams, teams with a bye, division winners)} from the real bracket."""
    out = {}
    fx = lambda t: IDX[FIX.get(t, t)]
    rows = [r for r in csv.DictReader(open(SCHEDULE)) if int(r['season']) >= 2002]
    for s in sorted({int(r['season']) for r in rows}):
        wc = [(fx(r['away_team']), fx(r['home_team'])) for r in rows if int(r['season']) == s and r['game_type'] == 'WC']
        dv = {fx(t) for r in rows if int(r['season']) == s and r['game_type'] == 'DIV' for t in (r['home_team'], r['away_team'])}
        if wc and dv:
            played = {t for g in wc for t in g}
            out[s] = (played | dv, dv - played, {h for _, h in wc} | (dv - played), set(wc))
    return out


def check_seeding():
    """Seed the finished seasons from their real results and compare with the bracket that was played."""
    bad = []
    F = fields()
    for s, (_, byes, winners, wc) in F.items():
        gl = [g for g in load_games(teamrate.ALL_GAMES) if g['season'] == s and g['margin'] is not None]
        t = S.Table([IDX[g['home']] for g in gl], [IDX[g['away']] for g in gl], np.array([[g['margin'] for g in gl]], float), np.zeros((1, S.N)))
        spots, nbye = (7, 1) if s >= 2020 else (6, 2)
        got_wc, got_bye = set(), set()
        for c in (0, 1):
            o = t.seeds(0, c, spots)
            got_bye |= set(o[:nbye])
            got_wc |= {(o[spots - 1 - i], o[nbye + i]) for i in range(4 - nbye)}
        if got_wc != wc or got_bye != byes:
            bad.append((s, sorted((ABBRS[a], ABBRS[b]) for a, b in got_wc ^ wc)))
    return len(F), bad


def interval(d, season):
    """Mean with a 95% interval, resampling whole seasons."""
    season = np.asarray(season)
    by = np.array([d[season == s].mean() for s in np.unique(season)])
    b = by[np.random.default_rng(1).integers(0, len(by), (4000, len(by)))].mean(1)
    return f'{d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]'


def forecasts(R, seasons, week, sims=4000, **kw):
    """Rows of (season, chance from the ratings, chance from records alone, now in a playoff place, made it) for all three outcomes."""
    F, out = fields(), {k: [] for k in ('playoff', 'division', 'bye')}
    wins = []
    for s in seasons:
        season = [g for g in bench.games().values() if g['season'] == s]
        gl = [dict(g, margin=g['margin'] if g['week'] < week else None) for g in season]
        spots, byes = (7, 1) if s >= 2020 else (6, 2)
        v, hfa = R[s, week]
        a = S.simulate(gl, v, hfa=hfa, sims=sims, spots=spots, byes=byes, **kw)
        b = S.simulate(gl, np.zeros(S.N), sd=0.0, hfa=0.0, sims=sims, spots=spots, byes=byes, drift=0.0)     # every remaining game a coin toss
        now = [g for g in gl if g['margin'] is not None]
        t = S.Table([IDX[g['home']] for g in now], [IDX[g['away']] for g in now], np.array([[g['margin'] for g in now]], float), np.zeros((1, S.N)))
        order = [t.seeds(0, c, spots) for c in (0, 1)]
        holds = dict(playoff={x for o in order for x in o}, division={x for o in order for x in o[:4]}, bye={x for o in order for x in o[:byes]})
        real = dict(playoff=F[s][0], division=F[s][2], bye=F[s][1])
        for k in out:
            out[k] += [(s, a[k][i], b[k][i], i in holds[k], i in real[k]) for i in range(S.N)]
        final = np.zeros(S.N)
        for g in season:
            final[IDX[g['home']]] += (g['margin'] > 0) + 0.5 * (g['margin'] == 0); final[IDX[g['away']]] += (g['margin'] < 0) + 0.5 * (g['margin'] == 0)
        wins += list(zip([s] * S.N, a['wins'], b['wins'], final, a['wins_lo'], a['wins_hi']))
    return {k: np.array(v, float) for k, v in out.items()}, np.array(wins, float)


def main():
    lines = []
    def say(*a):
        x = ' '.join(map(str, a)); print(x, flush=True); lines.append(x)
    n, bad = check_seeding()
    say(f'Seeding real results: {n - len(bad)} of {n} real brackets since 2002 reproduced exactly' + (f'; different: {bad}' if bad else ''))
    R = ratings()
    say(f'\nSimulator: rating sd {S.RATING_SD}, drift {S.DRIFT} a week, game noise {S.SIGMA_GAME} (set on 2004-14). Tested on 2015-24, 320 team seasons per row.')
    say('Brier score, lower is better. Records only = every remaining game is a coin toss. Current place = how often teams holding the spot kept it in 2004-14.')
    pool = []
    for w in WEEKS:
        old, _ = forecasts({k: v for k, v in R.items()}, FIT, w, sims=200)
        new, wins = forecasts(R, TEST, w)
        for k, x in new.items():
            held = {h: old[k][old[k][:, 3] == h, 4].mean() for h in (0, 1)}
            y, place = x[:, 4], np.where(x[:, 3] == 1, held[1], held[0])
            a, b, c = ((p - y) ** 2 for p in (x[:, 1], x[:, 2], place))
            say(f'after week {w - 1:2d} {k:8s} simulator {a.mean():.4f}  records only {b.mean():.4f}  current place {c.mean():.4f}   minus records {interval(a - b, x[:, 0])}'
                f'   2015-18 {(a - b)[x[:, 0] < 2019].mean():+.4f}  2019-24 {(a - b)[x[:, 0] >= 2019].mean():+.4f}   minus place {interval(a - c, x[:, 0])}')
        e, f = np.abs(wins[:, 1] - wins[:, 3]), np.abs(wins[:, 2] - wins[:, 3])
        inside = np.mean((wins[:, 3] >= wins[:, 4]) & (wins[:, 3] <= wins[:, 5]))
        say(f'after week {w - 1:2d} final wins missed by {e.mean():.2f}, records only {f.mean():.2f}, difference {interval(e - f, wins[:, 0])}; 10-90 range held the real total {inside:.0%} of the time')
        pool.append(new['playoff'])
        if w == 11:
            say('  playoff chances after week 10:', '; '.join(f'{lo}-{hi}%: {m.sum()} teams, said {x[m, 1].mean():.0%}, made it {x[m, 4].mean():.0%}'
                for x in [new['playoff']] for lo, hi in ((0, 5), (5, 20), (20, 40), (40, 60), (60, 80), (80, 95), (95, 100))
                for m in [(x[:, 1] * 100 >= lo) & (x[:, 1] * 100 < hi + (hi == 100))] if m.any()))
    x = np.concatenate(pool)
    say('\nPlayoff calibration, all four checkpoints together (the same team appears four times):')
    for lo in range(0, 100, 10):
        m = (x[:, 1] * 100 >= lo) & (x[:, 1] * 100 < lo + 10 + (lo == 90))
        say(f'  {lo:2d}-{lo + 10}%: {m.sum():4d} forecasts, average {x[m, 1].mean():.1%}, made it {x[m, 4].mean():.1%}')
    open(os.path.join(HERE, 'simulate_results.txt'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    fit(ratings()) if sys.argv[1:] == ['fit'] else main()
