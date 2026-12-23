"""Last season as a sliding window vs the old fixed prior, for SAM's team ratings (teamrate.py).

  python research/window_eval.py     # prints the comparison, writes research/window_results.txt and
                                     # (with --write) refits rating_params.json with the window

Old: each team starts the season at `carry` x its final rating from last season, worth `k` games, and this season's
games fade 3% a week. Window (Marlon, 2026-12-07): before week w, last season's weeks w..18 plus this season's games,
all counted in full, so one week of last season drops out per week played; after week 18 only this season counts.
Same ridge fit, same games, same yardsticks as research/ratings_eval.py.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import ratings_lib as L
import teamrate
from model import load_games

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = tuple(range(2000, 2025))
SEASONS = range(teamrate.FIRST, 2027)
NAMES = teamrate.FEATURES + ['home']
LAMS = (30, 100, 300, 1000)
VARIANTS = [(k, ww, dec) for k in (6, 9) for ww in (1.0, 0.5) for dec in (1.0, 0.97)]   # (shrink games, weight on last season's games, weekly fade)


def build(k, carry, decay, window, gl, qb, ww=1.0):
    R = teamrate.Ratings(SEASONS, k, carry, decay, window=window, window_weight=ww)
    memo, out = {}, []
    gone = {(s, *k): v for s in {g['season'] for g in gl} for k, v in teamrate.absences(s).items()}
    for g in gl:
        key = (g['season'], g['week'])
        if key not in memo:
            memo[key] = {t: teamrate.derive(f) for t, f in R.features(*key).items()}
        fh, fa = memo[key][g['home']], memo[key][g['away']]
        f = {n: fh[n] - fa[n] for n in teamrate.FEATURES if n not in ('qb', 'out')}
        qh, qa = qb.get(g['id'], (0.0, 0.0))
        f['out'] = gone.get((g['season'], g['week'], g['home']), 0.0) - gone.get((g['season'], g['week'], g['away']), 0.0)
        f['qb'], f['home'] = qh - qa, 0.0 if g['neutral'] else 1.0
        out.append(dict(id=g['id'], season=g['season'], week=g['week'], margin=g['margin'], spread=g['spread'], f=f))
    return out


def evaluate(rs):
    mse, lam = min((float(np.mean((P - np.array([r['margin'] for r in rr])) ** 2)), lam) for lam in LAMS for P, rr in [L.loso(rs, NAMES, lam, TRAIN)])
    P_cv, rr = L.loso(rs, NAMES, lam, TRAIN)
    sigma = float(np.std(P_cv - np.array([r['margin'] for r in rr])))
    train = [r for r in rs if r['season'] in TRAIN]; test = [r for r in rs if r['season'] in L.TEST]
    coef = L.fit(train, NAMES, lam)
    return dict(lam=lam, coef=coef, sigma=sigma, P_cv=P_cv, rr=rr, P_te=L.pred(coef, test), test=test)


def main():
    lines = []
    def say(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); lines.append(s)
    teamrate.ensure_all_games()
    gl = [g for g in load_games(teamrate.ALL_GAMES) if g['margin'] is not None and g['season'] >= 2000]
    qb, _ = teamrate.qb_values()
    live = teamrate.load()
    say(f"{len(gl)} games 2000-2026; train {TRAIN[0]}-{TRAIN[-1]} (leave-one-season-out), frozen test {L.TEST}")
    old = evaluate(build(live['k'], live['carry'], live['decay'], False, gl, qb))
    res = {f"Old: {live['k']}-game prior x {live['carry']}, 3%/wk fade": old}
    best = None
    for k, ww, dec in VARIANTS:
        e = evaluate(build(k, 0.0, dec, True, gl, qb, ww))
        e['cfg'] = (k, ww, dec)
        res[f'Window k{k} last-season x{ww} fade {dec}'] = e
        cv = float(np.mean((e['P_cv'] - np.array([r['margin'] for r in e['rr']])) ** 2))
        if best is None or cv < best[0]:
            best = (cv, e['cfg'], e)
    say('\nRating gap + home field + QB. Lower error is better; winners exclude ties.')
    say(f"{'':40s} | 2000-24 out-of-season: games error winners logloss | 2025-26 frozen: games error winners logloss")
    for nm, e in res.items():
        a, b = L.score(e['P_cv'], e['rr'], e['sigma']), L.score(e['P_te'], e['test'], e['sigma'])
        say(f"{nm:40s} | {a['n']:5d} {a['mse']:7.2f} {100 * a['winners']:5.1f}% {a['log_loss']:.4f} | {b['n']:4d} {b['mse']:7.2f} {100 * b['winners']:5.1f}% {b['log_loss']:.4f}")
    _, (k, ww, dec), w = best
    say(f'\nbest window version: shrink {k} games, last season x{ww}, weekly fade {dec} (ridge {w["lam"]})')
    say('window minus old error (95% interval): 2000-24', L.paired(w['P_cv'], old['P_cv'], w['rr']), ' 2025-26', L.paired(w['P_te'], old['P_te'], w['test']))
    for lo, hi in ((1, 4), (5, 9), (10, 13), (14, 18)):
        ix = [i for i, r in enumerate(w['rr']) if lo <= r['week'] <= hi]
        y = np.array([w['rr'][i]['margin'] for i in ix])
        say(f'  2000-24 weeks {lo:2d}-{hi:2d}: {len(ix):4d} games, error window {np.mean((w["P_cv"][ix] - y) ** 2):.2f} vs old {np.mean((old["P_cv"][ix] - y) ** 2):.2f}')
    if '--write' in sys.argv:
        out = dict(live, made=str(__import__('datetime').date.today()), k=k, carry=0.0, decay=dec, window=True, window_weight=ww, ridge=w['lam'], coef=w['coef'],
                   hfa=w['coef']['home'], sigma=round(w['sigma'], 2),
                   test={'SAM rating, last-season window': dict(cv=L.score(w['P_cv'], w['rr'], w['sigma']), test=L.score(w['P_te'], w['test'], w['sigma'])),
                         'SAM rating, old fixed prior': dict(cv=L.score(old['P_cv'], old['rr'], old['sigma']), test=L.score(old['P_te'], old['test'], old['sigma']))})
        json.dump(out, open(teamrate.PARAMS, 'w'), indent=1)
        say('wrote', teamrate.PARAMS)
    open(os.path.join(HERE, 'window_results.txt'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
