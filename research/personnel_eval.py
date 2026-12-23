"""Does counting missing regulars improve the team rating? Method, rejected ideas and sources: research/personnel_2026-12.md.

  python research/personnel_eval.py            # prints and writes research/personnel_results.txt
  python research/personnel_eval.py --write    # also refits rating_params.json with the settings already in it"""
import contextlib, datetime, io, json, os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import bench, ratings_lib as L, teamrate, window_eval as W
from lineup import FIX, Season


def starter_changes():
    """Games where a team starts a quarterback who did not start its previous game (last season's final game before week 1)."""
    g = pd.read_csv(teamrate.ALL_GAMES, usecols=['game_id', 'gameday', 'home_team', 'away_team', 'home_qb_id', 'away_qb_id'])
    last, out = {}, set()
    for r in g.sort_values(['gameday', 'game_id']).itertuples():
        for t, q in ((FIX.get(r.home_team, r.home_team), r.home_qb_id), (FIX.get(r.away_team, r.away_team), r.away_qb_id)):
            if isinstance(q, str):
                if last.get(t, q) != q:
                    out.add(r.game_id)
                last[t] = q
    return out


def without_report(rs, G):
    """The same game rows with absences known only from earlier snap counts, as the page has them until a week's report is out."""
    gone = {}
    for s in sorted({r['season'] for r in rs if r['season'] >= teamrate.FIRST_REPORTS}):
        ss = Season(s, passing=False)
        ss.status = {}
        gone.update({(s, w, t): -sum(ss.missing(t, w).values()) for w in range(1, 19) for t in teamrate.ABBRS})
    at = lambda r, side: gone.get((r['season'], r['week'], G[r['id']][side]), 0.0)
    return [dict(r, f=dict(r['f'], out=at(r, 'home') - at(r, 'away'))) for r in rs]


def main():
    G, changed, sp = bench.games(), starter_changes(), teamrate.load()
    qb, _ = teamrate.qb_values()
    rs = W.build(sp['k'], 0.0, sp['decay'], True, list(G.values()), qb, sp['window_weight'])
    without = [n for n in W.NAMES if n != 'out']
    new, old = (bench.walk_forward(rs, lambda tr: L.fit(tr, names, sp['ridge']), L.pred) for names in (W.NAMES, without))
    early = {r['id']: r for r in without_report(rs, G)}
    tuesday = bench.walk_forward(rs, lambda tr: L.fit(tr, W.NAMES, sp['ridge']), lambda m, te: L.pred(m, [early[r['id']] for r in te]))
    since = lambda p, ids=None: {i: x for i, x in p.items() if G[i]['season'] > teamrate.FIRST_REPORTS and (ids is None or i in ids)}
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        bench.report(new, 'with absences against the live rating, all games')
        bench.report(since(new), 'the same, 2014 on (first season with a fitted weight)')
        bench.report(since(new, changed), 'the same, games where a starting quarterback changed')
        bench.report(since(new), 'with against without absences, same code', old=old)
        bench.report(since(tuesday), 'before the injury report: same weights, absences from snap counts only')
        print('difference by season:', {s: bench.compare(new, bench.baseline(), s, s)['diff'][0] for s in range(teamrate.FIRST_REPORTS + 1, 2027)})
        fit = L.fit([r for r in rs if r['season'] <= bench.LAST], W.NAMES, sp['ridge'])
        print('weights fitted on 2000-24:', {k: round(v, 3) for k, v in fit.items()})
    print(text.getvalue())
    open(os.path.join(HERE, 'personnel_results.txt'), 'w').write(text.getvalue())
    if '--write' in sys.argv:
        P, rr = L.loso(rs, W.NAMES, sp['ridge'], W.TRAIN)
        test = [r for r in rs if r['season'] in L.TEST]
        sigma = float(np.std(P - np.array([r['margin'] for r in rr])))
        sp['test'] = {'SAM rating with absences': dict(cv=L.score(P, rr, sigma), test=L.score(L.pred(fit, test), test, sigma)), **sp['test']}
        sp.update(made=str(datetime.date.today()), coef=fit, hfa=fit['home'], sigma=round(sigma, 2))
        json.dump(sp, open(teamrate.PARAMS, 'w'), indent=1)


if __name__ == '__main__':
    main()
