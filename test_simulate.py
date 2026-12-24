"""Run: python test_simulate.py   (season simulator, tiers and the live scorecard)"""
import time
import numpy as np
import pipeline, simulate as S
from model import load_games
from teams import IDX

REAL = {2021: ('TEN KC BUF CIN LV NE PIT', 'GB TB DAL LA ARI SF PHI'), 2022: ('KC BUF CIN JAX LAC BAL MIA', 'PHI SF MIN TB DAL NYG SEA'),
        2023: ('BAL BUF KC HOU CLE MIA PIT', 'SF DAL DET TB PHI LA GB'), 2024: ('KC BUF BAL HOU LAC PIT DEN', 'DET PHI TB LA MIN WAS GB')}


def season(year, before=99):
    return [dict(g, margin=g['margin'] if g['week'] < before else None) for g in load_games() if g['season'] == year]


def table(results):
    """results: (home, away, home margin)"""
    return S.Table([IDX[h] for h, _, _ in results], [IDX[a] for _, a, _ in results], np.array([[m for _, _, m in results]], float), np.zeros((1, S.N)))


def test_real_seeds():
    for year, seeds in REAL.items():
        g = [x for x in season(year) if x['margin'] is not None]
        t = table([(x['home'], x['away'], x['margin']) for x in g])
        for conf, want in enumerate(seeds):
            assert t.seeds(0, conf) == [IDX[x] for x in want.split()], (year, conf)


def test_tie_break_steps():
    # both 1-1 in the division: BUF won the head-to-head game, MIA has the better point margin
    t = table([('BUF', 'MIA', 1), ('MIA', 'NE', 30), ('NE', 'BUF', 20)])
    assert t.first(0, [IDX['BUF'], IDX['MIA']], False) == IDX['BUF']
    # wild card, three clubs: a sweep counts, one win over one of the others does not
    sweep = [('KC', 'BUF', 3), ('KC', 'CIN', 3), ('LV', 'KC', 3), ('LV', 'KC', 3), ('BUF', 'NE', 9), ('CIN', 'CLE', 9)]
    three = [IDX['KC'], IDX['BUF'], IDX['CIN']]
    assert table(sweep).first(0, three, True) == IDX['KC']
    assert table([sweep[0], *sweep[2:]]).first(0, three, True) != IDX['KC'], 'without the sweep conference record decides'


def test_chances_add_up():
    t0 = time.time()
    r = S.simulate(season(2024, 11), np.zeros(S.N), sims=2000)
    assert abs(r['playoff'].sum() - 14) < 1e-9 and abs(r['division'].sum() - 8) < 1e-9 and abs(r['seed1'].sum() - 2) < 1e-9
    assert abs(r['wins'].sum() - 272) < 1e-6
    assert time.time() - t0 < 10
    done = S.simulate([g for g in season(2024) if g['margin'] is not None], np.zeros(S.N), sims=20)
    assert set(done['playoff']) == {0.0, 1.0} and done['seed1'][IDX['DET']] == 1


def test_strength_and_drift():
    up = np.zeros(S.N); up[IDX['CLE']] = 10
    gl = season(2024, 5)
    a, b = S.simulate(gl, np.zeros(S.N), sims=1500), S.simulate(gl, up, sims=1500)
    assert b['wins'][IDX['CLE']] > a['wins'][IDX['CLE']] + 1.5 and b['playoff'][IDX['CLE']] > a['playoff'][IDX['CLE']]
    spread = lambda **k: (lambda r: (r['wins_hi'] - r['wins_lo']).mean())(S.simulate(gl, np.zeros(S.N), sims=1500, **k))
    assert spread(sd=3.0, drift=2.0) > spread(sd=0.0, drift=0.0), 'uncertain ratings must widen the range of wins'


def test_tiers():
    rows = [dict(rating=x, rating_sd=1.0) for x in (5, 4.5, 3.9, 3.7, 0)]      # a gap of 1.19 is 80% sure when both errors are 1
    assert S.tiers(rows) == [1, 1, 1, 2, 3]
    assert S.tiers([dict(rating=5), dict(rating=2), dict(rating=1.4)]) == [1, 1, 2]


def test_scorecard():
    pick = lambda m, p: dict(week=3, home_margin=m, home_win=p, line=1.0)
    keep = pipeline.build.archived_picks, pipeline.load_games
    pipeline.build.archived_picks = lambda games: dict(a=pick(3, .65), b=pick(-3, .35), c=pick(1, .55), d=pick(7, .75), later=pick(1, .5))
    pipeline.load_games = lambda: [dict(id=i, season=1, margin=m) for i, m in dict(a=7, b=4, c=0, d=10, later=None).items()]
    try:
        s = pipeline.scorecard(1)
    finally:
        pipeline.build.archived_picks, pipeline.load_games = keep
    assert (s['right'], s['wrong'], s['ties']) == (2, 1, 1)
    assert [(b['lo'], b['games'], b['won']) for b in s['bands']] == [(60, 2, 0.5), (70, 1, 1.0)]
    assert s['miss'] == (4 + 7 + 1 + 3) / 4


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn(); print('  passed', name)
    print('ok')
