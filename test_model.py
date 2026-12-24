"""Run: python test_model.py"""
import numpy as np
from model import Engine, load_games, load_params, rate, score, win_prob
from teams import IDX


def game(home, away, margin, neutral=False):
    return dict(home=home, away=away, margin=margin, neutral=neutral)


def test_rate():
    r = rate([game('KC', 'BUF', 10, neutral=True)], k=1e-6, hfa=2)
    assert abs((r[IDX['KC']] - r[IDX['BUF']]) - 10) < 1e-3, r
    r = rate([game('KC', 'BUF', 2)], k=1e-6, hfa=2)
    assert abs(r[IDX['KC']] - r[IDX['BUF']]) < 1e-9, 'winning by exactly home field means equal teams'
    base = np.zeros(len(IDX)); base[IDX['KC']] = 8
    r = rate([], k=6, hfa=2, base=base, carry=0.5)
    assert abs(r[IDX['KC']] - 4) < 1e-9, 'no games yet: rating is the carried share of last season'
    assert abs(win_prob(0, 13) - 0.5) < 1e-12 and win_prob(7, 13) > 0.5


def test_window_engine():
    """Window mode: last season's weeks >= this week count (at window_weight); nothing from last season after week 18."""
    g = lambda s, w, m: dict(season=s, week=w, home='KC', away='BUF', margin=m, neutral=True)
    games = [g(2025, w, 14) for w in range(1, 19)] + [g(2026, w, 0) for w in range(1, 19)]
    e = Engine(games, dict(k=1.0, hfa=0.0, carry=0.6, window=True, window_weight=0.5))
    gap = lambda wk: (lambda r: r[IDX['KC']] - r[IDX['BUF']])(e.ratings(2026, wk))
    assert gap(1) > gap(10) > gap(18) > gap(19) and abs(gap(19)) < 1e-9, [gap(w) for w in (1, 10, 18, 19)]
    r = rate([dict(g(2026, 1, 10), w=0.5)], k=1e-6, hfa=0)
    assert abs(r[IDX['KC']] - r[IDX['BUF']] - 10) < 1e-3, 'a weight changes how much a game counts, not what it says'


def test_beats_home_team_on_2025():
    games = load_games()
    preds = Engine(games, load_params()).walk(2025, first_week=2)
    s = score(preds)
    home = np.mean([g['margin'] > 0 for _, g in preds if g['margin'] != 0])
    assert s['n'] > 250 and s['acc'] > home + 0.03, (s, home)


def test_strength_of_wins():
    from build import strength_of_wins
    from teams import ABBRS
    r = np.zeros(len(ABBRS)); r[IDX['KC']] = 8; r[IDX['MIA']] = -8
    played = [game('KC', 'BUF', -3, neutral=True), game('MIA', 'DEN', -3, neutral=True), game('NYJ', 'DAL', 0, neutral=True),
              game('SF', 'SEA', 7), game('SF', 'LAC', -7)]
    s = strength_of_wins(played, r, hfa=2, sigma=13)
    assert s['BUF']['score'] > s['DEN']['score'] > 0, 'beating a good team is worth more than beating a bad one'
    assert s['KC']['score'] == -0.5 and s['MIA']['score'] == -0.5, 'an even game on a neutral field is a coin flip for an average team'
    assert s['NYJ']['score'] == 0 and s['DAL']['score'] == 0, 'a tie in an even game is worth nothing either way'
    assert s['LAC']['score'] > 0.5 > 1 - win_prob(2, 13), 'a road win is worth more than the same win at home'
    assert s['BUF']['best'][0] == 'KC' and s['SF']['worst'][0] == 'LAC'


def test_grading_uses_last_pick_before_kickoff():
    import json, os, tempfile
    from build import archived_picks, grade_history
    timed = dict(id='g', day='2026-11-08', time='13:00', margin=7)           # kickoff 18:00 UTC
    untimed = dict(id='early', day='2026-11-08', time='', margin=-3)

    def pick(i, m, made=None):
        return dict(id=i, home_margin=m, home_win=0.5 + m / 20, line=-1.0, **({'made': made} if made else {}))

    def graded(*weeks, fixes={}):
        with tempfile.TemporaryDirectory() as d:
            for n, up in enumerate(weeks):
                with open(os.path.join(d, f'2026-w{n:02d}.json'), 'w') as f:
                    json.dump(dict(upcoming=up), f)
            return archived_picks([timed, untimed], d, fixes), grade_history([timed, untimed], d, fixes)
    old = [pick('g', -2, '2026-11-05T12:00:00+00:00')]
    p, r = graded(old, [pick('g', 3, '2026-11-08T17:59:00+00:00')])
    assert p['g']['home_margin'] == 3 and (r['right'], r['wrong'], r['line_wrong']) == (1, 0, 1), (p, r)
    p, r = graded(old, [pick('g', 3, '2026-11-08T18:00:00+00:00')])
    assert p['g']['home_margin'] == -2 and (r['right'], r['wrong']) == (0, 1), 'a pick made at or after kickoff never counts'
    assert graded([pick('g', -2)], [pick('g', 3)])[0]['g']['home_margin'] == 3, 'unstamped picks: the newest file unless corrected'
    p, r = graded([pick('g', 3)], fixes={'g': dict(home_margin=-2, line=1.0)})
    assert p['g']['home_margin'] == -2 and (r['right'], r['line_right']) == (0, 1), 'an unstamped pick changed after kickoff is graded on the correction'
    assert not graded([pick('g', 3)], fixes={'g': None})[0], 'an unstamped pick first shown after kickoff never counts'
    assert graded([pick('g', 3, '2026-11-08T17:59:00+00:00')], fixes={'g': None})[0]['g']['home_margin'] == 3, 'corrections leave stamped picks alone'
    assert archived_picks(load_games())['2026_08_KC_DEN']['line'] == -1.5, 'the line shown before kickoff, not the +1.5 saved after it'
    assert not graded([pick('early', 3, '2026-11-08T16:00:00+00:00')])[0], 'no listed time: the earliest slot counts as kickoff'
    timed['margin'] = 0
    assert graded([pick('g', 3)])[1]['ties'] == 1


def test_sam_pick():
    import multifactor
    sp = multifactor.load()
    c = sp['coef']
    assert set(c) == {'rate', 'home', 'qb', 'miss'}, 'no sportsbook input in the SAM pick'
    assert c['rate'] > 0 and c['home'] > 0 and c['qb'] > 0 and c['miss'] < 0, 'every weight points the right way'
    f = dict(rate=3.0, home=0.0, qb=1.0, miss=-0.5)
    assert abs(multifactor.combine(c, f)[0] + multifactor.combine(c, {k: -v for k, v in f.items()})[0]) < 1e-9, 'neutral site: swapping teams flips the pick'
    m, w = multifactor.with_market(sp, 10.0, 0.0)
    assert 0 < m < 5 and 0.5 < w < 1


if __name__ == '__main__':
    test_rate()
    test_window_engine()
    test_strength_of_wins()
    test_window_engine()
    test_grading_uses_last_pick_before_kickoff()
    test_sam_pick()
    test_beats_home_team_on_2025()
    print('ok')
