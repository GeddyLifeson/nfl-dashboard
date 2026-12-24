"""Run: python test_ratings.py   (checks for the team ratings, player ratings, tags and all-time lists)"""
import json, os, re
import numpy as np
import pandas as pd
import players, playerrate as pr, teamrate, traits
from teams import ABBRS, IDX

HERE = os.path.dirname(os.path.abspath(__file__))


def test_no_book_inputs():
    """The rating code must never read a betting column or the win-total file."""
    banned = re.compile(r"spread|moneyline|total_line|_odds|wt_ratings|nfelosrs|WT_URL|vegas", re.I)
    for f in ('teamrate.py', 'playerrate.py', 'traits.py', 'alltime.py'):
        code = '\n'.join(l.split('#')[0] for l in open(os.path.join(HERE, f)) if not l.strip().startswith(('"""', '#')))
        code = re.sub(r'""".*?"""', '', code, flags=re.S)
        hit = banned.findall(code)
        assert not hit, (f, hit)
    assert 'pass_oe' in teamrate.COLS and not any(banned.search(c) for c in teamrate.COLS)
    sp = teamrate.load()
    assert sp['book_inputs'] == 'none' and not any(banned.search(k) for k in sp['coef'])


def test_solve_recovers_known_teams():
    """Two made-up buckets where KC's offense is +5 and BUF's defense allows +3: the solver must find them."""
    rng = np.random.default_rng(0); rows = []
    for g in range(400):
        a, b = rng.choice(len(ABBRS), 2, replace=False)
        for o, d, h in ((a, b, 1.0), (b, a, -1.0)):
            v = 20 + 1.0 * h + (5 if ABBRS[o] == 'KC' else 0) + (3 if ABBRS[d] == 'BUF' else 0)
            rows.append(dict(team=ABBRS[o], opp=ABBRS[d], home=h, x=v, y=2 * v))
    tg = pd.DataFrame(rows)
    o, d = teamrate.solve(tg, np.ones(len(tg)), k=1e-6, cats=['x', 'y'])
    assert abs(o[IDX['KC'], 0] - o[:, 0].mean() - 5 * 31 / 32) < 0.05, o[IDX['KC']]
    assert abs(d[IDX['BUF'], 0] - d[:, 0].mean() - 3 * 31 / 32) < 0.05
    assert np.allclose(o[:, 1], 2 * o[:, 0], atol=1e-6), 'buckets are solved independently and linearly'
    # with no games, a team is exactly its prior
    po = np.zeros((len(ABBRS), 1)); po[IDX['KC']] = 4.0
    o, _ = teamrate.solve(tg.iloc[:0], [], po, np.zeros_like(po), k=9, cats=['x'])
    assert abs(o[IDX['KC'], 0] - 4.0) < 1e-9


def test_team_points_add_up():
    sp = teamrate.load(); rng = np.random.default_rng(1)
    feats = {t: dict({p + c: float(rng.normal()) for c in teamrate.CATS for p in ('o_', 'd_')}) for t in ABBRS}
    qb = {t: float(rng.normal()) for t in ABBRS}
    pts = teamrate.team_points(feats, sp, qb)
    assert abs(sum(v['rating'] for v in pts.values())) < 1e-9, 'ratings average zero'
    for t, v in pts.items():
        assert abs(sum(v['parts'].values()) - v['rating']) < 1e-9, 'parts add up to the rating'
    # a better quarterback can only raise the rating, by the fitted weight
    qb2 = dict(qb); qb2['KC'] += 32.0 / 31
    assert abs(teamrate.team_points(feats, sp, qb2)['KC']['rating'] - pts['KC']['rating'] - sp['coef']['qb']) < 1e-6
    assert sp['coef']['qb'] > 0 and 1.0 < sp['hfa'] < 3.5 and 12 < sp['sigma'] < 15
    assert teamrate.ovr(0) == 78 and teamrate.ovr(50) == 99 and teamrate.ovr(-50) == 60


def test_every_part_points_the_right_way():
    """Being better at anything, on either side of the ball, must never lower the rating or its own part."""
    sp = teamrate.load(); zero = {p + c: 0.0 for c in teamrate.CATS for p in ('o_', 'd_')}
    base = teamrate.team_points({t: dict(zero) for t in ABBRS}, sp)['KC']['rating']
    for k, part in (('o_pass', 'Offense'), ('d_pass', 'Defense'), ('o_rush', 'Offense'), ('d_rush', 'Defense'), ('o_int', 'Offense'), ('d_int', 'Defense'), ('o_ptc', 'Offense'), ('d_ptc', 'Defense'),
                    ('o_punt', 'Special teams'), ('d_punt', 'Special teams'), ('d_ko', 'Special teams'), ('d_pen_o', 'Penalties'), ('o_pen_d', 'Penalties')):
        v = teamrate.team_points({t: dict(zero, **({k: 5.0} if t == 'KC' else {})) for t in ABBRS}, sp)['KC']
        assert v['rating'] > base and v['parts'][part] > 0, k
    assert all(sp['coef']['o_' + c] == sp['coef']['d_' + c] for c in teamrate.SHARED)


def test_rank_ranges():
    """A team far ahead is always first; two teams a hair apart share a range; no error measured, no ranges."""
    power = [dict(rating=r, rating_sd=1.0) for r in (20.0, 3.0, 2.9, -20.0)]
    teamrate.rank_ranges(power)
    assert (power[0]['rank_lo'], power[0]['rank_hi']) == (1, 1) and (power[3]['rank_lo'], power[3]['rank_hi']) == (4, 4)
    assert (power[1]['rank_lo'], power[1]['rank_hi']) == (2, 3) == (power[2]['rank_lo'], power[2]['rank_hi'])
    bare = [dict(rating=1.0, rating_sd=None)]
    teamrate.rank_ranges(bare)
    assert 'rank_lo' not in bare[0] and set(teamrate.load()['sd_by_week']) == {str(w) for w in range(1, 19)}


def test_missing_regulars_lower_the_rating():
    sp = teamrate.load()
    feats = {t: {p + c: 0.0 for c in teamrate.CATS for p in ('o_', 'd_')} for t in ABBRS}
    healthy, hurt = (teamrate.team_points(feats, sp, {}, out)['KC'] for out in ({}, {'KC': -32.0 / 31}))
    assert sp['coef']['out'] > 0 and abs(healthy['rating'] - hurt['rating'] - sp['coef']['out']) < 1e-9
    assert teamrate.absences(2012) == {}, 'no snap counts before 2013'

    class Fake(teamrate.Season):
        def __init__(self, season, passing=True):
            assert not passing
            star, back = ('T', 1.0, 'Star Tackle'), ('G', 1.0, 'Other Guard')
            self.snaps = {('KC', w): {'star': star, 'other': back} for w in (1, 2, 3)}
            self.snaps[('KC', 4)] = {'other': back}
            self.status = {('KC', 4): {'star': 'Out'}, ('KC', 5): {}}
            self.cleared = {('KC', 6): {'star': True}}
    real, teamrate.Season = teamrate.Season, Fake
    try:
        gone = teamrate.absences.__wrapped__(2026, (4, 5, 6, 19))
    finally:
        teamrate.Season = real
    assert gone[(4, 'KC')] == -1.0 and gone[(4, 'BUF')] == 0.0
    assert -0.7 < gone[(5, 'KC')] < -0.6, 'three of four games played, and a regular who missed the last game'
    assert -0.08 < gone[(6, 'KC')] < -0.07, 'the same regular after a full practice with no game status is expected to play'
    assert not any(w == 19 for w, _ in gone), 'nobody is missing once the season is over'


def test_partly_played_week():
    """After the Thursday game, teams yet to play are scored for this week and its report, the others for their next game."""
    def sched(*games):
        return pd.DataFrame([dict(season=2026, week=w, home_team=h, away_team=a, home_score=s) for w, h, a, s in games])
    thursday = sched((8, 'KC', 'BUF', 20.0), (8, 'LAR', 'SF', None), (9, 'LAR', 'KC', None), (9, 'NYJ', 'SF', None), (10, 'BUF', 'NYJ', None))
    now, prev = teamrate.game_weeks(thursday, 2026, 8, unplayed=True), teamrate.game_weeks(thursday, 2026, 8)
    assert now == {'KC': 9, 'BUF': 10, 'LA': 8, 'SF': 8, 'NYJ': 9} and prev == {'KC': 8, 'BUF': 8, 'LA': 8, 'SF': 8, 'NYJ': 9}
    real, asked = teamrate.absences, []
    teamrate.absences = lambda season, weeks: asked.append(weeks) or {(w, t): -float(w) for w in weeks if w <= 18 for t in ABBRS}
    try:
        now, prev = teamrate.live_absences(thursday, 2026, 8)
        assert (now['SF'], now['KC'], now['BUF']) == (-8.0, -9.0, -10.0) and (prev['SF'], prev['KC']) == (-8.0, -8.0)
        last = sched((18, 'KC', 'BUF', 20.0), (18, 'LAR', 'SF', None))
        now, _ = teamrate.live_absences(last, 2026, 18)
        assert (now['SF'], now['KC']) == (-18.0, 0.0), 'week 18 still counts for teams yet to play'
        now, _ = teamrate.live_absences(last.assign(home_score=20.0), 2026, 18)
        assert set(now.values()) == {0.0}, 'nobody is missing once the season is over'
    finally:
        teamrate.absences = real
    assert asked == [(8, 9, 10), (18,), (18,)]


def test_unknown_starter_is_a_backup():
    """A starter with no history gets the backup level, not the average of the quarterback he replaces."""
    path = os.path.join(HERE, 'data', 'games.csv')
    first = int(pd.read_csv(path).season.max()) - 1
    _, now = teamrate.qb_values(path, first=first, qb_override={'KC': 'nobody', 'SF': 'no one'})
    assert abs(now['KC'] - now['SF']) < 1e-12 and now['KC'] < 0


def test_shrinkage_and_scales():
    t = pd.DataFrame(dict(n=[10.0, 100.0], d=[10.0, 1000.0]))
    r, mu = pr.rate(t, 'n', 'd', 100.0, 0.2)
    assert abs(r[0] - (10 + 20) / 110) < 1e-12 and abs(r[1] - 120 / 1100) < 1e-12
    assert r[0] < 1.0 and abs(r[0] - 0.2) < abs(1.0 - 0.2), 'a small sample is pulled most of the way to average'
    assert pr.ovr(0) == 72 and pr.ovr(9) == 99 and pr.ovr(-9) == 45 and pr.attr_score(0) == 70
    P = pr.load()
    for pos in pr.POSITIONS:
        pp = P['pos'][pos]
        assert pp['value_sd'] > 0 and all(v > 0 for v in pp['m'].values()), pos
    assert P['pos']['QB']['m']['int'] > P['pos']['QB']['m']['sack'], 'interception rate takes longer to trust than sack rate'
    assert P['pos']['QB']['repl'] < P['pos']['QB']['eff_mean'], 'bench QBs are worse than the average starter'


def test_likely_ranks():
    best, worst = pr.likely_ranks([3.0, 1.0, 0.95], [16, 16, 16], dict(unc=[0.04, 8]))
    assert list(best) == [1, 2, 2] and list(worst) == [1, 3, 3], 'a clear leader is certain, a near-tie is not'
    few, many = (pr.likely_ranks(np.linspace(2, 0, 20), [g] * 20, dict(unc=[1.0, 8])) for g in (2, 200))
    assert (few[1] - few[0]).sum() > (many[1] - many[0]).sum(), 'more games, narrower ranges'
    value = np.linspace(2, 0, 30)
    best, worst = pr.likely_ranks(value, [8] * 30, dict(unc=[4.0, 8]))
    assert all(best[i] <= i + 1 <= worst[i] for i in range(30)), 'the range holds the shown rank'


def test_no_wrong_way_defender_weights():
    P = pr.load()
    for pos in ('EDGE', 'DL', 'LB', 'CB', 'S'):
        assert min(P['pos'][pos]['line'][1:]) >= 0, (pos, 'a play or a snap never lowers a defender', P['pos'][pos]['line'])


def test_defender_value_uses_snap_share():
    P = pr.load()
    for pos in ('EDGE', 'DL', 'LB', 'CB', 'S'):
        events = pr.SPEC[pos]['events']
        q = pd.DataFrame({pr.EV_COL[e]: [2.0, 2.0] for e in events} | {'games': [6.0, 6.0]}, index=['starter', 'backup'])
        x = pd.DataFrame({'r_' + e: [0.0, 0.0] for e in events} | {'snap': [0.9, 0.3], 'snap_prior': [0.9, 0.3]}, index=q.index)
        v = pr.defense_value_from(q, pos, P['pos'][pos], x)
        assert v[0] > v[1], (pos, 'the same plays from a player who is on the field more are worth more going forward')


def test_projections_are_fitted_and_sane():
    line = players.fit_line(np.array([[1.0], [2.0], [3.0], [4.0]]), [2.0, 4.0, 6.0, 8.0], ridge=1e-9)
    assert abs(players.predict(line, [5.0]) - 10) < 1e-6 and players.predict(line, [-9.0]) == 0.0
    coef = json.load(open(os.path.join(HERE, 'projection_params.json')))['coef']
    assert set(coef) == {f'{p} {k}' for p in players.PROJ for k in players.PROJ[p]}
    game = lambda w, team, k: dict(id='a', name='A Back', pos='RB', week=w, team=team, opp='BUF', snap=0.6,
                                   **{s: float(k) if s in ('carries', 'targets') else 10.0 * k for s in players.STATS})
    C = dict(players={'a': [game(1, 'KC', 1), game(2, 'KC', 1), game(3, 'KC', 50)]},
             teams={('KC', w): dict.fromkeys(players.STATS, 100.0) for w in (1, 2, 3)}, prev={}, rows=[], opp={},
             means={('RB', k): 1.0 for k in players.PROJ['RB']}, eff={('RB', k): 1.0 for k in players.PROJ['RB']})
    before = players.features(C, 'a', 'RB', 'KC', 'BUF', 3)
    C['players']['a'][2] = game(3, 'KC', 1)
    assert players.features(C, 'a', 'RB', 'KC', 'BUF', 3) == before, 'the game being projected must not be an input'
    assert players.features(C, 'a', 'RB', 'KC', 'BUF', 2) is None, 'two earlier games are needed'


def test_tags():
    a = dict(EFF=1.2, RUN=1.5, DEEP=0.0, SAFE=0.0, ACC=0.0, PKT=0.0)
    names = [n for n, _ in traits.player('QB', a, everything=True)]
    assert names == ['Playmaker', 'Dual-threat'], names
    assert len(traits.player('QB', a)) <= 2
    kept = traits.keep()
    for pos, rules in traits.PLAYER.items():
        assert set(kept.get(pos, [])) <= {n for n, _, _ in rules}, pos
    assert set(kept['TEAM']) <= {n for n, _, _ in traits.TEAM}
    z = {k: 0.0 for k in teamrate.TRAIT_KEYS + ['proe']}
    assert traits.team(z) == [] and traits.team(dict(z, proe=1.5), everything=True)[0][0] == 'Pass-first offense'


def test_alltime_file():
    path = os.path.join(HERE, 'site', 'alltime.json')
    if not os.path.exists(path):
        return
    a = json.load(open(path))
    ts = a['team_seasons']
    assert a['first'] == 1999 and len(ts) > 850 and ts[0]['rating'] >= ts[1]['rating']
    assert [r['rank'] for r in ts[:3]] == [1, 2, 3]
    for s in (2005, 2015):                                   # each completed season's ratings average about zero
        v = [r['rating'] for r in ts if r['season'] == s]
        assert len(v) == 32 and abs(np.mean(v)) < 0.1, (s, np.mean(v))
    best = {(r['season'], r['abbr']) for r in ts[:25]}
    assert (2007, 'NE') in best, 'the 16-0 Patriots should be near the top'
    assert (2008, 'DET') in {(r['season'], r['abbr']) for r in ts[-25:]}, 'the 0-16 Lions should be near the bottom'
    for pos in pr.POSITIONS:
        assert len(a['player_seasons'][pos]) >= 50 and len(a['player_careers'][pos]) >= 50, pos
        z = [r['z'] for r in a['player_seasons'][pos]]
        assert z == sorted(z, reverse=True)


def test_alltime_adds_this_season():
    """The refresh adds the running season to the stored ones and leaves those alone."""
    base, a = json.load(open(os.path.join(HERE, 'alltime_base.json'))), json.load(open(os.path.join(HERE, 'site', 'alltime.json')))
    g = pd.read_csv(os.path.join(HERE, 'data', 'games.csv')); g = g[g.home_score.notna()]
    assert a['last'] == g.season.max() and base['last'] <= a['last']
    now = [r for r in a['team_seasons'] if r['season'] == a['last']]
    assert sum(sum(map(int, r['record'].split('-'))) for r in now) == 2 * (g.season == a['last']).sum(), 'every game played so far is counted'
    strip = lambda rows: sorted((r['season'], r['abbr'], r['record'], r['rating']) for r in rows if r['season'] <= base['last'])
    assert strip(a['team_seasons']) == strip(base['team_seasons'])


def test_last_weeks_quarterbacks():
    """Last week's ranking takes who started then, or before a bye, and none of that week's results."""
    row = lambda w, h, a, hq, aq, s: dict(season=2026, week=w, home_team=h, away_team=a, home_qb_id=hq, away_qb_id=aq, home_score=s)
    sched = pd.DataFrame([row(7, 'KC', 'LAR', 'k1', 'r1', 20.0), row(8, 'KC', 'SF', 'k2', 's1', 17.0), row(9, 'KC', 'LAR', 'k3', 'r3', None)])
    old, qb = teamrate.before_week(sched, 2026, 8)
    assert qb == {'KC': 'k2', 'LA': 'r1', 'SF': 's1'}
    assert list(old.home_score.notna()) == [True, False, False] and list(sched.home_score.notna()) == [True, True, False]


def test_last_season_window():
    """The owner's rule: one week of last season drops out per week played; before week 1 all of it, after week 18 none."""
    prev = pd.DataFrame(dict(week=list(range(1, 19)), team='KC', opp='BUF'))
    assert len(teamrate.last_season_window(prev, 1)) == 18
    assert list(teamrate.last_season_window(prev, 2).week) == list(range(2, 19))
    assert list(teamrate.last_season_window(prev, 18).week) == [18]
    assert len(teamrate.last_season_window(prev, 19)) == 0
    assert len(teamrate.last_season_window(None, 5)) == 0
    sp = teamrate.load()
    assert sp.get('window') is True and 0 < sp.get('window_weight', 1.0) <= 1.0 and sp['carry'] == 0.0


def test_window_ratings_use_this_season_only_after_week_18():
    """With the window on, a rating after week 18 must not move when last season's games change."""
    def tg(season, kc_edge):
        rows = []
        for w in range(1, 19):
            hk = 1.0 if w % 2 else -1.0                                   # KC at home every other week
            for o, d, h in (('KC', 'BUF', hk), ('BUF', 'KC', -hk)):
                rows.append(dict(game_id=f'{season}_{w}', week=w, team=o, opp=d, home=h, x=kc_edge if o == 'KC' else 0.0, season=season))
        return pd.DataFrame(rows)
    out = []
    for edge25 in (0.0, 10.0):
        R = teamrate.Ratings([], k=1.0, decay=1.0, cats=['x'], window=True, window_weight=0.5)
        R.tg = {2025: tg(2025, edge25), 2026: tg(2026, 2.0)}
        out.append((R.at(2026, 19)[0][IDX['KC'], 0], R.at(2026, 1)[0][IDX['KC'], 0], R.at(2026, 10)[0][IDX['KC'], 0]))
    assert abs(out[0][0] - out[1][0]) < 1e-9, 'after week 18 only this season counts'
    assert out[1][1] > out[0][1] + 1, 'before week 1 last season counts'
    assert 0 < out[1][2] - out[0][2] < out[1][1] - out[0][1], 'mid-season last season counts less than in the preseason'


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn(); print('  passed', name)
    print('ok')
