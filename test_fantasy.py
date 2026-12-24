"""Checks for the fantasy scoring and ridge helper. Run: python test_fantasy.py"""
import numpy as np
import fantasy, fantasy_kdst, fantasy_league

row = {k: '0' for k in ['passing_yards', 'passing_tds', 'passing_interceptions', 'passing_2pt_conversions', 'rushing_yards',
                        'rushing_tds', 'rushing_2pt_conversions', 'receptions', 'receiving_yards', 'receiving_tds',
                        'receiving_2pt_conversions', 'special_teams_tds', 'sack_fumbles_lost', 'rushing_fumbles_lost',
                        'receiving_fumbles_lost']}
row.update(passing_yards='300', passing_tds='2', passing_interceptions='1', rushing_yards='20', receptions='0')
assert abs(fantasy.points(row, fantasy.SCORING['league']) - (12 + 8 - 1 + 2)) < 1e-9
wr = dict(row, passing_yards='0', passing_tds='0', passing_interceptions='0', rushing_yards='0', receptions='6',
          receiving_yards='80', receiving_tds='1', receiving_fumbles_lost='1')
assert abs(fantasy.points(wr, fantasy.SCORING['league']) - (6 + 8 + 6 - 2)) < 1e-9
assert abs(fantasy.points(wr, fantasy.SCORING['half']) - (3 + 8 + 6 - 2)) < 1e-9
assert fantasy_kdst.allow_pts(0) == 10 and fantasy_kdst.allow_pts(17) == 1 and fantasy_kdst.allow_pts(40) == -4
X = np.random.RandomState(0).randn(200, 3)
y = X @ np.array([1.0, -2.0, 0.5]) + 3
assert np.abs(fantasy.Ridge(1e-6).fit(X, y).predict(X) - y).max() < 1e-6
# a muffed punt is only in the total; an offensive fumble recovered for a touchdown counts
assert abs(fantasy.points(dict(wr, fumbles_lost_total='2', fumble_recovery_tds='1'), fantasy.SCORING['league']) - (6 + 8 + 6 - 4 + 6)) < 1e-9

# a locked starter keeps his slot, a locked bench player can't come in, FLEX takes the best leftover
P = lambda i, pos, proj, played=False: {'id': i, 'pos': pos, 'proj': proj, 'played': played}
roster = [P('a', 'RB', 5, True), P('b', 'RB', 20), P('c', 'RB', 12), P('d', 'WR', 9), P('e', 'RB', 30, True)]
got = fantasy_league.best_lineup(['RB', 'WR', 'FLEX'], roster, ['c', 'd', 'a'])
assert [(s, p['id']) for s, p in got] == [('RB', 'b'), ('WR', 'd'), ('FLEX', 'a')]

# teammates: one listed Out and one who missed the last game unlisted are both counted as sitting out
d = object.__new__(fantasy.Data)
g = lambda w, t: {'season': 2024, 'week': w, 'team': 'KC', 'targets': t, 'carries': 0.0, 'att': 0.0}
d.hist = {'me': [g(1, 4), g(2, 4)], 'out': [g(1, 6), g(2, 6)], 'gone': [g(1, 8)], 'in': [g(2, 12)]}
d.meta = {k: (k, 'WR') for k in d.hist}
d.roster = {(2024, 'KC'): set(d.hist)}
d.played = {(2024, 'KC'): {1, 2}}
d.status = {(2024, 3, 'out'): 'Out'}
t = d.teammates(2024, 3, 'KC', 'me')
assert (t['gone_targets'], t['depth'], t['share']) == (14.0, 1.0, 0.25)

pred = np.linspace(0, 20, 600)
b = {'band': fantasy.fit_band(pred, pred + np.tile([-5.0, 0.0, 5.0], 200))}
lo, hi = fantasy.band(b, 10.0)
assert lo < 6 and hi > 14
# rest-of-season waivers: sidelined players are neither offered nor counted as the weakest, Out costs this week
Q = lambda n, ros, status='', left=2, pos='WR': {'name': n, 'pos': pos, 'ros': ros, 'games_left': left, 'status': status,
                                                  'opp': 'vs X', 'played': False}
got = fantasy_league.ros_list([Q('ir', 14.7, 'IR'), Q('out', 10, 'Out'), Q('fit', 8), Q('done', 30, 'Out', 1)],
                              [Q('mine', 6), Q('hurt', 1, 'PUP')])['WR']
assert [(p['name'], p['games_left'], p['total'], p['upgrade']) for p in got] == [('fit', 2, 16, True), ('out', 1, 10, False)]

# week 1 with no announced starter: last season's last passer is the starter
d = object.__new__(fantasy.Data)
d.games = {(2024, 1, 'KC'): {'opp': 'BUF', 'home': 1.0, 'implied': 24.0, 'outdoor': True, 'qb': ''}}
h = {'season': 2023, 'week': 18, 'team': 'KC', 'opp': 'LV', 'pos': 'QB', 'pts': 20.0, 'targets': 0.0, 'carries': 3.0,
     'att': 30.0, 'tshare': 0.0, 'ashare': 0.0, 'snap': 1.0, 'epa': 3.0, 'pass_epa': 3.0}
d.hist = {'qb': [h]}
d.meta = {'qb': ('qb', 'QB')}
d.team_qb = {(2023, 18, 'KC'): 'qb'}
d.roster, d.played, d.status, d.allowed = {}, {}, {}, {}
assert d.features('qb', 2024, 1, 'KC')[0]['starter'] == 1.0

print('ok')
