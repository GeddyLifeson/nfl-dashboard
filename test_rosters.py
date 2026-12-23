"""Run: python test_rosters.py   (checks that players are shown with their current team)"""
import players, rosters


def row(pid, team, status, week):
    return dict(gsis_id=pid, pfr_id=pid, team=team, status=status, week=str(week))


ROWS = [row('stays', 'CHI', 'ACT', 16), row('traded', 'HOU', 'ACT', 16), row('squad', 'MIA', 'DEV', 16), row('hurt', 'CHI', 'RES', 16),
        row('cut', 'PIT', 'CUT', 12), row('pit', 'PIT', 'ACT', 16), row('old row', 'MIA', 'DEV', 3), row('early', 'LAR', 'ACT', 15)]
NOW = {r['gsis_id']: (t, r['status']) for r, t in rosters.resolve(ROWS)}


def test_resolve():
    got = {k: t for k, (t, _) in NOW.items()}
    assert got == {'stays': 'CHI', 'traded': 'HOU', 'squad': 'MIA', 'hurt': 'CHI', 'cut': 'FA', 'pit': 'PIT', 'old row': 'FA', 'early': 'LA'}, got


def test_apply():
    ranks = {'CB': [dict(id=i, name=i, team='CHI') for i in ('stays', 'squad', 'cut', 'not in file')]}
    assert rosters.apply(ranks, NOW) == [('squad', 'CHI', 'MIA'), ('cut', 'CHI', 'FA')]
    assert [r['team'] for r in ranks['CB']] == ['CHI', 'MIA', 'FA', 'CHI']


def test_projection_uses_new_team():
    base = dict(position='WR', opponent_team='GB', team='CHI', receptions='6', receiving_yards='80', receiving_tds='1')
    rows = [dict(base, player_id=p, player_display_name=p, week=str(w)) for p in ('stays', 'traded', 'squad', 'cut') for w in (1, 2)]
    real, players.load = players.load, lambda season: rows if season == 2020 else []
    try:
        up = {'CHI': ('DET', 3, 'd'), 'HOU': ('TEN', 3, 'd'), 'MIA': ('NE', 3, 'd')}
        got = {p['name']: (p['team'], p['opp'], p['out']) for p in players.projections(2020, up, frozenset(), NOW)}
    finally:
        players.load = real
    assert got == {'stays': ('CHI', 'DET', False), 'traded': ('HOU', 'TEN', False), 'squad': ('MIA', 'NE', True)}, got


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn(); print('  passed', name)
    print('ok')
