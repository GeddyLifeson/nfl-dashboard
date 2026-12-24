"""Run: python test_audit.py   (bugs found by the December 2026 audit, research/audit_2026-12.md)"""
import contextlib, csv, datetime, gzip, io, os, tempfile
import correlations, lineup, nflv, odds, pipeline, players, teamstats

NOW = datetime.datetime(2026, 12, 6, 18, 0, tzinfo=datetime.timezone.utc)


@contextlib.contextmanager
def files(**rows):
    """nflv.get() returns these rows instead of a download."""
    real, tmp = nflv.get, tempfile.mkdtemp()

    def get(kind, season, hours=6):
        path = os.path.join(tmp, f'{kind}.csv')
        r = rows[kind]
        with (gzip.open if kind == 'pbp' else open)(path, 'wt', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, list(dict.fromkeys(k for x in r for k in x)), restval=''); w.writeheader(); w.writerows(r)
        return path
    nflv.get = get
    try:
        yield tmp
    finally:
        nflv.get = real


def test_official_team_stats():
    base = dict(game_id='g', season_type='REG', posteam='KC', defteam='BUF', fixed_drive='1', fixed_drive_result='Touchdown', drive_inside20='1', epa='0', success='0', down='1')
    plays = [dict(base, play_type='run', qb_dropback='1', yards_gained='12'),                               # scramble: a run
             dict(base, play_type='pass', qb_dropback='1', yards_gained='-7', sack='1'),
             dict(base, play_type='qb_kneel', yards_gained='-1', down='2'),
             dict(base, play_type='pass', qb_dropback='1', yards_gained='2', down=''),                      # two-point try
             dict(base, play_type='punt', fumble_lost='1', fumbled_1_team='BUF', posteam='KC', down='4'),   # muffed punt
             dict(base, play_type='no_play', down='3', third_down_converted='1'),                           # first down by penalty
             dict(base, play_type='pass', interception='1', yards_gained='0', down='3', third_down_failed='1')]
    head = ['passing_yards', 'yards_gained', 'penalty', 'penalty_team', 'interception', 'fumble_lost', 'fumbled_1_team', 'third_down_converted', 'third_down_failed', 'sack']
    plays = [dict({k: '' for k in head}, **p) for p in plays]
    with files(pbp=plays) as tmp:
        games = os.path.join(tmp, 'games.csv')
        with open(games, 'w') as f:
            f.write('season,game_id,home_team,away_team,home_score,away_score\n2026,g,KC,BUF,7,3\n')
        v = teamstats.compute(2026, games)[0]
    kc, buf = v['KC'], v['BUF']
    assert (kc['rush_yds'], kc['pass_yds'], kc['yds'], kc['ypc']) == (11, -7, 4, 5.5), kc
    assert (kc['third'], kc['redzone']) == (50, 100)
    assert (kc['giveaways'], kc['takeaways'], buf['giveaways'], buf['takeaways']) == (1, 1, 1, 1)


def test_teammates_with_the_same_short_name():
    snap = lambda p, pid, wk, pos: dict(game_type='REG', team='ATL', week=str(wk), player=p, pfr_player_id=pid, position=pos, offense_pct='0.8', defense_pct='0')
    snaps = [snap('Bijan Robinson', 'a', w, 'RB') for w in (1, 2, 3)] + [snap('Brian Robinson Jr.', 'b', w, 'RB') for w in (1, 2)] + [snap('Kenneth Gainwell', 'c', w, 'RB') for w in (1, 2)]
    report = [dict(game_type='REG', team='ATL', week='4', full_name=n, report_status=s) for n, s in (('Bijan Robinson', 'Out'), ('Kenny Gainwell', 'Out'))]
    with files(pbp=[dict(season_type='POST', qb_dropback='', passer_player_id='', qb_epa='')], snaps=snaps, injuries=report):
        got = {n: why for n, _, why, _ in lineup.Season(2026).missing_players('ATL', 4)}
    assert got == {'Bijan Robinson': 'Out', 'Brian Robinson Jr.': 'missed last game', 'Kenneth Gainwell': 'Out'}, got


def test_projection_marks_injured_reserve_out():
    rows = [dict(position='WR', team='CHI', opponent_team='GB', receptions='6', receiving_yards='80', receiving_tds='1', player_id=p, player_display_name=p, week=str(w))
            for p in ('plays', 'reserve', 'hurt', 'traded') for w in (1, 2)]
    real, players.load = players.load, lambda season: rows if season == 2020 else []
    try:
        now = dict(plays=('CHI', 'ACT'), reserve=('CHI', 'RES'), hurt=('CHI', 'ACT'), traded=('CHI', 'ACT'))
        got = {p['name']: p['out'] for p in players.projections(2020, {'CHI': ('DET', 3, 'd')}, {('CHI', 'hurt'), ('GB', 'traded'), ('CHI', None)}, now)}
    finally:
        players.load = real
    assert got == dict(plays=False, reserve=True, hurt=True, traded=False), got


def test_skipped_parts_are_reported():
    assert pipeline.step('x', lambda: print('32 teams')) is None
    assert 'rankings: team ratings skipped: no file' == pipeline.step('rankings', lambda: print('(team ratings skipped: no file)'))

    def refuse():
        raise SystemExit('refused: 2026 has 3 games')
    assert 'refused' in pipeline.step('scores', refuse)


def test_odds_refresh_after_credits_reset():
    old = dict(updated='2026-11-29T22:29:09+00:00', remaining=134)
    assert odds.due(old, NOW, lambda: 500) and not odds.due(old, NOW, lambda: 134)
    assert not odds.due(dict(old, updated='2026-12-06T17:00:00+00:00'), NOW, lambda: 500)
    assert [g['s'] for g in odds.not_started([dict(s='2026-12-06T17:59:00Z'), dict(s='2026-12-06T18:01:00Z')], 's', NOW)] == ['2026-12-06T18:01:00Z']


def test_odds_legs():
    book = lambda key, home: dict(key=key, markets=[dict(key='spreads', outcomes=[dict(name='H', point=home, price=1.9), dict(name='A', point=-home, price=1.9)])])
    legs = odds.legs(dict(id='1', home_team='H', bookmakers=[book('draftkings', -1), book('fanduel', -1), book('betmgm', 1)]))
    assert {(l['label'], len(l['books'])) for l in legs} == {('H -1', 2), ('A +1', 2)}, legs
    f, src = odds.fair({'x': {'Pinnacle': 1.5}, 'y': {'Pinnacle': 2.7}})
    assert src == 'pinnacle' and abs(f['x'] - 2.7 / 4.2) < 1e-12 and abs(sum(f.values()) - 1) < 1e-12


def test_touchdown_ratio_gives_the_true_joint_chance():
    """100 player-games: he scores in 50 and his team wins 35 of those, 15 of the rest. P(score and win) is .35."""
    week = lambda i, td: dict(season='2012', week=str(i), team='KC', position='RB', season_type='REG', rushing_tds=str(td), receiving_tds='0')
    pw, games = [], []
    for i in range(10000):
        td, win = int(i % 100 < 50), i % 100 < 35 or i % 100 >= 85
        pw.append(week(i, td)); games.append(dict(season='2012', week=str(i), home_team='KC', away_team='BUF', home_score='20' if win else '10', away_score='15', total_line='30'))
    with files(player_week=pw):
        r = correlations.td_odds_ratios(games)['RB']['win1']
    pB = .5; o = pB / (1 - pB) * r
    assert abs(.5 * o / (1 + o) - .35) < .001, r


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn(); print('  passed', name)
    print('ok')
