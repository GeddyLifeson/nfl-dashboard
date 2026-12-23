"""Recompute the published figures by a second path and compare them with site/data.json.
Run after python pipeline.py: python research/audit_check.py   (reads this season's play-by-play and weekly stats from cache/)

Records, margins and schedule numbers come from the play-by-play's final scores instead of data/games.csv; team yards,
turnovers and sacks from summed player lines instead of plays; the opponent adjustment from least squares on single plays."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(sys.path[0])
import nflv
from model import load_params, win_prob
from teams import ABBRS, display_abbr

D = json.load(open('site/data.json'))
S = D['season']
POWER = {p['abbr']: p for p in D['power']}
STAT = {t: {x['key']: x for x in rows} for t, rows in D['team_stats'].items()}
bad = 0


def check(name, expected, found, tol):
    """One line per check: how many of the keys differ by more than tol, and the largest gap."""
    global bad
    keys = sorted(expected)
    gap = {k: abs(float(expected[k]) - float(found[k])) for k in keys}
    off = [k for k in keys if gap[k] > tol]
    bad += bool(off)
    k = max(keys, key=gap.get)
    print(f"{'ok  ' if not off else 'DIFF'} {name}: {len(keys) - len(off)}/{len(keys)} match; largest gap {gap[k]:.3f} "
          f"({k}: expected {float(expected[k]):.3f}, found {float(found[k]):.3f})")


cols = ['game_id', 'season_type', 'week', 'home_team', 'away_team', 'home_score', 'away_score', 'location', 'posteam', 'defteam', 'play_type',
        'epa', 'wp', 'qb_dropback', 'yards_gained', 'fumble_lost', 'fumble_recovery_1_team', 'fumbled_1_team', 'interception', 'sack', 'down',
        'two_point_attempt', 'penalty', 'penalty_team', 'penalty_yards', 'third_down_converted', 'third_down_failed', 'drive_inside20',
        'fixed_drive', 'fixed_drive_result', 'passer_player_id', 'qb_epa', 'success']
P = pd.read_csv(nflv.get('pbp', S), usecols=cols, low_memory=False)
P = P[P.season_type == 'REG']
G = P.drop_duplicates('game_id')
G = pd.concat([pd.DataFrame(dict(t=G.home_team, o=G.away_team, m=G.home_score - G.away_score, pts=G.home_score, pa=G.away_score, site=np.where(G.location == 'Neutral', 0, 1))),
               pd.DataFrame(dict(t=G.away_team, o=G.home_team, m=G.away_score - G.home_score, pts=G.away_score, pa=G.home_score, site=np.where(G.location == 'Neutral', 0, -1)))])
G['t'], G['o'] = G.t.map(display_abbr), G.o.map(display_abbr)
by = G.groupby('t')
n = by.size()

wlt = lambda t: tuple(int(x) for x in (POWER[t]['record'] + '-0').split('-')[:3])
for i, (lab, f) in enumerate((('wins', lambda m: m > 0), ('losses', lambda m: m < 0), ('ties', lambda m: m == 0))):
    check('record, ' + lab, {t: f(g.m).sum() for t, g in by}, {t: wlt(t)[i] for t in POWER}, 0)
check('average margin', by.m.mean().to_dict(), {t: p['margin'] for t, p in POWER.items()}, 0.051)
R = {t: p['rating'] for t, p in POWER.items()}
check('strength of schedule', {t: np.mean([R[o] for o in g.o]) for t, g in by}, {t: p['sos'] for t, p in POWER.items()}, 0.06)
pr = load_params()
avg = np.mean(list(R.values()))
sow = {t: sum((1 if m > 0 else .5 if m == 0 else 0) - win_prob(avg - R[o] + s * pr['hfa'], pr['sigma']) for o, m, s in zip(g.o, g.m, g.site)) for t, g in by}
check('strength of wins', sow, {t: p['sow'] for t, p in POWER.items()}, 0.02)
check('strength of schedule rank', pd.Series({t: p['sos'] for t, p in POWER.items()}).rank(ascending=False).to_dict(), {t: p['sos_rank'] for t, p in POWER.items()}, 1.5)
check('strength of wins rank', pd.Series(sow).rank(ascending=False).to_dict(), {t: p['sow_rank'] for t, p in POWER.items()}, 1)
check('parts add up to rating', R, {t: sum(p['parts'].values()) for t, p in POWER.items()}, 0.03)
hist = f"history/{S}-w{D['week']:02d}.json"
check('saved history equals the page', json.load(open(hist))['ratings'], R, 0.001)

# opponent-adjusted EPA: ridge on single plays instead of the normal equations on game totals
u = P[P.play_type.isin(['pass', 'run']) & P.epa.notna() & P.wp.between(.05, .95)]
ix = {t: i for i, t in enumerate(ABBRS)}
X = np.zeros((len(u) + 64, 64)); y = np.zeros(len(u) + 64); r = np.arange(len(u))
X[r, u.posteam.map(ix)] = 1; X[r, 32 + u.defteam.map(ix)] = 1; y[:len(u)] = u.epa - u.epa.mean()
X[len(u):] = np.eye(64) * 60 ** .5
b = np.linalg.lstsq(X, y, rcond=None)[0]
check('offense EPA per play', {display_abbr(t): b[i] for t, i in ix.items()}, {t: p['off_epa'] for t, p in POWER.items()}, 0.0011)
check('defense EPA per play', {display_abbr(t): b[32 + i] for t, i in ix.items()}, {t: p['def_epa'] for t, p in POWER.items()}, 0.0011)

# team stats from summed player lines (the way the official box score is built)
W = pd.read_csv(nflv.get('player_week', S), low_memory=False)
W = W[W.season_type == 'REG'].copy(); W['t'] = W.team.map(display_abbr); W['o'] = W.opponent_team.map(display_abbr)
W['net'] = W.passing_yards.fillna(0) + W.sack_yards_lost.fillna(0) * (-1 if W.sack_yards_lost.sum() > 0 else 1)
W['rush'] = W.rushing_yards.fillna(0)
W['tot'] = W.net + W.rush
val = lambda k: {t: float(STAT[t][k]['value']) for t in STAT}
per = lambda col, side='t': (W.groupby(side)[col].sum() / n).to_dict()
for k, col in (('yds', 'tot'), ('pass_yds', 'net'), ('rush_yds', 'rush'), ('sacked', 'sacks_suffered')):
    check('team ' + k, per(col), val(k), 0.06)
    check('team ' + {'sacked': 'sacks'}.get(k, k + '_a'), per(col, 'o'), val({'sacked': 'sacks'}.get(k, k + '_a')), 0.06)
check('team ypc', (W.groupby('t').rush.sum() / W.groupby('t').carries.sum()).to_dict(), val('ypc'), 0.011)
check('team pts', by.pts.mean().to_dict(), val('pts'), 0.051)
check('team pts_a', by.pa.mean().to_dict(), val('pts_a'), 0.051)
lost = pd.concat([P[P.interception == 1].posteam, P[(P.fumble_lost == 1)].fumbled_1_team]).map(display_abbr).value_counts()
game_of = pd.concat([P[P.interception == 1][['posteam', 'defteam']].set_axis(['a', 'b'], axis=1),
                     P[P.fumble_lost == 1].assign(a=lambda d: d.fumbled_1_team, b=lambda d: np.where(d.fumbled_1_team == d.posteam, d.defteam, d.posteam))[['a', 'b']]])
take = game_of.b.map(display_abbr).value_counts()
check('team giveaways', (lost / n).to_dict(), val('giveaways'), 0.006)
check('team takeaways', (take / n).to_dict(), val('takeaways'), 0.006)
check('turnover margin', ((take - lost) / n).to_dict(), val('to_margin'), 0.006)
pen = P[(P.penalty == 1)].groupby('penalty_team').penalty_yards.sum(); pen.index = pen.index.map(display_abbr)
check('team pen_yds', (pen / n).to_dict(), val('pen_yds'), 0.06)
d3 = P[(P.down == 3) & ((P.third_down_converted == 1) | (P.third_down_failed == 1))]
t3 = 100 * d3.groupby('posteam').third_down_converted.mean(); t3.index = t3.index.map(display_abbr)
check('team third', t3.to_dict(), val('third'), 0.06)
dr = P[P.posteam.notna() & (P.drive_inside20 == 1)].groupby(['game_id', 'fixed_drive']).agg(t=('posteam', 'last'), td=('fixed_drive_result', lambda s: s.iloc[-1] == 'Touchdown'))
rz = 100 * dr.groupby('t').td.mean(); rz.index = rz.index.map(display_abbr)
check('team redzone', rz.to_dict(), val('redzone'), 0.06)

# quarterback table and player lines
q = u[(u.qb_dropback == 1) & u.passer_player_id.notna() & u.qb_epa.notna()].groupby('passer_player_id').qb_epa.agg(['size', 'mean'])
q = q[q['size'] >= 100].sort_values('mean', ascending=False)
check('quarterback table, EPA per dropback', dict(enumerate(q['mean'])), dict(enumerate(x['epa_per_db'] for x in D['quarterbacks'])), 0.0006)
tot = W.groupby('player_id').sum(numeric_only=True)
line = {'QB': dict(pass_yds='passing_yards', td='passing_tds', int='passing_interceptions', rush_yds='rushing_yards'), 'RB': dict(car='carries', rush_yds='rushing_yards', rec='receptions', rec_yds='receiving_yards'),
        'WR': dict(tgt='targets', rec='receptions', yds='receiving_yards', td='receiving_tds'), 'EDGE': dict(sacks='def_sacks', qb_hits='def_qb_hits', ff='def_fumbles_forced'),
        'LB': dict(int='def_interceptions', pd='def_pass_defended'), 'CB': dict(int='def_interceptions', pd='def_pass_defended')}
line['TE'], line['DL'], line['S'] = line['WR'], line['EDGE'], line['CB']
for pos, m in line.items():
    rows = D['players'][pos]
    for k, col in m.items():
        check(f'{pos} {k}', {r['id']: tot[col].get(r['id'], 0) for r in rows}, {r['id']: r[k] for r in rows}, 0.51)
adj = D['players']['LB'] + D['players']['EDGE']
tk = lambda r: tot.loc[r['id'], ['def_tackles_solo', 'def_tackles_with_assist', 'def_tackle_assists']].sum()
check('LB and EDGE tackles', {r['id']: tk(r) for r in adj}, {r['id']: r['tackles'] for r in adj}, 0.51)
check('kicker field goals made', {r['id']: tot.fg_made[r['id']] for r in D['players']['K']}, {r['id']: int(r['fg'].split('/')[0]) for r in D['players']['K']}, 0)

# movement arrows and graded picks
if os.path.exists(prev := f"history/{S}-w{D['week'] - 1:02d}.json"):
    old = json.load(open(prev))['ranks']
    check('arrows against the ranking saved last week', {t: old[t] - p['pos'] for t, p in POWER.items()}, {t: p['move'] for t, p in POWER.items()}, 0)
print('checks that differ:', bad)
