"""Pre-kickoff features of every game since 2003 for the picks tests -> cache/picks_rows.pkl (about 7 minutes, once).

Each row has `old`: the 34 inputs exactly as the picks model of 2026-12-23 (commit afc7f33) built them, and `f`: candidate inputs.
Injury and snap data start in 2013, so the miss_ inputs are 0 before that."""
import csv, os, pickle, sys
from collections import defaultdict
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path[:0] = [HERE, ROOT]
os.chdir(ROOT)
import nflv, teamrate
import bench, old_picks, structure_eval as T
from lineup import FIX, Season
from model import Engine, load_games, load_params, rate
from teams import IDX

OUT = 'cache/picks_rows.pkl'
FIRST = 2003
PW = ['player_id', 'season_type', 'position', 'team', 'game_id', 'season', 'week', 'attempts', 'completions', 'passing_yards', 'passing_tds',
      'passing_interceptions', 'sacks_suffered', 'carries', 'rushing_yards', 'rushing_tds']


class Pandas:
    """pandas for the old module, reading only the player columns it uses (the full files do not fit in memory)."""
    def __getattr__(self, k):
        return getattr(pd, k)

    def read_csv(self, path, **kw):
        return pd.read_csv(path, **dict(kw, **({'usecols': PW} if 'stats_player_week' in str(path) else {})))


class FastSeason(Season):
    @staticmethod
    def _load_passing(season, into):
        d = pd.read_csv(nflv.get('pbp', season), usecols=['season_type', 'week', 'posteam', 'qb_dropback', 'passer_player_id', 'qb_epa'], low_memory=False)
        d = d[(d.season_type == 'REG') & (d.qb_dropback == 1) & d.passer_player_id.notna() & d.qb_epa.notna()]
        for (w, t, q), x in d.groupby(['week', 'posteam', 'passer_player_id']).qb_epa:
            v = into[(int(w), FIX.get(t, t), q)]
            v[0] += len(x); v[1] += float(x.sum())


def season_info(s):
    if s >= 2013:
        return FastSeason(s)
    ss = FastSeason.__new__(FastSeason)
    ss.passing, ss.prev_passing_by_team = defaultdict(lambda: [0, 0.0]), defaultdict(lambda: [0, 0.0])
    ss.prev_qb = defaultdict(lambda: [0, 0.0])
    ss.snaps, ss.status, ss.cleared = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    ss._load_passing(s, ss.passing); ss._load_passing(s - 1, ss.prev_passing_by_team)
    for (_, _, q), (n, e) in ss.prev_passing_by_team.items():
        ss.prev_qb[q][0] += n; ss.prev_qb[q][1] += e
    return ss


def fixed_wepa(gl):
    """Weighted EPA rating gap per game with every team's games matched (the old file lookup lost all Rams games)."""
    wp = pd.read_csv('cache/wepa_by_game_pit.csv', usecols=['game_id', 'season', 'team', 'wepa_net']).dropna()
    fx = lambda t: FIX.get(t, t)
    net = {(int(s), int(i.split('_')[1]), fx(t)): v for i, s, t, v in zip(wp.game_id, wp.season, wp.team, wp.wepa_net)}
    x = [dict(g, margin=net[(g['season'], g['week'], g['home'])]) for g in gl if (g['season'], g['week'], g['home']) in net]
    hfa, out = 2.0, {}
    for s in range(FIRST, 2027):
        for w in sorted({g['week'] for g in gl if g['season'] == s}):
            r = rate([dict(g, w=.5) for g in x if g['season'] == s - 1 and g['week'] >= w] + [g for g in x if g['season'] == s and g['week'] < w], 8, hfa)
            out.update({g['id']: float(r[IDX[g['home']]] - r[IDX[g['away']]]) for g in gl if g['season'] == s and g['week'] == w})
    return out


def main():
    teamrate.ensure_all_games()
    path = teamrate.ALL_GAMES
    gl = [g for g in load_games(path) if g['season'] >= FIRST - 1 and g['margin'] is not None]
    info = {r['game_id']: r for r in csv.DictReader(open(path))}
    qbv, _ = teamrate.qb_values()
    sp = teamrate.load()
    R = teamrate.Ratings(range(teamrate.FIRST, 2027), sp['k'], sp['carry'], sp['decay'], window=sp['window'], window_weight=sp['window_weight'])
    rs = T.rows(list(bench.games().values()), R, qbv)[0]
    buckets = {r['id']: r['f'] for r in rs}
    coef = {s: T.fit([r for r in rs if r['season'] < min(s, 2025)])['game'] for s in range(FIRST, 2027)}
    M, X = old_picks.load()
    X.pd = Pandas()
    ex_old, _ = X.compute(path, first=2012)
    ex, _ = X.compute(path, first=FIRST - 2)
    we = fixed_wepa(gl)                              # after compute, which downloads its file
    p = load_params()
    eng12, carry = Engine([g for g in gl if g['season'] >= 2012], p), Engine(gl, p)
    out, prev = [], M.team_games(FIRST - 1)
    for s in range(FIRST, 2027):
        tg, ss = M.team_games(s), season_info(s)
        for w in sorted({g['week'] for g in gl if g['season'] == s}):
            ctx = M.Context(s, w, tg, prev, eng12 if s >= 2013 else carry, p, ss)
            rc = carry.ratings(s, w)
            for g in (g for g in gl if g['season'] == s and g['week'] == w):
                r = info[g['id']]
                f = ctx.features(g, r, extra=ex[g['id']])
                b, c = buckets[g['id']], coef[s]
                f.update({'b_' + k: v for k, v in b.items()}, wepa_fix=we[g['id']], base_carry=float(rc[IDX[g['home']]] - rc[IDX[g['away']]]),
                         rate=sum(c[k] * b[k] for k in c if k not in ('home', 'out')), rate_noqb=sum(c[k] * b[k] for k in c if k not in ('home', 'out', 'qb')),
                         div=f['home'] * float(r['div_game'] or 0), thu=f['home'] * float(r['weekday'] == 'Thursday'),
                         bye_old=f['bye'] * (s < 2011))
                num = lambda k: float(r[k]) if r[k] not in ('', 'NA') else None
                out.append(dict(id=g['id'], season=s, week=w, margin=g['margin'], spread=g['spread'], total=num('total_line'), hml=num('home_moneyline'),
                                aml=num('away_moneyline'), home=g['home'], away=g['away'], f={k: float(v) for k, v in f.items()},
                                old={k: float(v) for k, v in dict(f, **ex_old[g['id']]).items() if k in M.NAMES} if s >= 2013 else None))
        prev = tg
        print(s, len(out), flush=True)
    pickle.dump(out, open(OUT, 'wb'))


if __name__ == '__main__':
    main()
