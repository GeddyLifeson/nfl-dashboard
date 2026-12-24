"""SAM team ratings: built to rate teams accurately, with no sportsbook input of any kind.

Every play of every game is put in one of a few buckets (clean dropbacks, designed runs, sacks, interceptions,
lost fumbles, penalties, field goals, punts, kickoffs), each measured in expected points added per game. Each
bucket is adjusted for the opponents faced and weighted toward recent games. Last season counts as a sliding
window: one week of it drops out for each week played this season (all of it before week 1, none after week 18),
and each of its games counts half (rating_params.json window_weight). A regression fitted on past seasons then says how many points of FUTURE scoring margin each bucket is
worth (lucky buckets such as lost fumbles get little weight, repeatable ones such as clean passing get a lot).
A team's rating is the sum: points better than an average team on a neutral field, split into parts
(pass offense, run offense, pass defense, ...), plus the value of the current starting quarterback, minus the
regulars at other positions who are out or gone.

  python teamrate.py fit     # rebuild from play-by-play since 1999 and refit -> rating_params.json
  build.py calls current() for the live ratings.
Research and tests: research/structure_eval.py, research/structure_2026-12.md, research/RATINGS.md.
"""
import functools, json, os, sys
import numpy as np
import pandas as pd
import nflv
from lineup import FIX, Season
from teams import ABBRS, IDX

N = len(ABBRS)
HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(HERE, 'rating_params.json')
ALL_GAMES = os.path.join(HERE, 'cache', 'games_all.csv')
CATS = ['pass', 'rush', 'sack', 'int', 'fuml', 'pen_o', 'pen_d', 'fg', 'punt', 'ko', 'succ', 'expl', 'pts', 'ptc', 'cap', 'win']
MARGIN_CAP = 21.0
COLS = ['game_id', 'season_type', 'week', 'posteam', 'defteam', 'home_team', 'away_team', 'play_type', 'epa', 'success', 'wp',
        'qb_dropback', 'sack', 'interception', 'fumble_lost', 'penalty', 'penalty_team', 'yards_gained', 'location',
        'home_score', 'away_score', 'pass_oe']
FIRST_REPORTS = 2013                                  # first season with snap counts and injury reports for every team
FIRST = 1999                                          # nflverse play-by-play starts here
# The fitted features. n_x = the team's offense plus its defense (o_x + d_x), so both sides of a bucket get the same weight.
SHARED = ['drop', 'rush', 'int', 'ptc']
FEATURES = ['n_' + c for c in SHARED] + ['o_st', 'n_pen', 'qb', 'out']
# which features make up each part of the rating shown on the dashboard
PARTS = {'Offense': ['o_' + c for c in SHARED], 'Defense': ['d_' + c for c in SHARED],
         'Special teams': ['o_st'], 'Penalties': ['n_pen'], 'Quarterback': ['qb'], 'Injuries': ['out']}


def team_games(season, garbage=(0.03, 0.97)):
    """One row per offense per game: expected points added per bucket (from the offense's side), plus counts."""
    path = os.path.join(HERE, 'cache', f'tg2_{season}.pkl')          # new name when the columns change, so an old cached table is never read
    src = nflv.get('pbp', season)
    if os.path.exists(path) and os.path.getmtime(path) >= os.path.getmtime(src):
        return pd.read_pickle(path)
    df = pd.read_csv(src, compression='gzip', usecols=lambda c: c in COLS, low_memory=False)
    df = df[(df.season_type == 'REG') & df.posteam.notna() & df.epa.notna()].copy()
    for c in ('posteam', 'defteam', 'home_team', 'away_team', 'penalty_team'):
        df[c] = df[c].map(lambda t: FIX.get(t, t))
    live = df.wp.between(*garbage) | df.wp.isna()
    scr = df.play_type.isin(['pass', 'run'])
    db = scr & (df.qb_dropback == 1)
    fl, it, sk = df.fumble_lost == 1, df.interception == 1, df.sack == 1
    pen = (df.play_type == 'no_play') & (df.penalty == 1)
    clean = scr & ~fl & ~it & ~sk
    league_sr = df[clean & live].success.mean()
    bucket = {
        'pass': db & clean & live, 'rush': scr & ~db & clean & live, 'sack': db & sk & ~fl & live, 'int': it & scr, 'fuml': fl & scr,
        'pen_o': pen & (df.penalty_team == df.posteam), 'pen_d': pen & (df.penalty_team == df.defteam),
        'fg': df.play_type.isin(['field_goal', 'extra_point']), 'punt': df.play_type == 'punt', 'ko': df.play_type == 'kickoff'}
    key = [df.game_id, df.week, df.posteam, df.defteam]
    out = {c: df.epa.where(m, 0.0).groupby(key).sum() for c, m in bucket.items()}
    out['succ'] = (df.success - league_sr).where(clean & live, 0.0).groupby(key).sum()         # successful plays above average
    out['expl'] = ((df.yards_gained >= 20) & clean & live).astype(float).groupby(key).sum()
    out['proe'] = (df.pass_oe.fillna(0.0) if 'pass_oe' in df else df.epa * 0).where(scr, 0.0).groupby(key).sum()        # passes above expected, in % x plays
    out['n_proe'] = (df.pass_oe.notna() if 'pass_oe' in df else df.epa < -99).where(scr, False).astype(float).groupby(key).sum()
    for c in ('pass', 'rush', 'sack', 'int', 'fuml'):
        out['n_' + c] = bucket[c].astype(float).groupby(key).sum()
    t = pd.DataFrame(out).reset_index()
    t.columns = ['game_id', 'week', 'team', 'opp'] + list(t.columns[4:])
    g = df.drop_duplicates('game_id').set_index('game_id')
    t['home'] = np.where(g.location.reindex(t.game_id).values == 'Neutral', 0.0, np.where(g.home_team.reindex(t.game_id).values == t.team, 1.0, -1.0))
    hs, as_ = g.home_score.reindex(t.game_id).values, g.away_score.reindex(t.game_id).values
    is_home = g.home_team.reindex(t.game_id).values == t.team
    t['pts'] = np.where(is_home, hs, as_).astype(float)
    opp_pts = np.where(is_home, as_, hs).astype(float)
    t['ptc'] = t.pts - (t.pts - opp_pts - np.clip(t.pts - opp_pts, -MARGIN_CAP, MARGIN_CAP)) / 2      # points, with a blowout trimmed evenly from both teams
    t['cap'] = np.clip(t.pts - opp_pts, -MARGIN_CAP, MARGIN_CAP) / 2      # half the capped margin, so offense minus defense adds up to it
    t['win'] = np.sign(t.pts - opp_pts) / 2
    t['season'] = season
    t.to_pickle(path)
    return t


def solve(tg, weights, prior_o=None, prior_d=None, k=6.0, cats=CATS):
    """Opponent-adjusted offense and defense per game for every bucket at once.
    value = league average + home edge + offense[team] + defense[opponent]; each team is pulled toward its prior
    (a share of last season) with the weight of k games. Returns (off, def): arrays teams x buckets, as
    differences from an average team. For defense, a positive number means it ALLOWS more than average."""
    C = len(cats)
    M = np.zeros((2 * N, 2 * N)); B = np.zeros((2 * N, C))
    M[np.arange(2 * N), np.arange(2 * N)] = k
    if prior_o is not None:
        B[:N] += k * prior_o; B[N:] += k * prior_d
    if len(tg):
        Y = tg[cats].values.astype(float)
        w = np.asarray(weights, float)
        h = tg.home.values
        A = np.column_stack([np.ones(len(tg)), h])                       # league average and home edge, removed first
        WA = A * w[:, None]
        coef = np.linalg.solve(A.T @ WA + 1e-6 * np.eye(2), WA.T @ Y)
        R = Y - A @ coef
        o = tg.team.map(IDX).values; d = N + tg.opp.map(IDX).values
        np.add.at(M, (o, o), w); np.add.at(M, (d, d), w); np.add.at(M, (o, d), w); np.add.at(M, (d, o), w)
        np.add.at(B, o, R * w[:, None]); np.add.at(B, d, R * w[:, None])
    X = np.linalg.solve(M, B)
    return X[:N], X[N:]


def last_season_window(prev, week):
    """Sliding window: last season's games still counted before `week` of this season. One week of last season
    drops out for each week played this season, so before week 1 all of last season counts, before week 2 its
    weeks 2-18, and so on; from week 19 on (after week 18) only this season's games count. Every game counts in full."""
    if prev is None or not len(prev):
        return prev.iloc[0:0] if prev is not None else pd.DataFrame()
    return prev[prev.week >= week]


class Ratings:
    """Bucket ratings for any week, walking forward through the seasons so nothing from the future is used."""

    def __init__(self, seasons, k=6.0, carry=0.6, decay=0.97, cats=CATS, window=False, window_weight=1.0):
        self.k, self.carry, self.decay, self.cats, self.window = k, carry, decay, cats, window
        self.window_weight = window_weight
        self.tg = {s: team_games(s) for s in seasons}
        self.seasons = sorted(seasons)
        self._end, self._cache = {}, {}

    def _prior(self, season):
        if season - 1 not in self.tg:
            return None, None
        if season - 1 not in self._end:
            self._end[season - 1] = self.at(season - 1, 99)
        o, d = self._end[season - 1]
        return self.carry * o, self.carry * d

    def at(self, season, week):
        """(off, def) from games before `week` of `season`."""
        if (season, week) not in self._cache:
            tg = self.tg[season]
            past = tg[tg.week < week]
            if self.window:
                prev = last_season_window(self.tg.get(season - 1), week)
                both = pd.concat([prev, past], ignore_index=True)
                t = np.concatenate([prev.week.values - 18.0, past.week.values]) if len(both) else np.zeros(0)   # weeks on one timeline
                w = self.decay ** (t.max() - t) if len(both) else np.ones(0)
                w[:len(prev)] *= self.window_weight
                self._cache[(season, week)] = solve(both, w, None, None, self.k, self.cats)
                return self._cache[(season, week)]
            last = past.week.max() if len(past) else 0
            w = self.decay ** (last - past.week.values) if len(past) else []
            po, pd_ = self._prior(season)
            self._cache[(season, week)] = solve(past, w, po, pd_, self.k, self.cats)
        return self._cache[(season, week)]

    def features(self, season, week):
        """{team: {feature: value}}: o_<bucket> is the offense; d_<bucket> is the defense with the sign flipped,
        so for every feature a bigger number is better."""
        o, d = self.at(season, week)
        return {t: dict({'o_' + c: o[IDX[t], j] for j, c in enumerate(self.cats)}, **{'d_' + c: -d[IDX[t], j] for j, c in enumerate(self.cats)})
                for t in ABBRS}


def derive(f):
    """Add the combined features to one team's bucket values."""
    f = dict(f)
    f['o_drop'], f['d_drop'] = f['o_pass'] + f['o_sack'], f['d_pass'] + f['d_sack']                # every dropback that did not end in a turnover
    f['o_st'] = f['o_fg'] + f['o_punt'] + f['o_ko'] + f['d_punt'] + f['d_ko']                     # d_ values are already "bigger is better", so they add
    f['n_pen'] = f['o_pen_o'] + f['o_pen_d'] + f['d_pen_o'] + f['d_pen_d']
    for c in SHARED:
        f['n_' + c] = f['o_' + c] + f['d_' + c]
    return f


def qb_values(games_path=ALL_GAMES, first=FIRST, qb_override=None, a=0.1):
    """Quarterback value from box-score stats (the public 538 formula), adjusted for the defenses faced, as a running
    average over each QB's starts. Returns ({game_id: (home level, away level)}, {team: level now}) in points per game
    against a league-average starter. games_path: the schedule file, or its table. qb_override: {team: player id} for games not played yet."""
    games = games_path if isinstance(games_path, pd.DataFrame) else pd.read_csv(games_path)
    games = games[games.season >= first].sort_values(['gameday', 'game_id'])
    fx = lambda t: FIX.get(t, t)
    pw = pd.concat([pd.read_csv(nflv.get('player_week', s), low_memory=False,
                                usecols=['player_id', 'season_type', 'position', 'team', 'game_id', 'season', 'week', 'attempts', 'completions', 'passing_yards', 'passing_tds',
                                         'passing_interceptions', 'sacks_suffered', 'carries', 'rushing_yards', 'rushing_tds'])
                    for s in sorted(set(games.season))])
    pw = pw[(pw.season_type == 'REG') & (pw.position == 'QB')].fillna(0)
    pw['team'] = pw.team.map(fx)
    pw['game_id'] = [f"{s}_{int(w):02d}" for s, w in zip(pw.season, pw.week)]                      # matched to the schedule by season, week and team
    pw['value'] = (-2.2 * pw.attempts + 3.7 * pw.completions + pw.passing_yards / 5 + 11.3 * pw.passing_tds - 14.1 * pw.passing_interceptions
                   - 8 * pw.sacks_suffered - 1.1 * pw.carries + 0.6 * pw.rushing_yards + 15.9 * pw.rushing_tds)
    pw['plays'] = pw.attempts + pw.carries + pw.sacks_suffered
    top = pw.sort_values('plays').groupby(['game_id', 'team']).tail(1)
    main = {(g, t): (p, v) for g, t, p, v in zip(top.game_id, top.team, top.player_id, top.value)}
    qb_val, team_val, allowed, hist, feat = {}, {}, {}, [], {}
    qb_override = qb_override or {}
    for g in games.itertuples():
        h, aw = fx(g.home_team), fx(g.away_team)
        league = float(np.mean(hist[-1000:])) if hist else 0.0
        repl = float(np.percentile(hist[-1000:], 25)) if len(hist) > 50 else league
        played = not pd.isna(g.home_score)

        def level(team, qb_id):
            if not played and qb_override.get(team):
                qb_id = qb_override[team]
            return (qb_val.get(qb_id, repl) if isinstance(qb_id, str) and qb_id else team_val.get(team, repl)) - league
        feat[g.game_id] = (level(h, g.home_qb_id) * 3.3 / 25, level(aw, g.away_qb_id) * 3.3 / 25)
        if not played:
            continue
        key = f"{g.season}_{int(g.week):02d}"
        for team, opp in ((h, aw), (aw, h)):
            if (key, team) not in main:
                continue
            qid, val = main[(key, team)]
            d = allowed.get(opp)
            adj = val - ((d - league) if d is not None else 0.0)
            allowed[opp] = val if d is None else (1 - a) * d + a * val
            qb_val[qid] = (1 - a) * qb_val.get(qid, repl) + a * adj          # a new QB starts at backup level, not at his first game
            team_val[team] = adj if team not in team_val else (1 - a) * team_val[team] + a * adj
            hist.append(adj)
    league = float(np.mean(hist[-1000:])) if hist else 0.0
    repl = float(np.percentile(hist[-1000:], 25)) if hist else 0.0
    # a starter who has never led a team in plays counts as a backup, not as the quarterback he replaces
    now = {t: ((qb_val.get(qb_override[t], repl) if qb_override.get(t) else team_val.get(t, repl)) - league) * 3.3 / 25 for t in ABBRS}
    return feat, now


@functools.lru_cache(maxsize=None)
def absences(season, weeks=range(1, 19)):
    """{(week, team): minus the regulars missing that week}, quarterbacks left out. One full-time player who has played every
    game so far counts 1. A player gone for weeks counts less, because the team's results already show his absence.
    From that week's injury report and the snap counts of earlier games. Empty after week 18, when there is no game to miss."""
    if season < FIRST_REPORTS:
        return {}
    ss = Season(season, passing=False)
    return {(w, t): -sum(ss.missing(t, w).values()) for w in weeks if w <= 18 for t in ABBRS}


def game_weeks(sched, season, week, unplayed=False):
    """{team: week of its first game in `week` or later}; with unplayed, of its first game without a score."""
    s = sched[(sched.season == season) & (sched.week >= week)]
    if unplayed:
        s = s[s.home_score.isna()]
    out = {}
    for g in s.sort_values('week').itertuples():
        for t in (g.home_team, g.away_team):
            out.setdefault(FIX.get(t, t), int(g.week))
    return out


def live_absences(sched, season, week):
    """(now, before `week`): {team: minus the regulars missing} when `week` is the latest week with a finished game.
    Each team is scored for its own next game: between Thursday and Monday that is still `week` for those yet to play."""
    now, prev = game_weeks(sched, season, week, unplayed=True), game_weeks(sched, season, week)
    gone = absences(season, tuple(sorted({*now.values(), *prev.values()})))
    return tuple({t: gone.get((w.get(t), t), 0.0) for t in ABBRS} for w in (now, prev))


TRAIT_KEYS = ['o_drop', 'o_rush', 'o_expl', 'o_succ', 'o_int', 'd_sack', 'd_drop', 'd_rush', 'd_int', 'd_expl', 'n_pen', 'o_st']


def team_traits_input(feats, tg):
    """{team: {key: z-score across the league}} for the team tags: opponent-adjusted buckets (bigger = better)
    plus `proe`, how much more a team passes than the down, distance and score call for."""
    f = {t: derive(v) for t, v in feats.items()}
    by = tg.groupby('team')[['proe', 'n_proe']].sum() if len(tg) else None
    proe = {t: (by.proe.get(t, 0.0) / by.n_proe.get(t, 0.0) if by is not None and by.n_proe.get(t, 0.0) > 0 else 0.0) for t in f}
    out = {t: {} for t in f}
    for k in TRAIT_KEYS + ['proe']:
        v = np.array([proe[t] if k == 'proe' else f[t][k] for t in f])
        sd = v.std() or 1.0
        for t, x in zip(f, (v - v.mean()) / sd):
            out[t][k] = float(x)
    return out


def ensure_all_games():
    """The full schedule since 1999 (cache/games_all.csv), downloaded once; needed only for fitting and the all-time lists."""
    if not os.path.exists(ALL_GAMES):
        import csv, io, urllib.request, fetch
        raw = urllib.request.urlopen(fetch.URL, timeout=120).read().decode('utf-8')
        rows = [r for r in csv.DictReader(io.StringIO(raw)) if r['game_type'] == 'REG']
        for r in rows:
            r['home_team'], r['away_team'] = FIX.get(r['home_team'], r['home_team']), FIX.get(r['away_team'], r['away_team'])
        os.makedirs(os.path.dirname(ALL_GAMES), exist_ok=True)
        with open(ALL_GAMES, 'w', newline='') as f:
            w = csv.DictWriter(f, fetch.KEEP + ['game_type'], extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    return ALL_GAMES


def load():
    return json.load(open(PARAMS)) if os.path.exists(PARAMS) else None


def team_points(feats, sp, qb=None, out=None):
    """{team: dict(rating, parts={part: points}, off, def)} from the fitted weights: points per game better than an
    average team on a neutral field. feats: Ratings.features(); qb: {team: quarterback level in points};
    out: {team: regulars missing, as a negative number}."""
    coef, missing = sp['coef'], out or {}
    out = {}
    for t, f in feats.items():
        f = derive(f)
        f['qb'], f['out'] = (qb or {}).get(t, 0.0), missing.get(t, 0.0)
        out[t] = dict(parts={p: sum(coef.get(k, 0.0) * f[k] for k in keys) for p, keys in PARTS.items()})
    for p in PARTS:                                                       # each part is shown against the league average
        m = float(np.mean([out[t]['parts'][p] for t in out]))
        for t in out:
            out[t]['parts'][p] -= m
    for t in out:
        x = out[t]['parts']
        out[t].update(rating=sum(x.values()), off=x['Offense'] + x['Quarterback'], **{'def': x['Defense']})
    return out


def ovr(points, per_point=2.2):
    """Points vs average on the 60-99 card scale: an average team is 78."""
    return int(round(float(np.clip(78 + per_point * points, 60, 99))))


def rank_ranges(power, sims=4000, seed=1):
    """Adds rank_lo and rank_hi, each team's 10th to 90th percentile rank when every rating is redrawn within its usual error."""
    sd = [p.get('rating_sd') for p in power]
    if None in sd:
        return
    rng = np.random.default_rng(seed)
    draws = np.array([p['rating'] for p in power]) + rng.normal(0, 1, (sims, len(power))) * np.array(sd)
    ranks = (-draws).argsort(1).argsort(1) + 1
    for p, r in zip(power, ranks.T):
        p['rank_lo'], p['rank_hi'] = int(np.percentile(r, 10)), int(np.percentile(r, 90))


def before_week(sched, season, week):
    """(schedule with the games from `week` on unplayed, {team: who started in `week`, or in its last game before a bye}),
    so last week's ranking uses the quarterbacks as they stood then and the arrows show a change of starter."""
    s = sched.copy()
    s.loc[(s.season == season) & (s.week >= week), 'home_score'] = np.nan
    qb = {}
    for g in s[(s.season == season) & (s.week <= week)].sort_values('week').itertuples():
        for t, q in ((g.home_team, g.home_qb_id), (g.away_team, g.away_qb_id)):
            if isinstance(q, str) and q:
                qb[FIX.get(t, t)] = q
    return s, qb


def current(season, week, games_path, qb_override=None):
    """Live ratings after `week` games weeks: {team: dict(rating, sd, prev, off, def, parts, buckets, traits)};
    sd is the rating's usual error at this point of the season (research/structure_eval.py).
    Needs only the last few seasons of play-by-play. games_path: schedule with scores and starting QBs."""
    import traits
    sp = load()
    first = max(FIRST, season - 3)
    R = Ratings(range(first, season + 1), sp['k'], sp['carry'], sp['decay'], window=sp.get('window', False), window_weight=sp.get('window_weight', 1.0))
    sched = pd.read_csv(games_path)
    start = max(first, int(sched.season.min()))
    _, qb_now = qb_values(sched, first=start, qb_override=qb_override)
    feats = R.features(season, week + 1)
    try:
        out_now, out_prev = live_absences(sched, season, week)
    except Exception as e:                       # the rating still works without the injury feed
        print(f"(absences skipped: {e})")
        out_now = out_prev = None
    now = team_points(feats, sp, qb_now, out_now)
    prev = None
    if week > 1:
        old, starters = before_week(sched, season, week)
        prev = team_points(R.features(season, week), sp, qb_values(old, first=start, qb_override=starters)[1], out_prev)
    if out_now is None:                          # left out, so the page shows a blank and pipeline.py reports it
        for v in now.values():
            del v['parts']['Injuries']
    tg = R.tg[season]
    z = team_traits_input(feats, tg[tg.week <= week])
    sd = sp.get('sd_by_week', {}).get(str(min(week + 1, 18)))
    out = {}
    for t, v in now.items():
        f = derive(feats[t])
        out[t] = dict(rating=float(v['rating']), sd=sd, prev=float(prev[t]['rating']) if prev else None, off=float(v['off']), **{'def': float(v['def'])},
                      parts={k: round(float(x), 2) for k, x in v['parts'].items()},
                      buckets={k: round(float(f[k]), 2) for k in ('o_drop', 'o_rush', 'd_drop', 'd_rush', 'o_st', 'n_pen', 'o_int', 'd_int')},
                      traits=traits.team(z[t]))
    return out


if __name__ == '__main__':
    if sys.argv[1:] == ['fit']:
        sys.path.insert(0, os.path.join(HERE, 'research'))
        import structure_eval
        structure_eval.main(write=True)
    else:
        print(__doc__)
