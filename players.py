"""Player power rankings by position and next-game stat projections, from nflverse weekly player stats.

Rankings: a per-position score built from efficiency and volume, as a 0-100 rating (100 = best at
the position this season). Defensive and kicking scores use box-score production, since public
data has no coverage or blocking grades.

Projections: one fitted line per stat over what is known before kickoff: recent and season averages, last season, the
player's share of team targets, carries or passes times team volume and steadied efficiency, snap share and what the
opponent allows to the position. No sportsbook number is used. tune() refits them into projection_params.json;
research/players_proj_eval.py tests them walk-forward.
"""
import csv, json, math
from collections import defaultdict
import numpy as np
import nflv
from lineup import FIX, short

EDGE = {'DE', 'OLB', 'EDGE'}
DL = {'DT', 'NT', 'DL'}
LB = {'LB', 'ILB', 'MLB'}
S = {'SAF', 'S', 'FS', 'SS'}
CB = {'CB', 'DB'}
DECAY, PRIOR_GAMES, OPP_WEIGHT = 0.85, 2.0, 0.5
PROJ = {'QB': ['passing_yards', 'passing_tds', 'passing_interceptions', 'rushing_yards'],
        'RB': ['rushing_yards', 'rushing_tds', 'receptions', 'receiving_yards'],
        'WR': ['receptions', 'receiving_yards', 'receiving_tds'],
        'TE': ['receptions', 'receiving_yards', 'receiving_tds']}

STATS = ['targets', 'receptions', 'receiving_yards', 'receiving_tds', 'carries', 'rushing_yards', 'rushing_tds',
         'attempts', 'passing_yards', 'passing_tds', 'passing_interceptions']
OPPORTUNITY = {'receptions': 'targets', 'receiving_yards': 'targets', 'receiving_tds': 'targets', 'rushing_yards': 'carries',
               'rushing_tds': 'carries', 'passing_yards': 'attempts', 'passing_tds': 'attempts', 'passing_interceptions': 'attempts'}
SHRINK = {'receptions': 30, 'receiving_yards': 40, 'receiving_tds': 150, 'rushing_yards': 80, 'rushing_tds': 150,
          'passing_yards': 100, 'passing_tds': 300, 'passing_interceptions': 500}
YARDS = {'receiving_tds': 'receiving_yards', 'rushing_tds': 'rushing_yards', 'passing_tds': 'passing_yards'}


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def group(pos):
    if pos in ('QB', 'RB', 'WR', 'TE', 'K'):
        return pos
    if pos == 'FB':
        return 'RB'
    for name, members in (('EDGE', EDGE), ('DL', DL), ('LB', LB), ('S', S), ('CB', CB)):
        if pos in members:
            return name
    return None


def load(season):
    return [r for r in csv.DictReader(open(nflv.get('player_week', season), encoding='utf-8')) if r['season_type'] == 'REG']


def totals(rows):
    """{player_id: dict(name, pos, team, games, sums...)} for a season so far."""
    out = {}
    for r in rows:
        g = group(r['position'])
        if not g:
            continue
        p = out.setdefault(r['player_id'], dict(id=r['player_id'], name=r['player_display_name'], pos=g, team=r['team'],
                                               games=0, s=defaultdict(float), weeks=[]))
        p['games'] += 1
        p['team'] = r['team']
        p['weeks'].append(int(r['week']))
        for k, v in r.items():
            if k not in ('player_id', 'player_name', 'player_display_name', 'position', 'position_group', 'headshot_url',
                         'season', 'week', 'season_type', 'game_id', 'team', 'opponent_team') and v not in ('', 'NA'):
                p['s'][k] += f(v)
    return out


def _z(values):
    m = sum(values) / len(values)
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / len(values)) or 1.0
    return [(v - m) / sd for v in values]


def rankings(season):
    """{position: [dict(rank, name, team, rating, stats...)]} ranked best first."""
    P = totals(load(season))
    spec = {
        'QB': (lambda p: p['s']['attempts'] + p['s']['sacks_suffered'] + p['s']['carries'] >= 100,
               [(lambda p: (p['s']['passing_epa'] + p['s']['rushing_epa']) / (p['s']['attempts'] + p['s']['sacks_suffered'] + p['s']['carries']), 0.6),
                (lambda p: p['s']['passing_cpoe'] / p['games'], 0.2),
                (lambda p: (p['s']['passing_yards'] + p['s']['rushing_yards']) / p['games'], 0.2)],
               lambda p: dict(cmp=f"{p['s']['completions']:.0f}/{p['s']['attempts']:.0f}", pass_yds=round(p['s']['passing_yards']),
                              td=round(p['s']['passing_tds']), int=round(p['s']['passing_interceptions']),
                              epa_play=round((p['s']['passing_epa'] + p['s']['rushing_epa']) / (p['s']['attempts'] + p['s']['sacks_suffered'] + p['s']['carries']), 3),
                              cpoe=round(p['s']['passing_cpoe'] / p['games'], 1), rush_yds=round(p['s']['rushing_yards']))),
        'RB': (lambda p: p['s']['carries'] + p['s']['targets'] >= 40,
               [(lambda p: (p['s']['rushing_epa'] + p['s']['receiving_epa']) / (p['s']['carries'] + p['s']['targets']), 0.45),
                (lambda p: (p['s']['rushing_yards'] + p['s']['receiving_yards']) / p['games'], 0.4),
                (lambda p: (p['s']['rushing_tds'] + p['s']['receiving_tds']) / p['games'], 0.15)],
               lambda p: dict(car=round(p['s']['carries']), rush_yds=round(p['s']['rushing_yds'] if 'rushing_yds' in p['s'] else p['s']['rushing_yards']),
                              ypc=round(p['s']['rushing_yards'] / max(p['s']['carries'], 1), 2), rec=round(p['s']['receptions']),
                              rec_yds=round(p['s']['receiving_yards']), td=round(p['s']['rushing_tds'] + p['s']['receiving_tds']))),
        'WR': (lambda p: p['s']['targets'] >= 20,
               [(lambda p: p['s']['receiving_epa'] / p['s']['targets'], 0.4),
                (lambda p: p['s']['receiving_yards'] / p['games'], 0.4),
                (lambda p: p['s']['target_share'] / p['games'], 0.2)],
               lambda p: dict(tgt=round(p['s']['targets']), rec=round(p['s']['receptions']), yds=round(p['s']['receiving_yards']),
                              td=round(p['s']['receiving_tds']), yds_g=round(p['s']['receiving_yards'] / p['games'], 1),
                              epa_tgt=round(p['s']['receiving_epa'] / p['s']['targets'], 2))),
        'EDGE': (lambda p: p['games'] >= 3,
                 [(lambda p: (p['s']['def_sacks'] + 0.5 * p['s']['def_qb_hits'] + 0.5 * p['s']['def_tackles_for_loss']) / p['games'], 0.8),
                  (lambda p: p['s']['def_fumbles_forced'] / p['games'], 0.2)],
                 lambda p: dict(sacks=p['s']['def_sacks'], qb_hits=round(p['s']['def_qb_hits']), tfl=round(p['s']['def_tackles_for_loss']),
                                ff=round(p['s']['def_fumbles_forced']), tackles=round(p['s']['def_tackles_solo'] + p['s']['def_tackle_assists']))),
        'LB': (lambda p: p['games'] >= 3,
               [(lambda p: (p['s']['def_tackles_solo'] + 0.5 * p['s']['def_tackle_assists']) / p['games'], 0.4),
                (lambda p: (p['s']['def_tackles_for_loss'] + p['s']['def_sacks'] + 0.5 * p['s']['def_qb_hits']) / p['games'], 0.35),
                (lambda p: (2 * p['s']['def_interceptions'] + p['s']['def_pass_defended'] + 2 * p['s']['def_fumbles_forced']) / p['games'], 0.25)],
               lambda p: dict(tackles=round(p['s']['def_tackles_solo'] + p['s']['def_tackle_assists']), tfl=round(p['s']['def_tackles_for_loss']),
                              sacks=p['s']['def_sacks'], int=round(p['s']['def_interceptions']), pd=round(p['s']['def_pass_defended']))),
        'CB': (lambda p: p['games'] >= 3,
               [(lambda p: (3 * p['s']['def_interceptions'] + p['s']['def_pass_defended']) / p['games'], 0.75),
                (lambda p: p['s']['def_tackles_solo'] / p['games'], 0.25)],
               lambda p: dict(int=round(p['s']['def_interceptions']), pd=round(p['s']['def_pass_defended']),
                              tackles=round(p['s']['def_tackles_solo'] + p['s']['def_tackle_assists']), td=round(p['s']['def_tds']))),
        'K': (lambda p: p['s']['fg_att'] >= 5,
              [(lambda p: (p['s']['fg_made'] + 1) / (p['s']['fg_att'] + 2), 0.6),
               (lambda p: p['s']['fg_made'] / p['games'], 0.2),
               (lambda p: p['s']['fg_made_50_59'] + p['s']['fg_made_60_'], 0.2)],
              lambda p: dict(fg=f"{p['s']['fg_made']:.0f}/{p['s']['fg_att']:.0f}", fg_pct=round(100 * p['s']['fg_made'] / p['s']['fg_att'], 1),
                             long=round(max(p['s'].get('fg_long', 0), 0)), fifty_plus=round(p['s']['fg_made_50_59'] + p['s']['fg_made_60_']),
                             pat=f"{p['s']['pat_made']:.0f}/{p['s']['pat_att']:.0f}")),
    }
    spec['TE'] = (lambda p: p['s']['targets'] >= 15, spec['WR'][1], spec['WR'][2])
    spec['DL'] = spec['EDGE']
    spec['S'] = (lambda p: p['games'] >= 3,
                 [(lambda p: (3 * p['s']['def_interceptions'] + p['s']['def_pass_defended']) / p['games'], 0.6),
                  (lambda p: (p['s']['def_tackles_solo'] + 0.5 * p['s']['def_tackle_assists']) / p['games'], 0.4)],
                 spec['CB'][2])
    out = {}
    for pos, (eligible, parts, show) in spec.items():
        pool = [p for p in P.values() if p['pos'] == pos and eligible(p)]
        if len(pool) < 3:
            continue
        score = [0.0] * len(pool)
        for fn, wt in parts:
            for i, z in enumerate(_z([fn(p) for p in pool])):
                score[i] += wt * z
        lo, hi = min(score), max(score)
        ranked = sorted(zip(score, pool), key=lambda x: -x[0])
        out[pos] = [dict(rank=i, id=p['id'], name=p['name'], team=p['team'], games=p['games'],
                         rating=round(100 * (s - lo) / (hi - lo)) if hi > lo else 50, **show(p))
                    for i, (s, p) in enumerate(ranked, 1)]
    return out


def project_from(history, prior, opp_factor, pos, params=None):
    """{stat: projection} for one player from his games this season (newest first) and last season's averages."""
    params = params or {}
    out = {}
    for k in PROJ[pos]:
        decay, prior_games, opp_w = params.get(f"{pos} {k}", (DECAY, PRIOR_GAMES, OPP_WEIGHT))
        w = [decay ** i for i in range(len(history))]
        num, den = sum(wi * f(g[k]) for wi, g in zip(w, history)), sum(w)
        if prior is not None:
            num += prior_games * prior.get(k, 0.0); den += prior_games
        base = num / den if den else 0.0
        out[k] = round(base * (1 + opp_w * (opp_factor.get(k, 1.0) - 1)), 2)
    return out


def panel(season):
    """({player id: games, oldest first}, {(team, week): team totals}). A game with offensive snaps and no stat line counts as zeros."""
    games, by_name, who = {}, {}, {}
    for r in load(season):
        g = group(r['position'])
        if g not in PROJ:
            continue
        team = FIX.get(r.get('team'), r.get('team'))
        d = dict(id=r['player_id'], name=r['player_display_name'], pos=g, week=int(r['week']), team=team,
                 opp=r.get('opponent_team'), snap=None, **{k: f(r.get(k)) for k in STATS})
        games[(d['id'], d['week'])] = by_name[(d['week'], team, short(d['name']))] = d
        who[(team, short(d['name']))] = d
    try:
        with open(nflv.get('snaps', season), encoding='utf-8') as fh:
            for r in csv.DictReader(fh):
                if r['game_type'] != 'REG' or group(r['position']) not in PROJ or f(r['offense_pct']) <= 0:
                    continue
                team, week = FIX.get(r['team'], r['team']), int(r['week'])
                key = (week, team, short(r['player']))
                if key in by_name:
                    by_name[key]['snap'] = f(r['offense_pct'])
                elif key[1:] in who and who[key[1:]]['pos'] == group(r['position']):
                    k = who[key[1:]]
                    games.setdefault((k['id'], week), dict(k, week=week, opp=FIX.get(r['opponent'], r['opponent']),
                                                           snap=f(r['offense_pct']), **{s: 0.0 for s in STATS}))
    except OSError:
        pass
    players, teams = defaultdict(list), {}
    for (pid, week), d in sorted(games.items(), key=lambda kv: kv[0][1]):
        players[pid].append(d)
        t = teams.setdefault((d['team'], week), dict.fromkeys(STATS, 0.0))
        for k in STATS:
            t[k] += d[k]
    return players, teams

def context(season):
    """Everything the projections need for one season; prior-season numbers come from the season before."""
    players, teams = panel(season)
    try:
        prev = totals(load(season - 1))
    except OSError:
        prev = {}
    means, eff = {}, {}
    for pos, stats in PROJ.items():
        pool = [p for p in prev.values() if p['pos'] == pos and p['games'] >= 4]
        for k in stats:
            means[pos, k] = sum(p['s'][k] / p['games'] for p in pool) / len(pool) if pool else 0.0
            n = sum(p['s'][OPPORTUNITY[k]] for p in pool)
            eff[pos, k] = sum(p['s'][k] for p in pool) / n if n else 0.0
    return dict(players=players, teams=teams, prev=prev, means=means, eff=eff, rows=load(season), opp={})


def _wsum(values, decay):
    """Recency-weighted sum of values listed newest first."""
    total, w = 0.0, 1.0
    for v in values:
        total += w * v; w *= decay
    return total


def _share(C, games, k, decay=0.75):
    """The player's recency-weighted share of his team's `k` in the games he played (games newest first)."""
    den = _wsum([C['teams'][g['team'], g['week']][k] for g in games], decay)
    return _wsum([g[k] for g in games], decay) / den if den else 0.0


def features(C, pid, pos, team, opp, week):
    """({stat: feature list}, {stat: simple blend}) from games before `week`, or None with fewer than two games."""
    h = [g for g in reversed(C['players'].get(pid, [])) if g['week'] < week]
    if len(h) < 2:
        return None
    if week not in C['opp']:
        C['opp'][week] = opponent_factors(C['rows'], week)
    oppf = C['opp'][week].get((opp, pos), {})
    p = C['prev'].get(pid)
    prior = {k: p['s'][k] / p['games'] for k in PROJ[pos]} if p and p['games'] >= 4 else None
    simple = project_from(h, prior, {}, pos, {f'{pos} {k}': (DECAY, PRIOR_GAMES, 0.0) for k in PROJ[pos]})
    team_games = [t for (tm, w), t in sorted(C['teams'].items(), key=lambda x: -x[0][1]) if tm == team and w < week]
    snaps = [g for g in h if g['snap'] is not None]
    recent_snap = _wsum([g['snap'] for g in snaps], 0.5) / _wsum([1.0] * len(snaps), 0.5) if snaps else 0.0
    X = {}
    for k in PROJ[pos]:
        o = OPPORTUNITY[k]
        volume = _wsum([t[o] for t in team_games], 0.85) / _wsum([1.0] * len(team_games), 0.85) if team_games else 0.0

        def usage(stat):
            m = SHRINK[stat]
            num = _wsum([g[stat] for g in h], 0.97) + (p['s'][stat] if p else 0.0) + m * C['eff'][pos, stat]
            den = _wsum([g[o] for g in h], 0.97) + (p['s'][o] if p else 0.0) + m
            return _share(C, h, o) * volume * num / den
        base = simple[k]
        per_snap = _wsum([g[k] for g in snaps], 0.85) / (_wsum([g['snap'] for g in snaps], 0.85) or 1.0)
        X[k] = [base, sum(g[k] for g in h) / len(h), h[0][k], prior[k] if prior else C['means'][pos, k],
                usage(k), recent_snap * per_snap if snaps else base, base / len(h), C['means'][pos, k] / len(h),
                usage(YARDS[k]) if k in YARDS else 0.0, (oppf.get(k, 1.0) - 1) * base]
    return X, simple


def shown(pos, simple):
    """Whether a player has enough of a role to be listed."""
    volume = simple.get('passing_yards', 0) + simple.get('rushing_yards', 0) + simple.get('receiving_yards', 0)
    return volume >= 15 and not (pos == 'QB' and simple['passing_yards'] < 120)


def fit_line(X, y, ridge=0.01):
    """[intercept, coefficients...] of a ridge regression; the penalty is on standardised columns."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    mean, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mean) / sd
    b = np.linalg.solve(Z.T @ Z + ridge * len(y) * np.eye(Z.shape[1]), Z.T @ (y - y.mean())) / sd
    return [float(y.mean() - mean @ b)] + [float(v) for v in b]


def predict(line, x):
    return max(0.0, line[0] + sum(b * v for b, v in zip(line[1:], x)))


def training_cases(season, starters):
    """(pos, features, simple blend, actual game, season) for every listed player-game. Quarterbacks: the starter only."""
    C = context(season)
    for pid, games in C['players'].items():
        for g in games:
            if g['pos'] == 'QB' and pid not in starters:
                continue
            if g['pos'] == 'QB' and (season, g['week'], g['team']) != starters[pid].get((season, g['week'], g['team'])):
                continue
            made = features(C, pid, g['pos'], g['team'], g['opp'], g['week'])
            if made and shown(g['pos'], made[1]):
                yield g['pos'], made[0], made[1], g, season


def starting_qbs():
    """{player id: {(season, week, team): (season, week, team)}} from the schedule file."""
    import teamrate
    teamrate.ensure_all_games()
    out = defaultdict(dict)
    with open(teamrate.ALL_GAMES, encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            for side in ('home', 'away'):
                key = (int(r['season']), int(r['week']), FIX.get(r[side + '_team'], r[side + '_team']))
                out[r[side + '_qb_id']][key] = key
    return out


def opponent_factors(rows, before_week=99):
    """{(defense team, position): {stat: allowed per game / league average}}."""
    allowed = defaultdict(lambda: defaultdict(float)); games = defaultdict(set)
    for r in rows:
        if int(r['week']) >= before_week:
            continue
        pos = group(r['position'])
        if pos not in PROJ:
            continue
        games[r['opponent_team']].add(r['week'])
        for k in PROJ[pos]:
            allowed[(r['opponent_team'], pos)][k] += f(r[k])
    league = defaultdict(lambda: defaultdict(list))
    per = {}
    for (team, pos), d in allowed.items():
        n = max(len(games[team]), 1)
        per[(team, pos)] = {k: v / n for k, v in d.items()}
        for k, v in per[(team, pos)].items():
            league[pos][k].append(v)
    return {key: {k: (v / (sum(league[key[1]][k]) / len(league[key[1]][k])) if sum(league[key[1]][k]) else 1.0)
                  for k, v in d.items()} for key, d in per.items()}


def projections(season, upcoming, out_players=frozenset(), now=None):
    """Next-game projections for every regular at QB/RB/WR/TE whose team plays in `upcoming`
    ({team: (opponent, week, day)}). Players in out_players, (team, name) or (team, id), are listed as out.
    now: {player_id: (team, roster status)} from rosters.current, so a traded player faces his new team's opponent."""
    coef = json.load(open('projection_params.json'))['coef']
    C = context(season)
    out = []
    for pid, games in C['players'].items():
        latest = games[-1]
        pos = latest['pos']
        team, status = (now or {}).get(pid, (latest['team'], 'ACT'))
        # On injured reserve, or joined on a practice squad. Quarterbacks are left to the depth chart, which names the starter.
        inactive = pos != 'QB' and (status == 'RES' or team != latest['team'] and status != 'ACT')
        if team not in upcoming:
            continue
        opp_team, week, day = upcoming[team]
        made = features(C, pid, pos, team, opp_team, week)
        if not made or not shown(pos, made[1]):
            continue
        proj = {k: round(predict(coef[f'{pos} {k}'], x), 2) for k, x in made[0].items()}
        out.append(dict(name=latest['name'], pos=pos, team=team, opp=opp_team, week=week, day=day,
                        out=inactive or (team, pid) in out_players or (team, latest['name']) in out_players, **proj))
    return sorted(out, key=lambda p: (p['pos'], -(p.get('passing_yards', 0) + p.get('rushing_yards', 0) + p.get('receiving_yards', 0))))


def tune(first=2014, last=None):
    """Fit each stat's line on `first`..`last` and write projection_params.json. research/players_proj_eval.py tests it."""
    import datetime
    last = last or nflv.current_season() - 2
    starters = starting_qbs()
    data = defaultdict(lambda: ([], []))
    for season in range(first, last + 1):
        for pos, X, _, actual, _ in training_cases(season, starters):
            for k, x in X.items():
                data[f'{pos} {k}'][0].append(x); data[f'{pos} {k}'][1].append(actual[k])
    old = json.load(open('projection_params.json'))
    old.update(made=datetime.date.today().isoformat(), tuned_on=list(range(first, last + 1)),
               coef={k: [round(v, 6) for v in fit_line(*d)] for k, d in data.items()})
    json.dump(old, open('projection_params.json', 'w'), indent=1)


if __name__ == '__main__':
    tune()
