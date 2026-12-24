"""Refresh everything the app shows and write site/data.json.
Run: python pipeline.py   (the app's Refresh button and the scheduled tasks call this)"""
import contextlib, datetime, glob, io, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

import alltime, build, fetch, lineup, nflv, players, qb_adjust, rosters, teamstats, units  # noqa: E402
from model import load_games  # noqa: E402
from teams import display_abbr  # noqa: E402


def step(label, fn):
    """Run one stage quietly; a failed stage is reported in the data instead of stopping the refresh. So is a part
    that a stage skipped: stages print those as a line in parentheses."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            fn()
        skipped = [l.strip('()') for l in out.getvalue().splitlines() if l.startswith('(')]
        return f"{label}: {'; '.join(skipped)}" if skipped else None
    except (Exception, SystemExit) as e:              # fetch.py refuses a bad download with sys.exit
        return f"{label}: {type(e).__name__}: {e}"


def scorecard(season):
    """This season's picks, as last shown before kickoff, against the results: record, average miss, and how often favorites won at each win chance."""
    games = load_games()
    margin = {g['id']: g['margin'] for g in games if g['season'] == season and g['margin'] is not None}
    rows = []
    for i, p in build.archived_picks(games).items():
        if i in margin:
            home = p['home_margin'] > 0
            rows.append(dict(week=p['week'], p=p['home_win'] if home else 1 - p['home_win'], won=None if margin[i] == 0 else home == (margin[i] > 0),
                             miss=abs(p['home_margin'] - margin[i]), line=p['line'], line_miss=None if p['line'] is None else abs(p['line'] - margin[i]),
                             line_won=None if not p['line'] or margin[i] == 0 else (p['line'] > 0) == (margin[i] > 0)))
    if not rows:
        return None
    graded = [r for r in rows if r['won'] is not None]
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    record = lambda rs, k='won': dict(right=sum(r[k] is True for r in rs), wrong=sum(r[k] is False for r in rs))
    both = [r for r in rows if r['line'] is not None]
    bands = [(lo, hi, [r for r in graded if lo <= r['p'] < hi]) for lo, hi in ((0, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01))]
    return dict(**record(rows), ties=len(rows) - len(graded), brier=mean([(r['p'] - r['won']) ** 2 for r in graded]),
                miss=mean([r['miss'] for r in both]), line_miss=mean([r['line_miss'] for r in both]), line=record(both, 'line_won'), line_games=len(both),
                bands=[dict(lo=round(100 * lo) or 50, hi=min(round(100 * hi), 100), games=len(rs), said=mean([r['p'] for r in rs]), won=mean([r['won'] for r in rs])) for lo, hi, rs in bands if rs],
                weeks=[dict(week=w, **record([r for r in rows if r['week'] == w]), miss=mean([r['miss'] for r in rows if r['week'] == w])) for w in sorted({r['week'] for r in rows})])


def rank_history(season):
    """Every saved weekly ranking: the weeks, and each team's rank in them (None where a week has no rank for it)."""
    files = [json.load(open(p)) for p in sorted(glob.glob(f'history/{season}-w*.json'))]
    return dict(weeks=[f['week'] for f in files], ranks={t: [f['ranks'].get(t) for f in files] for t in sorted({t for f in files for t in f['ranks']})})


def recent_results(season):
    """Last completed week: each game's score and whether the model's archived pick was right."""
    import csv
    games = [r for r in csv.DictReader(open('data/games.csv')) if r['season'] == str(season) and r['home_score']]
    if not games:
        return []
    week = max(int(r['week']) for r in games)
    picks = build.archived_picks(load_games())
    out = []
    for r in games:
        if int(r['week']) != week:
            continue
        hs, as_ = int(r['home_score']), int(r['away_score'])
        p = picks.get(r['game_id'])
        right = None if not p or hs == as_ else (p['home_margin'] > 0) == (hs > as_)
        out.append(dict(week=week, away=display_abbr(r['away_team']), home=display_abbr(r['home_team']), away_score=as_,
                        home_score=hs, pick_margin=p['home_margin'] if p else None, right=right))
    return out


def main():
    errors = [e for e in (step('scores', fetch.main), step('rankings', build.main), step('units', units.main)) if e]
    season = nflv.current_season()
    league = json.load(open('league_data.json'))
    unit = json.load(open('units.json'))
    off = {u['abbr']: u for u in unit['offense']}
    de = {u['abbr']: u for u in unit['defense']}
    stats = {display_abbr(t): rows for t, rows in teamstats.table(season).items()}
    power = []
    for t in league['teams']:
        a = t['abbr']
        power.append(dict(pos=t['pos'], team=t['team'], abbr=a, record=t['record'], rating=t['rating'], score_rating=t.get('score_rating'), move=t['move'],
                          margin=t['margin'], sos=t['sos'], sos_rank=t['sos_rank'], off_rank=off[a]['rank'],
                          off_epa=off[a]['epa_per_play'], def_rank=de[a]['rank'], def_epa=de[a]['epa_per_play_allowed'],
                          **{k: t[k] for k in ('sow', 'sow_rank', 'sow_best', 'sow_worst', 'rating_sd', 'off_pts', 'def_pts', 'parts', 'buckets', 'traits') if k in t}))
    if power and all('off_pts' in p for p in power):          # SAM team ratings: offense and defense ranks and the 60-99 card numbers come from them
        import teamrate
        if any('Injuries' not in p['parts'] for p in power):
            errors.append('injuries: the injury report or snap counts could not be read, so the ratings ignore missing regulars')
        for key, rk in (('off_pts', 'off_rank'), ('def_pts', 'def_rank')):
            for p in power:
                p[rk] = 1 + sum(q[key] > p[key] for q in power)
        teamrate.rank_ranges(power)
        for p in power:
            p['ovr'], p['off_ovr'], p['def_ovr'] = teamrate.ovr(p['rating']), teamrate.ovr(p['off_pts'], 3.0), teamrate.ovr(p['def_pts'], 3.0)
    # next game per team, and who will not play, for the projections
    nxt = {}
    for g in sorted(league['upcoming'], key=lambda g: g['day']):
        for team, opp in ((g['home'], g['away']), (g['away'], g['home'])):
            nxt.setdefault(team, (opp, g['week'], g['day']))
    raw = {('LA' if t == 'LAR' else t): (('LA' if o == 'LAR' else o), w, d) for t, (o, w, d) in nxt.items()}
    out_players = set()                               # (team, name) and (team, stat-file id), because sources spell names differently
    try:
        ss, gsis = lineup.Season(season), rosters.pfr_to_gsis(season)
        for team, (_, week, _) in raw.items():
            for n, _, why, _ in ss.missing_players(team, week):
                if why in ('Out', 'Doubtful', 'missed last game'):
                    out_players |= {(team, n), (team, gsis.get(ss.pfr.get((team, ss.key(team, n)))))}
        qb1 = {t: n for t, (n, _, _) in qb_adjust.starters(season).items()}
    except Exception as e:
        errors.append(f"injuries: {e}")
        qb1 = {}
    try:
        now = rosters.current(season)
        if rosters.latest_week(season) < league['week']:
            errors.append(f"rosters: the roster file stops at week {rosters.latest_week(season)}, so recent trades may be missing")
    except Exception as e:
        errors.append(f"rosters: {type(e).__name__}: {e}; teams are from each player's last game")
        now = {}
    for s in (season - 1, season):
        try:
            nflv.get('snaps', s)
        except Exception as e:
            errors.append(f"snap counts {s}: {type(e).__name__}: {e}; defender ratings and projections may be missing snap data")
    proj = []
    for p in players.projections(season, raw, frozenset(out_players), now):
        if p['pos'] == 'QB' and qb1 and p['team'] in qb1 and lineup.short(p['name']) != lineup.short(qb1[p['team']]):
            continue                                  # only the current starting QB gets a passing projection
        p['team'], p['opp'] = display_abbr(p['team']), display_abbr(p['opp'])
        proj.append(p)
    ranks = None
    try:                                              # SAM player ratings (playerrate.py); the old position scores are the fallback
        import playerrate
        if playerrate.load():
            ranks = playerrate.rankings(season)
    except Exception as e:
        errors.append(f"player ratings: {e}")
    if not ranks:
        ranks = players.rankings(season)
    moves = rosters.apply(ranks, now)
    for rows in ranks.values():
        for r in rows:
            r['team'] = display_abbr(r['team'])
    params = json.load(open('params.json'))
    lw = json.load(open('lineup_weights.json')) if os.path.exists('lineup_weights.json') else {}
    pp = json.load(open('projection_params.json')) if os.path.exists('projection_params.json') else {}
    blend = json.load(open('blend_scorecard.json')) if os.path.exists('blend_scorecard.json') else None   # from SAM's sam_model.py
    sam = json.load(open('sam_params.json')) if os.path.exists('sam_params.json') else None
    bench = json.load(open('research/nfelo_bench.json')) if os.path.exists('research/nfelo_bench.json') else {}
    tr_p = json.load(open('rating_params.json')) if os.path.exists('rating_params.json') else None
    pl_p = json.load(open('player_params.json')) if os.path.exists('player_params.json') else None
    ratings_info = dict(team={k: tr_p[k] for k in ('trained_on', 'tested_on', 'test', 'book_inputs')} if tr_p else None,
                        players={k: pl_p[k] for k in ('trained_on', 'tested_on', 'test')} if pl_p else None)
    season_so_far, playoffs = {}, []

    def history_step():
        season_so_far.update(scorecard=scorecard(season), rank_history=rank_history(season))

    def playoff_step():                               # playoff chances from the ratings (simulate.py)
        import simulate
        for p, tier in zip(power, simulate.tiers(power)):
            p['tier'] = tier
        playoffs.extend(simulate.run(league))
    errors += [e for e in (step('season so far', history_step), step('playoff chances', playoff_step)) if e]
    fantasy = {}

    def fantasy_step():                               # Sleeper league lineup, bench, waivers (fantasy_league.py)
        import fantasy_league
        fantasy.update(fantasy_league.run())
    errors += [e for e in (step('all-time lists', alltime.refresh),) if e]
    err = step('fantasy', fantasy_step)
    if err:
        errors.append(err)
    data = dict(
        updated=datetime.datetime.now().strftime('%a %b %d, %I:%M %p'), season=season, week=league['week'],
        through=league['through'], power=power, team_stats=stats, games=league['upcoming'], results=recent_results(season),
        quarterbacks=unit['quarterbacks'], players=ranks, projections=proj,
        model=dict(game=params.get('tested', {}), lineup=dict(train=lw.get('train'), test=lw.get('test'), weights=lw.get('weights')),
                   projections=pp.get('test', {}), blend=blend,
                   sam=dict({k: sam[k] for k in ('trained_on', 'tested_on', 'test')}, nfelo={k: bench[k] for k in ('nfelo_model', 'nfelo_blend') if k in bench}) if sam else None, pick_record=league.get('pick_record'), ratings=ratings_info),
        playoffs=playoffs, **season_so_far, fantasy=fantasy or None,
        errors=errors)
    os.makedirs('site', exist_ok=True)
    with open('site/data.json.tmp', 'w', encoding='utf-8') as f:
        json.dump(data, f)
    os.replace('site/data.json.tmp', 'site/data.json')
    print(f"site/data.json written: {len(power)} teams, {len(data['games'])} games, {len(proj)} projections, "
          f"{sum(len(v) for v in ranks.values())} ranked players; errors: {errors or 'none'}")
    print(f"{len(moves)} ranked players changed teams since their last game: " + '; '.join(f"{n} {a} -> {b}" for n, a, b in moves))


if __name__ == '__main__':
    main()
