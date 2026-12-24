"""Build the weekly rankings from the tested model. Writes league_data.json and history/<season>-w<week>.json.
Run: python fetch.py && python build.py   (python backtest.py first when the settings should be re-tuned)"""
import datetime, glob, json, os
import numpy as np
import pandas as pd
from model import Engine, load_games, load_params, predict, win_prob
from multifactor import with_market
from stats import log_tables, players, team_stats
from teams import ABBRS, IDX, display_abbr, name


def lineup_adjustments(season):
    """Function (team, week) -> dict(points, qb, injuries, notes): the backtested lineup correction
    (lineup_weights.json, fitted 2022-24, tested 2025-26) for the current starting QB from today's
    depth chart and the latest injury report. Returns None-adjustments if the feeds can't be reached."""
    import lineup, qb_adjust, rosters
    try:
        w = json.load(open('lineup_weights.json'))
        if not w.get('use'):
            return lambda team, week: {}
        ss = lineup.Season(season)
        qb1 = qb_adjust.starters(season)
    except Exception as e:                       # predictions still work from results alone
        print(f"(lineup adjustments skipped: {e})")
        return lambda team, week: {}
    try:
        now = rosters.by_pfr(season)
    except Exception as e:
        print(f"(team changes not labelled: {e})")
        now = {}
    weights = w['weights']

    def why_missing(ss, team, name, why):
        """A regular who changed teams is listed as gone. The points stay: the team's results still include him."""
        cur = now.get(ss.pfr.get((team, ss.key(team, name))), team)
        if cur == team:
            return why
        return 'released' if cur == rosters.FREE_AGENT else f'now with {display_abbr(cur)}'

    def adj(team, week):
        name, gid, _ = qb1.get(team, (None, None, None))
        qb_pts = weights['qb'] * ss.qb(team, gid, week)
        miss = ss.missing(team, week)
        inj_pts = sum(weights[g] * v for g, v in miss.items())
        notes = []
        if abs(qb_pts) >= 0.1 and name:
            notes.append(f"{name} starting instead of the usual QB ({qb_pts:+.1f})")
        notes += [f"{n} ({pos}, {why_missing(ss, team, n, why)})" for n, pos, why, _ in ss.missing_players(team, week)[:5]]
        return dict(points=round(qb_pts + inj_pts, 1), qb=round(qb_pts, 1), injuries=round(inj_pts, 1), notes=notes)
    return adj


def sam_model(season):
    """SAM's picks (multifactor.py, sam_params.json). None when the fitted parameters or the feeds are unavailable."""
    import multifactor, qb_adjust
    sp = multifactor.load()
    if not sp:
        return None
    try:
        return multifactor.Picks(sp, season, {t: gid for t, (_, gid, _) in qb_adjust.starters(season).items()})
    except Exception as ex:
        print(f"(SAM model skipped: {ex})")
        return None


def team_ratings(season, week):
    """SAM's team ratings (teamrate.py, rating_params.json): no sportsbook input. None if the fit or the feeds are missing."""
    try:
        import qb_adjust, teamrate
        if not teamrate.load():
            return None
        try:
            qb1 = {t: gid for t, (_, gid, _) in qb_adjust.starters(season).items()}
        except Exception as ex:
            print(f"(depth charts skipped, team ratings use each team's recent quarterbacks: {ex})")
            qb1 = None
        return teamrate.current(season, week, 'data/games.csv', qb1)
    except Exception as ex:
        print(f"(team ratings skipped: {ex})")
        return None


def short_date(iso):
    d = datetime.date.fromisoformat(iso)
    return f"{d:%b} {d.day}"


def standings(played, rating):
    """Wins, losses, ties, games and point margin per team, plus strength of schedule
    as the average current rating of the opponents faced."""
    out = {t: dict(w=0, l=0, t=0, gp=0, pts=0) for t in ABBRS}
    opp = {t: [] for t in ABBRS}
    for g in played:
        for team, other, m in ((g['home'], g['away'], g['margin']), (g['away'], g['home'], -g['margin'])):
            s = out[team]
            s['gp'] += 1; s['pts'] += m
            s['w' if m > 0 else 'l' if m < 0 else 't'] += 1
            opp[team].append(rating[IDX[other]])
    return out, {t: float(np.mean(opp[t])) for t in ABBRS}


def strength_of_wins(played, rating, hfa, sigma):
    """Wins above an average team: for every game, the result (1 win, 0.5 tie, 0 loss) minus the chance a
    league-average team wins that same game (same opponent, same site), summed over the season. Beating a
    good team adds a lot, losing to a bad one costs a lot. Opponents are judged by their current rating
    (points), not their record. Returns {team: dict(score, best, worst)}; best and worst are
    (opponent, value) for the most valuable result and the most costly one."""
    avg = float(np.mean(rating))
    out = {t: dict(score=0.0, best=None, worst=None) for t in ABBRS}
    for g in played:
        h = 0.0 if g['neutral'] else hfa
        for team, other, m, site in ((g['home'], g['away'], g['margin'], h), (g['away'], g['home'], -g['margin'], -h)):
            v = (1.0 if m > 0 else 0.5 if m == 0 else 0.0) - win_prob(avg - rating[IDX[other]] + site, sigma)
            s = out[team]
            s['score'] += v
            if s['best'] is None or v > s['best'][1]:
                s['best'] = (other, v)
            if s['worst'] is None or v < s['worst'][1]:
                s['worst'] = (other, v)
    return out


def order_of(rating):
    return sorted(ABBRS, key=lambda t: (-rating[IDX[t]], t))


def kickoff(g):
    """Start of the game; a missing time counts as the earliest slot, so a late pick is never graded."""
    return pd.Timestamp(f"{g['day']} {g.get('time') or '09:30'}", tz='America/New_York')


CORRECTIONS = 'pick_corrections.json'


def archived_picks(games, folder='history', fixes=None):
    """{game id: the last pick saved before its kickoff}. Picks from before 2026-12-23 carry no time stamp ('made') and
    some were overwritten after kickoff; CORRECTIONS has what was shown before it (from git, research/picks_history.py)."""
    if fixes is None:
        fixes = json.load(open(CORRECTIONS))
    start, picks = {g['id']: kickoff(g) for g in games}, {}
    for path in sorted(glob.glob(f'{folder}/*.json')):
        for pk in json.load(open(path)).get('upcoming', []):
            if pk['id'] not in start:
                continue
            if 'made' not in pk:
                fix = fixes.get(pk['id'], {})
                if fix is not None:
                    picks[pk['id']] = dict(pk, **fix)
            elif pd.Timestamp(pk['made']) < start[pk['id']]:
                picks[pk['id']] = pk
    return picks


def grade_history(games, folder='history', fixes=None):
    """Record of the last pick shown before each kickoff, and of the market line shown next to it."""
    result = {g['id']: g['margin'] for g in games if g['margin'] is not None}
    out = dict(right=0, wrong=0, ties=0, line_right=0, line_wrong=0)
    miss = []
    for i, pk in archived_picks(games, folder, fixes).items():
        m = result.get(i)
        if m is None:
            continue
        if m == 0:
            out['ties'] += 1
            continue
        out['right' if (pk['home_margin'] > 0) == (m > 0) else 'wrong'] += 1
        miss.append((pk['home_win'] - (m > 0)) ** 2)
        if pk.get('line'):
            out['line_right' if (pk['line'] > 0) == (m > 0) else 'line_wrong'] += 1
    return dict(out, brier=round(float(np.mean(miss)), 4) if miss else None)


def main():
    games, p = load_games(), load_params()
    e = Engine(games, p)
    season = max(g['season'] for g in games if g['margin'] is not None)
    played = e.played(season)
    week = max(g['week'] for g in played)
    raw = e.ratings(season, 99)
    score_rating = p['slope'] * raw
    rating, prev_rating = score_rating, (p['slope'] * e.ratings(season, week) if week > 1 else None)
    sam = sam_model(season)
    tr = team_ratings(season, week)                  # no book numbers; falls back to the scores rating, because the game model uses win totals
    if tr:
        rating = np.array([tr[t]['rating'] for t in ABBRS])
        prev_rating = np.array([tr[t]['prev'] for t in ABBRS]) if week > 1 and tr[ABBRS[0]]['prev'] is not None else None
    prev = order_of(prev_rating) if prev_rating is not None else None
    order = order_of(rating)
    st, sos = standings(played, rating)
    gp = {t: st[t]['gp'] for t in ABBRS}
    log_tables(gp)
    stats, qb = team_stats(gp), players()
    sos_rank = {t: i for i, t in enumerate(sorted(ABBRS, key=lambda t: -sos[t]), 1)}
    sow = strength_of_wins(played, rating, p['hfa'], p['sigma'])
    sow_rank = {t: i for i, t in enumerate(sorted(ABBRS, key=lambda t: (-sow[t]['score'], t)), 1)}
    game_note = lambda x: None if x is None else dict(opp=display_abbr(x[0]), value=round(x[1], 2))

    teams = []
    for pos, t in enumerate(order, 1):
        s = st[t]
        o = [x['rank'] for x in stats[t] if x['side'] == 'O']
        d = [x['rank'] for x in stats[t] if x['side'] == 'D']
        prev_pos = prev.index(t) + 1 if prev else pos
        teams.append(dict(
            team=name(t), abbr=display_abbr(t), pos=pos, prev_pos=prev_pos, move=prev_pos - pos,
            record=f"{s['w']}-{s['l']}" + (f"-{s['t']}" if s['t'] else ''), gp=s['gp'],
            rating=round(float(rating[IDX[t]]), 2), score_rating=round(float(score_rating[IDX[t]]), 2), margin=round(s['pts'] / s['gp'], 1),
            sos=round(sos[t], 1), sos_rank=sos_rank[t],
            sow=round(sow[t]['score'], 2), sow_rank=sow_rank[t], sow_best=game_note(sow[t]['best']), sow_worst=game_note(sow[t]['worst']),
            off_avg=round(float(np.mean(o)), 1), def_avg=round(float(np.mean(d)), 1),
            stats=stats[t], player=qb[t],
            **(dict(rating_model='SAM team rating', rating_sd=tr[t]['sd'], off_pts=round(tr[t]['off'], 2), def_pts=round(tr[t]['def'], 2), parts=tr[t]['parts'],
                    buckets=tr[t]['buckets'], traits=tr[t]['traits']) if tr else {})))

    lineup = lineup_adjustments(season)
    upcoming, shown, now = [], archived_picks(games), pd.Timestamp.now('UTC')
    for g in games:
        if g['season'] == season and g['margin'] is None and g['week'] <= week + 1:
            late = kickoff(g) <= now
            if late and g['id'] in shown:          # under way: the pick stays as it was before kickoff
                upcoming.append(shown[g['id']])
                continue
            base = predict(raw, g, p)
            ah, aa = lineup(g['home'], g['week']), lineup(g['away'], g['week'])
            m = base + ah.get('points', 0.0) - aa.get('points', 0.0)
            win, old_m, factors = win_prob(m, p['sigma']), m, None
            if sam:
                try:
                    m, win, factors = sam.predict(g)
                except Exception as ex:
                    print(f"(SAM model skipped for {g['id']}: {ex})")
            mkt = None
            if factors and g['spread'] is not None:
                bm, bwin = with_market(sam.sp, m, g['spread'])
                mkt = dict(margin=round(bm, 1), win=round(bwin, 3), weight_on_sam=sam.sp['blend']['weight_on_sam'])
            upcoming.append(dict(id=g['id'], made=now.isoformat(timespec='seconds'), late=late, week=g['week'], day=g['day'], away=display_abbr(g['away']), home=display_abbr(g['home']),
                                 neutral=g['neutral'], home_margin=round(m, 1), home_win=round(win, 3),
                                 line=g['spread'], results_margin=round(base, 1), lineup_margin=round(old_m, 1),
                                 model='SAM' if factors else 'scores + lineup', factors=factors, sam_market=mkt,
                                 lineup={display_abbr(g['home']): ah, display_abbr(g['away']): aa}))

    out = dict(season=season, week=week, through=short_date(max(g['day'] for g in played)),
               not_yet_played=[f"{name(g['away'])} at {name(g['home'])}" for g in games
                               if g['season'] == season and g['week'] <= week and g['margin'] is None],
               model={k: p[k] for k in ('k', 'carry', 'hfa', 'slope', 'sigma', 'tuned_on', 'tested', 'confidence_tiers')},
               teams=teams, upcoming=upcoming)
    os.makedirs('history', exist_ok=True)
    path = f'history/{season}-w{week:02d}.json'
    # Rebuilding mid-week must not drop picks archived earlier (e.g. Monday night's), or they never get graded.
    archived = json.load(open(path)).get('upcoming', []) if os.path.exists(path) else []
    keep = [p for p in archived if p['id'] not in {u['id'] for u in upcoming}]
    json.dump(dict(season=season, week=week, ranks={x['abbr']: x['pos'] for x in teams},
                   ratings={x['abbr']: x['rating'] for x in teams}, upcoming=keep + upcoming),
              open(path, 'w'), indent=1)
    out['pick_record'] = grade_history(games)
    json.dump(out, open('league_data.json', 'w'), indent=1)

    print(f"{season} week {week}, games through {out['through']}")
    for x in teams:
        mv = f"{'+' if x['move'] > 0 else ''}{x['move']}" if x['move'] else '='
        print(f"{x['pos']:2d} {x['abbr']:4s} {x['record']:6s} {x['rating']:+5.1f}  {mv:>3s}  sos {x['sos']:+.1f}")
    for u in upcoming:
        fav, by = (u['home'], u['home_margin']) if u['home_margin'] > 0 else (u['away'], -u['home_margin'])
        line = '' if u['line'] is None else f"  (line: {u['home']} {-u['line']:+g})"
        print(f"wk{u['week']} {u['away']} at {u['home']}: {fav} by {by:.1f}{line}")


if __name__ == '__main__':
    main()
