"""All-time lists since 1999 (the first season with play-by-play): the best team seasons, franchise averages,
the best player seasons and the best careers, all from SAM's own ratings. Regular season only.

  python alltime.py     # rebuilds everything (a few minutes; run when the ratings are refitted) -> alltime_base.json, site/alltime.json
  pipeline.py calls refresh(), which adds the seasons since alltime_base.json (normally just this one) in seconds.

Team seasons: the fitted rating (teamrate.py) from that season's games alone, no carry-over from the year before.
Player seasons: the fitted value per game (playerrate.py) from that season alone, compared with the other
qualifying players at the position THAT season, so eras with more passing do not swamp earlier ones.
Careers: season value above a replacement-level regular (the 20th percentile of qualifiers), times games, summed.
Careers that began before 1999 only count from 1999 on.
"""
import json, os
from collections import defaultdict
import numpy as np
import pandas as pd
import nflv, playerrate as pr, teamrate
from teams import ABBRS, display_abbr, name

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'alltime_base.json')


def team_rows(seasons, games, qb_first):
    sp = teamrate.load()
    R = teamrate.Ratings(seasons, sp['k'], 0.0, 1.0)
    qb, _ = teamrate.qb_values(games, first=qb_first)
    g = games[games.home_score.notna()]
    rows = []
    for s in seasons:
        gs = g[g.season == s]
        if not len(gs):
            continue
        q, rec = defaultdict(list), defaultdict(lambda: [0, 0, 0, 0.0])
        for r in gs.itertuples():
            m = r.home_score - r.away_score
            for t, x, lv in ((r.home_team, m, qb[r.game_id][0]), (r.away_team, -m, qb[r.game_id][1])):
                q[t].append(lv); rec[t][0 if x > 0 else 1 if x < 0 else 2] += 1; rec[t][3] += x
        pts = teamrate.team_points(R.features(s, 99), sp, {t: float(np.mean(v)) for t, v in q.items()})
        done = len(gs) >= 16 * 15
        for t in ABBRS:
            if t not in rec:
                continue
            w, l, ties, tot = rec[t]; n = w + l + ties
            v = pts[t]
            rows.append(dict(season=s, team=name(t), abbr=display_abbr(t), record=f'{w}-{l}' + (f'-{ties}' if ties else ''), margin=round(tot / n, 1),
                             rating=round(float(v['rating']), 1), off=round(float(v['off']), 1), **{'def': round(float(v['def']), 1)},
                             st=round(float(v['parts']['Special teams']), 1), complete=bool(done)))
    return rows


def franchises(rows):
    fr = defaultdict(list)
    for r in rows:
        if r['complete']:
            fr[r['abbr']].append(r)
    label = lambda x: f"{x['season']} ({x['rating']:+.1f})"
    out = sorted((dict(team=v[0]['team'], abbr=a, seasons=len(v), avg=round(float(np.mean([x['rating'] for x in v])), 2),
                       best=label(max(v, key=lambda x: x['rating'])), worst=label(min(v, key=lambda x: x['rating']))) for a, v in fr.items()), key=lambda r: -r['avg'])
    return [dict(r, rank=i) for i, r in enumerate(out, 1)]


def add_players(seasons, best, careers):
    """Adds these seasons to best ({pos: season rows}) and careers ({pos: {player id: running career}})."""
    P = pr.load(); df = pr.all_weeks(seasons[0], seasons[-1])
    for pos in pr.POSITIONS:
        rows, car = best.setdefault(pos, []), careers.setdefault(pos, {})
        for s in seasons:
            t = pr.totals(df, s, 99, 0.0)
            q = pr.estimate(t, pos, P['pos'][pos])
            if len(q) < 8:
                continue
            full = df[(df.season == s)].week.nunique() >= 15
            z = (q.value - q.value.mean()) / (q.value.std() or 1.0)
            floor = np.quantile(q.value, 0.2)
            for pid, r in q.assign(z=z).iterrows():
                o = pr.ovr(r.z)
                c = car.setdefault(pid, dict(total=0.0, seasons=0, games=0, peak=0, peak_season=None, name='', teams=[], first=s, last=s))
                c['total'] = round(c['total'] + max(float(r.value - floor), 0.0) * r.cur_games, 4)
                c['seasons'] += 1; c['games'] += int(r.cur_games); c['name'] = r['name']; c['last'] = s
                if display_abbr(r.team) not in c['teams']:
                    c['teams'].append(display_abbr(r.team))
                if o > c['peak']:
                    c['peak'], c['peak_season'] = o, s
                if r.cur_games >= (10 if full else 99):
                    rows.append(dict(season=s, name=r['name'], team=display_abbr(r.team), games=int(r.cur_games), ovr=o, z=round(float(r.z), 2),
                                     value=round(float(r.value), 2), **{k: v for k, v in pr.SHOW[pos](t.loc[pid]).items()}))
        rows.sort(key=lambda r: -r['z'])
        del rows[150:]


def career_rows(car):
    top = sorted(car.values(), key=lambda c: -c['total'])[:100]
    return [dict(rank=i, name=c['name'], teams=', '.join(c['teams'][:4]), years=f"{c['first']}-{c['last']}", seasons=c['seasons'], games=c['games'],
                 total=round(c['total'], 1), peak=c['peak'], peak_season=c['peak_season']) for i, c in enumerate(top, 1)]


def write_base(last):
    """Everything through `last`, a finished season: it never changes until the ratings are refitted."""
    teamrate.ensure_all_games()
    seasons, best, careers = range(teamrate.FIRST, last + 1), {}, {}
    rows = team_rows(seasons, pd.read_csv(teamrate.ALL_GAMES), teamrate.FIRST)
    add_players(seasons, best, careers)
    json.dump(dict(last=last, team_seasons=rows, player_seasons=best, careers=careers), open(BASE, 'w'))


def refresh():
    """site/alltime.json from alltime_base.json plus the seasons since. This season's quarterback values start three seasons back, as in the live rating."""
    last = nflv.current_season()
    base = json.load(open(BASE))
    rows, best, careers = base['team_seasons'], base['player_seasons'], base['careers']
    games = pd.read_csv(os.path.join(HERE, 'data', 'games.csv'))
    since = [s for s in range(base['last'] + 1, last + 1) if len(games[(games.season == s) & games.home_score.notna()])]
    if since:
        rows += team_rows(since, games, max(int(games.season.min()), since[0] - 3))
        add_players(since, best, careers)
    rows.sort(key=lambda r: -r['rating'])
    out = dict(made=str(pd.Timestamp.today().date()), first=teamrate.FIRST, last=since[-1] if since else base['last'],
               team_seasons=[dict(r, rank=i) for i, r in enumerate(rows, 1)], franchises=franchises(rows),
               player_seasons={p: [dict(r, rank=i) for i, r in enumerate(v, 1)] for p, v in best.items()},
               player_careers={p: career_rows(c) for p, c in careers.items()})
    path = os.path.join(HERE, 'site', 'alltime.json')
    with open(path + '.tmp', 'w') as f:
        json.dump(out, f)
    os.replace(path + '.tmp', path)
    return out


if __name__ == '__main__':
    write_base(nflv.current_season() - 1)
    out = refresh()
    print('best team seasons:', [(r['season'], r['abbr'], r['record'], r['rating']) for r in out['team_seasons'][:10]])
    print('franchises:', [(r['abbr'], r['avg']) for r in out['franchises'][:5]])
    for pos in pr.POSITIONS:
        print(pos, 'seasons:', [(r['season'], r['name'], r['ovr']) for r in out['player_seasons'][pos][:5]], 'careers:', [(r['name'], r['total']) for r in out['player_careers'][pos][:5]])
