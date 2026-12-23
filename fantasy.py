"""Season-long fantasy football projections for QB, RB, WR and TE (default: Marlon's Sleeper league, full PPR).

Each projection uses only information available before the game:
  - the player's own recent production and usage, recency-weighted (each older game counts 15% less) with last
    season as a prior worth 3 games: fantasy points, targets, carries, pass attempts, target share, air-yards share,
    offensive snap share, EPA per game (passing + rushing + receiving); the same usage on a faster decay, the last
    game's snap share and games missed, to catch role changes;
  - team context from the betting market: the team's implied points (total and spread), home or away;
  - the opponent: fantasy points it has allowed to the position this season versus the league (shrunk);
  - the starting quarterback (nflverse schedule): his passing EPA per attempt and whether he differs from the
    team's last starter;
  - injuries: the player's own Questionable tag and the targets and carries left behind by teammates listed Out
    or Doubtful, or who missed the last game without being on the report;
  - depth: the player's share of the opportunities among the available teammates at his position, and for a QB
    whether he is this game's starter;
  - domes (no observed weather: it is not known before kickoff).

A ridge regression per position turns these into a point projection, with an 80% range from how far earlier
projections of that size missed. backtest() fits on 2014-2024 and reports 2025 and 2026 against two simple
baselines (season-to-date average and recency-weighted average), using MAE and
start/sit accuracy (how often the higher-projected of two same-position players outscored the other).

Usage:
  python fantasy.py backtest            # fit, test, write fantasy_params.json
  python fantasy.py week [SEASON WEEK]  # projections for an upcoming week -> fantasy_week.json
"""
import csv, json, math, os, sys, time, urllib.request
from collections import defaultdict
import numpy as np
import nflv, rosters
from lineup import norm

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEDULE_URL = 'https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv'
POS = ('QB', 'RB', 'WR', 'TE')
DECAY, PRIOR_GAMES = 0.85, 3.0
LAST_WEEK = 17                 # the fantasy season ends here

# Sleeper-style scoring. 'ppr' is Marlon's league; league settings can override any key.
SCORING = {
    'ppr': {'pass_yd': 0.04, 'pass_td': 4, 'pass_int': -2, 'pass_2pt': 2, 'rush_yd': 0.1, 'rush_td': 6, 'rush_2pt': 2,
            'rec': 1.0, 'rec_yd': 0.1, 'rec_td': 6, 'rec_2pt': 2, 'fum_lost': -2, 'st_td': 6},
}
SCORING['half'] = dict(SCORING['ppr'], rec=0.5)
# Marlon's Sleeper league "Premier Bois Roundtable": full PPR, 4-pt pass TD, -1 per interception, -2 fumble lost
SCORING['league'] = dict(SCORING['ppr'], pass_int=-1)
SCORING['std'] = dict(SCORING['ppr'], rec=0.0)


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def points(r, sc):
    return (sc['pass_yd'] * f(r['passing_yards']) + sc['pass_td'] * f(r['passing_tds'])
            + sc['pass_int'] * f(r['passing_interceptions']) + sc['pass_2pt'] * f(r['passing_2pt_conversions'])
            + sc['rush_yd'] * f(r['rushing_yards']) + sc['rush_td'] * f(r['rushing_tds'])
            + sc['rush_2pt'] * f(r['rushing_2pt_conversions']) + sc['rec'] * f(r['receptions'])
            + sc['rec_yd'] * f(r['receiving_yards']) + sc['rec_td'] * f(r['receiving_tds'])
            + sc['rec_2pt'] * f(r['receiving_2pt_conversions']) + sc['st_td'] * f(r['special_teams_tds'])
            + sc['rec_td'] * f(r.get('fumble_recovery_tds'))
            + sc['fum_lost'] * max(f(r.get('fumbles_lost_total')),   # the total also has fumbled kick returns
                                   f(r['sack_fumbles_lost']) + f(r['rushing_fumbles_lost']) + f(r['receiving_fumbles_lost'])))


def schedule(hours=6):
    path = os.path.join(HERE, 'cache', 'schedule.csv')
    if not os.path.exists(path) or time.time() - os.path.getmtime(path) > hours * 3600:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = urllib.request.urlopen(SCHEDULE_URL, timeout=120).read()
        open(path + '.tmp', 'wb').write(data)
        os.replace(path + '.tmp', path)
    games = {}
    for g in csv.DictReader(open(path, encoding='utf-8')):
        if g['game_type'] != 'REG':
            continue
        s, w = int(g['season']), int(g['week'])
        spread, total = g['spread_line'], g['total_line']
        outdoor = g['roof'] in ('outdoors', 'open', '')
        for side, other, sign in (('home', 'away', 1), ('away', 'home', -1)):
            implied = None
            if spread != '' and total != '':
                implied = (f(total) + sign * f(spread)) / 2
            games[(s, w, g[side + '_team'])] = {
                'opp': g[other + '_team'], 'home': 1.0 if side == 'home' and g['location'] == 'Home' else 0.0,
                'implied': implied, 'outdoor': outdoor,
                'qb': g[side + '_qb_id'], 'qb_name': g[side + '_qb_name'], 'played': g['home_score'] != '',
                'game_id': g['game_id'], 'gameday': g['gameday'], 'gametime': g['gametime']}
    return games


class Data:
    """Player game logs, snaps and injury reports for a range of seasons."""

    def __init__(self, seasons, sc):
        self.sc = sc
        self.games = schedule()
        self.hist = defaultdict(list)          # player_id -> list of game dicts, in date order
        self.meta = {}                         # player_id -> (name, pos)
        self.team_qb = {}                      # (season, week, team) -> QB id with most attempts
        self.allowed = defaultdict(lambda: defaultdict(float))  # (season, opp) -> {(week,pos): pts}
        self.status = {}                       # (season, week, gsis_id) -> report status
        snaps = {}
        for s in seasons:
            for r in csv.DictReader(open(nflv.get('snaps', s), encoding='utf-8')):
                if r['game_type'] == 'REG':
                    snaps[(s, int(r['week']), r['team'], norm(r['player']))] = f(r['offense_pct'])
            for r in csv.DictReader(open(nflv.get('injuries', s), encoding='utf-8')):
                if r['game_type'] == 'REG' and r['report_status']:
                    self.status[(s, int(r['week']), r['gsis_id'])] = r['report_status']
            att = {}
            for r in csv.DictReader(open(nflv.get('player_week', s), encoding='utf-8')):
                if r['season_type'] != 'REG':
                    continue
                pos = 'RB' if r['position'] == 'FB' else r['position']
                w, team = int(r['week']), r['team']
                if pos == 'QB' and f(r['attempts']) > att.get((w, team), (0, None))[0]:
                    att[(w, team)] = (f(r['attempts']), r['player_id'])
                if pos not in POS:
                    continue
                pts = points(r, sc)
                self.allowed[(s, r['opponent_team'])][(w, pos)] += pts
                self.meta[r['player_id']] = (r['player_display_name'], pos)
                self.hist[r['player_id']].append({
                    'season': s, 'week': w, 'team': team, 'opp': r['opponent_team'], 'pos': pos, 'pts': pts,
                    'targets': f(r['targets']), 'carries': f(r['carries']), 'att': f(r['attempts']),
                    'tshare': f(r['target_share']), 'ashare': f(r['air_yards_share']),
                    'snap': snaps.get((s, w, team, norm(r['player_display_name'])), float('nan')),
                    'epa': f(r['passing_epa']) + f(r['rushing_epa']) + f(r['receiving_epa']),
                    'pass_epa': f(r['passing_epa'])})
            for (w, team), (_, pid) in att.items():
                self.team_qb[(s, w, team)] = pid
        for h in self.hist.values():
            h.sort(key=lambda g: (g['season'], g['week']))
        self.roster = defaultdict(set)         # (season, team) -> player ids who played for team
        self.played = defaultdict(set)         # (season, team) -> weeks with a game on file
        for pid, h in self.hist.items():
            for g in h:
                self.roster[(g['season'], g['team'])].add(pid)
                self.played[(g['season'], g['team'])].add(g['week'])

    # ---------- per-player summaries from games before (season, week) ----------
    def split(self, pid, season, week):
        h = self.hist.get(pid, [])
        cur = [g for g in h if g['season'] == season and g['week'] < week]
        prev = [g for g in h if g['season'] == season - 1]
        return cur, prev

    @staticmethod
    def wavg(cur, prev, key):
        vals = [g[key] for g in cur if not math.isnan(g[key])]
        pv = [g[key] for g in prev if not math.isnan(g[key])]
        num = den = 0.0
        for i, v in enumerate(reversed(vals)):
            wt = DECAY ** i
            num += wt * v
            den += wt
        if pv:
            num += PRIOR_GAMES * sum(pv) / len(pv)
            den += PRIOR_GAMES
        return num / den if den else float('nan')

    @staticmethod
    def fast(games, prior, key):
        """wavg that forgets quicker, so a new role shows within a couple of games."""
        num = den = 0.0
        for i, v in enumerate(g[key] for g in reversed(games) if not math.isnan(g[key])):
            num += 0.6 ** i * v
            den += 0.6 ** i
        pv = [g[key] for g in prior if not math.isnan(g[key])]
        if pv:
            num += sum(pv) / len(pv)
            den += 1
        return num / den if den else 0.0

    def league_allowed(self, season, pos, week):
        """Average points a defense has allowed to the position per game before this week (week 1: last season)."""
        for s, before in ((season, week), (season - 1, 99)):
            vals = [v for (sea, _), d in self.allowed.items() if sea == s for (w, p), v in d.items() if p == pos and w < before]
            if vals:
                return sum(vals) / len(vals)
        return 1.0

    def opp_factor(self, season, opp, pos, week):
        d = self.allowed.get((season, opp), {})
        vals = [v for (w, p), v in d.items() if p == pos and w < week]
        lgavg = self.league_allowed(season, pos, week)
        return ((sum(vals) + 4 * lgavg) / (len(vals) + 4)) / lgavg if lgavg else 1.0

    def qb_epa(self, qb, season, week):
        cur, prev = self.split(qb, season, week)
        vals = [(g['pass_epa'], g['att']) for g in cur + prev if g['att'] > 0]
        e = sum(v for v, _ in vals)
        a = sum(n for _, n in vals)
        return (e - 0.05 * 150) / (a + 150)   # shrink toward a below-average passer (-0.05/att) with 150 attempts

    def vacated(self, season, week, team, me):
        """Targets and carries per game of teammates listed Out/Doubtful who were playing recently."""
        t = c = 0.0
        for pid in self.roster.get((season, team), ()):
            if pid == me or self.status.get((season, week, pid)) not in ('Out', 'Doubtful'):
                continue
            cur = [g for g in self.hist[pid] if g['season'] == season and g['week'] < week and g['team'] == team]
            if cur and cur[-1]['week'] >= week - 3:
                t += sum(g['targets'] for g in cur) / len(cur)
                c += sum(g['carries'] for g in cur) / len(cur)
        return t, c

    def teammates(self, season, week, team, me):
        """The volume sitting out this week (Out, Doubtful, or missed the last game and not on the report) and where
        the player ranks among the teammates at his position who are available."""
        opp = lambda g: 1.6 * self.fast(g, [], 'targets') + 0.7 * self.fast(g, [], 'carries') + 0.4 * self.fast(g, [], 'att')
        pos = self.meta[me][1]
        last_week = max((w for w in self.played.get((season, team), ()) if w < week), default=0)
        t = c = gone = 0.0
        mine, others = 0.0, []
        for pid in sorted(self.roster.get((season, team), set()) | {me}):
            cur = [g for g in self.hist[pid] if g['season'] == season and g['week'] < week]
            if pid == me:
                mine = opp(cur)
                continue
            if not cur or cur[-1]['team'] != team or cur[-1]['week'] < week - 5:
                continue
            status = self.status.get((season, week, pid))
            if status in ('Out', 'Doubtful') or (status is None and cur[-1]['week'] < last_week):
                t += sum(g['targets'] for g in cur) / len(cur)
                c += sum(g['carries'] for g in cur) / len(cur)
                if self.meta[pid][1] == pos:
                    gone += sum(1.6 * g['targets'] + 0.7 * g['carries'] + 0.4 * g['att'] for g in cur) / len(cur)
            elif self.meta[pid][1] == pos:
                others.append(opp(cur))
        share = mine / (mine + sum(others)) if mine + sum(others) > 0 else 0.0
        return {'gone_targets': t, 'gone_carries': c, 'gone_pos': gone, 'share': share,
                'depth': float(min(sum(v > mine for v in others), 4)), 'share_x_gone': share * gone}

    FEATURES = ['pts', 'targets', 'carries', 'att', 'tshare', 'ashare', 'snap', 'epa', 'last3', 'season_avg',
                'implied', 'home', 'opp', 'pts_x_opp', 'pts_x_implied', 'qb_epa', 'qb_change', 'questionable',
                'vac_targets', 'vac_carries', 'new_team', 'outdoor', 'first_games',
                'snap_fast', 'tg_fast', 'car_fast', 'pts_fast', 'snap_last', 'snap_trend', 'missed',
                'gone_targets', 'gone_carries', 'gone_pos', 'share', 'depth', 'share_x_gone',
                'starter', 'starter_pts', 'starter_implied']
    # rest-of-season value leaves out what belongs to one game
    ROS_FEATURES = [k for k in FEATURES if k not in ('implied', 'home', 'pts_x_implied', 'opp', 'pts_x_opp', 'qb_change',
                                                     'questionable', 'outdoor', 'starter_implied')]

    def features(self, pid, season, week, team):
        g = self.games.get((season, week, team))
        if not g:
            return None
        cur, prev = self.split(pid, season, week)
        if not cur and not prev:
            return None
        pos = self.meta[pid][1]
        W = lambda k: self.wavg(cur, prev, k)
        pts = W('pts')
        snap = W('snap')
        lg_implied = 22.5
        implied = g['implied'] if g['implied'] is not None else lg_implied
        opp = self.opp_factor(season, g['opp'], pos, week)
        last_qb = None
        for wk in range(week - 1, 0, -1):
            last_qb = self.team_qb.get((season, wk, team))
            if last_qb:
                break
        qb = g['qb'] or last_qb or next((self.team_qb[k] for k in ((season - 1, w, team) for w in range(18, 0, -1))
                                         if k in self.team_qb), None)   # week 1 with no announced starter
        vt, vc = self.vacated(season, week, team, pid)
        last = (cur or prev)[-1]
        x = {'pts': pts, 'targets': W('targets'), 'carries': W('carries'), 'att': W('att'), 'tshare': W('tshare'),
             'ashare': W('ashare'), 'snap': 0.5 if math.isnan(snap) else snap, 'epa': W('epa'),
             'last3': sum(q['pts'] for q in (cur or prev)[-3:]) / len((cur or prev)[-3:]),
             'season_avg': sum(q['pts'] for q in (cur or prev)) / len(cur or prev),
             'implied': implied, 'home': g['home'], 'opp': opp, 'pts_x_opp': pts * (opp - 1),
             'pts_x_implied': pts * (implied - lg_implied) / lg_implied,
             'qb_epa': self.qb_epa(qb, season, week) if qb else -0.05,
             'qb_change': 1.0 if (qb and last_qb and qb != last_qb) else 0.0,
             'questionable': 1.0 if self.status.get((season, week, pid)) == 'Questionable' else 0.0,
             'vac_targets': vt, 'vac_carries': vc, 'new_team': 1.0 if last['team'] != team else 0.0,
             'outdoor': 1.0 if g['outdoor'] else 0.0, 'first_games': 1.0 if len(cur) < 2 else 0.0}
        x.update(self.teammates(season, week, team, pid))
        mine = [q['week'] for q in cur if q['team'] == team]
        starter = 1.0 if pos == 'QB' and pid == qb else 0.0
        x.update(snap_fast=self.fast(cur, prev, 'snap'), tg_fast=self.fast(cur, prev, 'targets'),
                 car_fast=self.fast(cur, prev, 'carries'), pts_fast=self.fast(cur, prev, 'pts'),
                 snap_last=last['snap'], snap_trend=last['snap'] - snap,
                 missed=float(min(4, sum((mine[-1] if mine else 0) < w < week for w in self.played.get((season, team), ())))) if cur else 0.0,
                 starter=starter, starter_pts=starter * pts, starter_implied=starter * implied)
        for k, v in x.items():
            if isinstance(v, float) and math.isnan(v):
                x[k] = 0.0
        return x, g

    def instances(self, season, first_week=1, last_week=18):
        """Every player-game in the season with a prior game, as (pid, week, features, actual points)."""
        out = []
        for pid, h in self.hist.items():
            for gm in h:
                if gm['season'] != season or not first_week <= gm['week'] <= last_week:
                    continue
                r = self.features(pid, season, gm['week'], gm['team'])
                if r:
                    out.append((pid, gm['week'], dict(r[0], _team=gm['team']), gm['pts']))
        return out


class Ridge:
    def __init__(self, lam):
        self.lam = lam

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        n = Z.shape[1]
        self.b0 = y.mean()
        self.b = np.linalg.solve(Z.T @ Z + self.lam * np.eye(n), Z.T @ (y - self.b0))
        return self

    def predict(self, X):
        return self.b0 + ((X - self.mu) / self.sd) @ self.b


def band(model, proj):
    """(floor, ceiling): 80% of past player-games with this projection scored inside it."""
    b = model['band']
    return float(np.interp(proj, b['x'], b['lo'])), float(np.interp(proj, b['x'], b['hi']))


def fit_band(pred, y, bins=12):
    groups = np.array_split(np.argsort(pred), bins)
    return {'x': [round(float(pred[i].mean()), 2) for i in groups],
            'lo': [round(float(np.quantile(y[i], 0.1)), 2) for i in groups],
            'hi': [round(float(np.quantile(y[i], 0.9)), 2) for i in groups]}


def season_rows(season, sc):
    """instances() for one season, loading only that season and the one before."""
    d = Data(range(season - 1, season + 1), sc)
    rows = d.instances(season)
    games = defaultdict(list)
    for pid, week, x, y in rows:
        x['_pos'] = d.meta[pid][1]
        games[pid].append((week, y))
    for pid, week, x, y in rows:
        later = [v for w, v in games[pid] if week <= w <= LAST_WEEK]
        x['_ros'] = sum(later) / len(later) if 2 <= week <= 13 and len(later) >= 3 else None
    return rows


def matrix(rows, feats=Data.FEATURES):
    return np.array([[x[k] for k in feats] for _, _, x, _ in rows]), np.array([y for *_, y in rows])


def startsit(rows, pred, mask):
    """Share of same-position, same-week pairs of fantasy-relevant players (mask) ordered correctly.
    Every method is scored on the same pairs."""
    by = defaultdict(list)
    for (pid, week, x, y), p, keep in zip(rows, pred, mask):
        if keep:
            by[(week, x['_pos'])].append((p, y))
    right = total = 0
    for grp in by.values():
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                (pa, ya), (pb, yb) = grp[i], grp[j]
                if ya == yb or pa == pb:
                    continue
                total += 1
                right += (pa > pb) == (ya > yb)
    return right / total if total else float('nan'), total


def backtest(train=range(2014, 2025), tests=(2025, 2026), sc=SCORING['league']):
    rows = {s: season_rows(s, sc) for s in list(train) + list(tests)}
    report, models = {}, {}
    for pos in POS:
        tr = [r for s in train for r in rows[s] if r[2]['_pos'] == pos]
        # pick ridge strength on the last training season, then refit on all of it
        fit_rows = [r for s in list(train)[:-1] for r in rows[s] if r[2]['_pos'] == pos]
        val_rows = [r for r in rows[list(train)[-1]] if r[2]['_pos'] == pos]
        Xf, yf = matrix(fit_rows)
        Xv, yv = matrix(val_rows)
        best = min((np.abs(Ridge(l).fit(Xf, yf).predict(Xv) - yv).mean(), l) for l in (1, 10, 100, 1000, 10000))
        X, y = matrix(tr)
        m = Ridge(best[1]).fit(X, y)
        models[pos] = {'lam': best[1], 'b0': float(m.b0), 'mu': m.mu.tolist(), 'sd': m.sd.tolist(),
                       'b': dict(zip(Data.FEATURES, m.b.tolist())), 'band': fit_band(m.predict(X), y)}
        later = [r for r in tr if r[2]['_ros'] is not None]
        R = Ridge(best[1]).fit(matrix(later, Data.ROS_FEATURES)[0], np.array([r[2]['_ros'] for r in later]))
        models[pos]['ros'] = {'b0': float(R.b0), 'mu': R.mu.tolist(), 'sd': R.sd.tolist(),
                              'b': dict(zip(Data.ROS_FEATURES, R.b.tolist()))}
        for s in tests:
            te = [r for r in rows[s] if r[2]['_pos'] == pos]
            Xt, yt = matrix(te)
            preds = {'SAM': m.predict(Xt), 'season_avg': Xt[:, Data.FEATURES.index('season_avg')],
                     'recency_avg': Xt[:, Data.FEATURES.index('pts')]}
            # fantasy-relevant: averaging 8+ points (season_avg), the same set for every method
            rel = preds['season_avg'] >= 8
            for name, p in preds.items():
                ss, n = startsit(te, p, rel)
                report.setdefault(str(s), {}).setdefault(pos, {})[name] = {
                    'n': int(len(yt)), 'mae': round(float(np.abs(p - yt).mean()), 3),
                    'mae_8plus': round(float(np.abs(p - yt)[rel].mean()), 3),
                    'corr': round(float(np.corrcoef(p, yt)[0, 1]), 3), 'startsit': round(ss, 4), 'pairs': n}
    out = {'made': time.strftime('%Y-%m-%d'), 'scoring': sc, 'train': [min(train), max(train)],
           'tests': list(tests), 'features': Data.FEATURES, 'models': models, 'report': report}
    json.dump(out, open(os.path.join(HERE, 'fantasy_params.json'), 'w'), indent=1)
    return out


def predict(params, pos, x, ros=False):
    """Points in this game, or with ros=True points per game over the rest of the fantasy season."""
    m = params['models'][pos]['ros'] if ros else params['models'][pos]
    feats = list(m['b'])
    return m['b0'] + sum((x[k] - mu) / sd * m['b'][k] for k, mu, sd in zip(feats, m['mu'], m['sd']))


def week(season=None, wk=None, sc=SCORING['league']):
    """Projections for every QB/RB/WR/TE who played this season, for the given (default: next) week."""
    params = json.load(open(os.path.join(HERE, 'fantasy_params.json')))
    season = season or nflv.current_season()
    d = Data(range(season - 1, season + 1), sc)
    if wk is None:
        done = [k[1] for k, g in d.games.items() if k[0] == season and g['played']]
        wk = max(done) if done else 1
        # the current week is the first one with unplayed games
        pending = sorted(k[1] for k, g in d.games.items() if k[0] == season and not g['played'])
        wk = pending[0] if pending else wk
    now = rosters.current_or_empty(season)
    out = []
    for pid, h in d.hist.items():
        cur = [g for g in h if g['season'] == season and g['week'] < wk]
        before = [g for g in h if (g['season'], g['week']) < (season, wk)]   # week 1: data may hold this week's opener
        if not cur and not (wk == 1 and pid in now and before and before[-1]['season'] == season - 1):
            continue
        team = now.get(pid, (h[-1]['team'], ''))[0]
        g = d.games.get((season, wk, team))
        name, pos = d.meta[pid]
        status = d.status.get((season, wk, pid), '')
        left = [w for w in range(wk, LAST_WEEK + 1) if (season, w, team) in d.games and not d.games[(season, w, team)]['played']]
        bye = next((w for w in range(1, 19) if (season, w, team) not in d.games), None) if left else None
        # on a bye the rest-of-season value comes from the next game
        r = d.features(pid, season, wk if g else (left[0] if left else wk), team)
        ros = max(0.0, predict(params, pos, r[0], ros=True)) if r and left else 0.0
        later = {'ros': round(ros, 2), 'games_left': len(left), 'bye': bye}
        if not g:
            out.append({'id': pid, 'name': name, 'pos': pos, 'team': team, 'opp': '' if team == rosters.FREE_AGENT else 'BYE',
                        'proj': 0.0, 'status': status, **later})
            continue
        x, _ = r
        p = max(0.0, predict(params, pos, x))
        lo, hi = band(params['models'][pos], p)
        if status == 'Out':
            p = lo = hi = 0.0
        out.append({**later, 'played': g['played'], 'floor': round(lo, 1), 'ceil': round(hi, 1), 'id': pid, 'name': name, 'pos': pos, 'team': team, 'opp': g['opp'], 'home': bool(g['home']),
                    'proj': round(p, 2), 'status': status, 'implied': g['implied'], 'snap': round(x['snap'], 2),
                    'targets': round(x['targets'], 1), 'carries': round(x['carries'], 1),
                    'opp_factor': round(x['opp'], 2), 'qb': g['qb_name'], 'gameday': g['gameday']})
    out.sort(key=lambda r: -r['proj'])
    res = {'season': season, 'week': wk, 'made': time.strftime('%Y-%m-%d %H:%M'), 'players': out}
    json.dump(res, open(os.path.join(HERE, 'fantasy_week.json'), 'w'), indent=1)
    return res


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'week'
    if cmd == 'backtest':
        r = backtest()
        for s, by in r['report'].items():
            print(f'== {s} ==')
            for pos, d in by.items():
                for name, m in d.items():
                    print(f"{pos:3s} {name:12s} n={m['n']:5d} MAE {m['mae']:5.2f} MAE(8+avg) {m['mae_8plus']:5.2f} "
                          f"corr {m['corr']:.3f} start/sit {m['startsit']:.1%} ({m['pairs']} pairs)")
    elif cmd == 'week':
        a = [int(v) for v in sys.argv[2:4]]
        r = week(*a) if a else week()
        print(f"Season {r['season']} week {r['week']}: {len(r['players'])} players")
        for pos in POS:
            top = [p for p in r['players'] if p['pos'] == pos][:12]
            print(pos, ', '.join(f"{p['name']} {p['proj']:.1f}" for p in top))
