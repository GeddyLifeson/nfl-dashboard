"""Play out the rest of the season many times from the current ratings: expected wins, playoff, division and No. 1 seed chances.

  python simulate.py        # print this week's table from league_data.json and data/games.csv
  pipeline.py calls run() and puts the result in site/data.json as "playoffs".

Each run draws every team's true strength around its rating, lets it drift week to week, plays the unplayed games and
seeds both conferences with the NFL tie-break order (https://www.nfl.com/standings/tie-breaking-procedures).
Approximated: only margins are simulated, so the two points-scored/allowed ranking steps and the net-touchdown step are
skipped, and a tie that gets past net points is a coin toss. Test: research/simulate_eval.py, research/page_2026-12.md.
"""
import json, os
import numpy as np
from model import load_games
from teams import ABBRS, IDX, display_abbr

HERE = os.path.dirname(os.path.abspath(__file__))
DIVISIONS = {
    'AFC East': ('BUF', 'MIA', 'NE', 'NYJ'), 'AFC North': ('BAL', 'CIN', 'CLE', 'PIT'),
    'AFC South': ('HOU', 'IND', 'JAX', 'TEN'), 'AFC West': ('DEN', 'KC', 'LAC', 'LV'),
    'NFC East': ('DAL', 'NYG', 'PHI', 'WAS'), 'NFC North': ('CHI', 'DET', 'GB', 'MIN'),
    'NFC South': ('ATL', 'CAR', 'NO', 'TB'), 'NFC West': ('ARI', 'LA', 'SEA', 'SF')}
N = len(ABBRS)
DIV = np.zeros(N, int)
for _d, _ts in enumerate(DIVISIONS.values()):
    DIV[[IDX[t] for t in _ts]] = _d
CONF = DIV // 4
RATING_SD = 3.0          # points; used when league_data.json has no rating_sd
DRIFT = 0.93             # points a week; this and SIGMA_GAME were measured on 2004-14 by research/simulate_eval.py
SIGMA_GAME = 13.2


class Table:
    """Final standings of many simulated seasons, and the tie-break rules that order them."""

    def __init__(self, home, away, margins, coin):
        """home, away: team index per game; margins: simulations x games; coin: simulations x teams, random."""
        S = len(margins)
        self.W = np.zeros((S, N, N), np.float32)                 # wins of i over j, a tie counts half
        beat = np.zeros((S, N, N), np.float32)
        self.net = np.zeros((S, N, N), np.float32)
        self.G = np.zeros((N, N))
        for g, (h, a) in enumerate(zip(home, away)):
            m = margins[:, g]
            for i, j, x in ((h, a, m), (a, h, -m)):
                self.W[:, i, j] += (x > 0) + 0.5 * (x == 0)
                beat[:, i, j] += x > 0
                self.net[:, i, j] += x
                self.G[i, j] += 1
        same_div, same_conf = DIV[:, None] == DIV, CONF[:, None] == CONF
        self.wins, games = self.W.sum(2), self.G.sum(1)
        share = lambda mask: np.round((self.W * mask).sum(2) / np.maximum((self.G * mask).sum(1), 1), 6)
        beaten = np.maximum(beat @ games, 1)
        sov = (beat @ self.wins[:, :, None])[:, :, 0] / beaten
        sos = self.wins @ self.G.T / np.maximum(self.G @ games, 1)
        self.pct = np.round(self.wins / np.maximum(games, 1), 6)
        self.one = dict(div=share(same_div), conf=share(same_conf), sov=np.round(sov, 6), sos=np.round(sos, 6),
                        net_conf=(self.net * same_conf).sum(2), net_all=self.net.sum(2), coin=coin)
        self.opp = [frozenset(np.flatnonzero(self.G[i])) for i in range(N)]
        self._common = {}

    DIVISION = ('head', 'div', 'common', 'conf', 'sov', 'sos', 'net_common', 'net_all', 'coin')
    WILD = ('head', 'conf', 'common4', 'sov', 'sos', 'net_conf', 'net_all', 'coin')

    def _values(self, s, step, teams, wild):
        """One number per tied team, higher is better; None when the step does not apply to these teams."""
        if step in self.one:
            row = self.one[step][s]
            return [row[t] for t in teams]
        if step == 'head':
            W, G = self.W[s], self.G
            if not wild:
                return [round(float(sum(W[t, o] for o in teams)) / max(sum(G[t, o] for o in teams), 1), 6) for t in teams]
            if len(teams) == 2:
                a, b = teams
                return [W[a, b], W[b, a]] if G[a, b] else None
            # three or more clubs: only a sweep counts, by a club that beat all the others or lost to all of them
            out = []
            for t in teams:
                rest = [o for o in teams if o != t]
                met = all(G[t, o] for o in rest)
                out.append(1 if met and all(W[t, o] == G[t, o] for o in rest) else -1 if met and all(W[t, o] == 0 for o in rest) else 0)
            return out
        key = tuple(teams)
        if key not in self._common:
            shared = frozenset.intersection(*(self.opp[t] for t in teams))
            self._common[key] = (sorted(shared), [max(sum(self.G[t, o] for o in shared), 1) for t in teams], min(sum(self.G[t, o] for o in shared) for t in teams))
        shared, games, least = self._common[key]
        if not shared or (step == 'common4' and least < 4):
            return None
        if step == 'net_common':
            return [self.net[s, t, shared].sum() for t in teams]
        return [round(float(self.W[s, t, shared].sum()) / g, 6) for t, g in zip(teams, games)]

    def first(self, s, teams, wild):
        """The one club that wins a tie among teams with equal records."""
        teams = sorted(teams)
        while len(teams) > 1:
            if wild:                                              # only the best club of each division stays in a wild-card tie
                by_div = {}
                for t in teams:
                    by_div.setdefault(DIV[t], []).append(t)
                if len(by_div) < len(teams):
                    teams = sorted(self.first(s, ts, False) for ts in by_div.values())
                    continue
            for step in (self.WILD if wild else self.DIVISION):
                v = self._values(s, step, teams, wild)
                if v is None:
                    continue
                top = max(v)
                left = [t for t, x in zip(teams, v) if x == top]
                if len(left) < len(teams):                        # back to the first step with the clubs still tied
                    teams = left
                    break
        return teams[0]

    def order(self, s, teams, wild, count):
        """The best `count` of teams, best record first, ties broken one club at a time."""
        pct, left, out = self.pct[s], list(teams), []
        while left and len(out) < count:
            top = max(pct[t] for t in left)
            out.append(self.first(s, [t for t in left if pct[t] == top], wild))
            left.remove(out[-1])
        return out

    def seeds(self, s, conf, spots=7):
        """The conference's playoff teams in seed order; the first four are the division winners."""
        winners = [self.order(s, np.flatnonzero(DIV == d).tolist(), False, 1)[0] for d in range(4 * conf, 4 * conf + 4)]
        rest = [t for t in np.flatnonzero(CONF == conf).tolist() if t not in winners]
        return self.order(s, winners, True, 4) + self.order(s, rest, True, spots - 4)


def simulate(games, rating, sd=RATING_SD, hfa=2.0, sims=10000, seed=2026, spots=7, byes=1, drift=DRIFT, sigma=SIGMA_GAME):
    """Chances per team from one season's regular-season games (margin None = not played yet).
    rating and sd: points, in teams.ABBRS order. Returns {name: array of 32}."""
    rng = np.random.default_rng(seed)
    games = sorted(games, key=lambda g: g['week'])
    home, away = [IDX[g['home']] for g in games], [IDX[g['away']] for g in games]
    margins = np.zeros((sims, len(games)), np.float32)
    strength = np.asarray(rating) + np.asarray(sd) * rng.standard_normal((sims, N))
    week = None
    for i, g in enumerate(games):
        if g['margin'] is not None:
            margins[:, i] = g['margin']
            continue
        if week is not None and g['week'] > week:
            strength = strength + drift * np.sqrt(g['week'] - week) * rng.standard_normal((sims, N))
        week = g['week']
        m = strength[:, home[i]] - strength[:, away[i]] + (0.0 if g['neutral'] else hfa) + sigma * rng.standard_normal(sims)
        margins[:, i] = np.where(m > 0, np.ceil(m), np.floor(m))   # whole points and no simulated ties, about 1 real game in 300
    t = Table(home, away, margins, rng.random((sims, N)))
    out = {k: np.zeros(N) for k in ('playoff', 'division', 'bye', 'seed1')}
    for s in range(sims):
        for c in (0, 1):
            order = t.seeds(s, c, spots)
            out['playoff'][order] += 1
            out['division'][order[:4]] += 1
            out['bye'][order[:byes]] += 1
            out['seed1'][order[0]] += 1
    return dict({k: v / sims for k, v in out.items()}, wins=t.wins.mean(0), wins_lo=np.percentile(t.wins, 10, 0), wins_hi=np.percentile(t.wins, 90, 0))


def tiers(rows, sure=0.8416):
    """Tier of each team, for rows in rating order. A new tier starts at the first team the current tier's top team is
    better than with 80% certainty (0.8416 standard deviations of the gap between two uncertain ratings)."""
    out, top = [], None
    for r in rows:
        sd = r.get('rating_sd') or RATING_SD
        if top is None or top[0] - r['rating'] >= sure * np.hypot(top[1], sd):
            top = (r['rating'], sd)
            out.append(out[-1] + 1 if out else 1)
        else:
            out.append(out[-1])
    return out


def run(league, games_path=os.path.join(HERE, 'data', 'games.csv'), sims=10000):
    """The "playoffs" list for site/data.json from league_data.json's teams."""
    teams = {t['abbr']: t for t in league['teams']}
    rows = [teams[display_abbr(t)] for t in ABBRS]
    params = json.load(open(os.path.join(HERE, 'rating_params.json')))
    games = [g for g in load_games(games_path) if g['season'] == league['season']]
    res = simulate(games, [r['rating'] for r in rows], [r.get('rating_sd') or RATING_SD for r in rows], params['hfa'], sims)
    names = list(DIVISIONS)
    out = [dict(abbr=r['abbr'], division_name=names[DIV[i]], wins=round(float(res['wins'][i]), 1), wins_lo=int(res['wins_lo'][i]), wins_hi=int(res['wins_hi'][i]),
                **{k: round(float(res[k][i]), 4) for k in ('playoff', 'division', 'bye', 'seed1')}) for i, r in enumerate(rows)]
    return sorted(out, key=lambda r: (-r['playoff'], -r['wins'], r['abbr']))


if __name__ == '__main__':
    print(f"{'':4s} {'wins':>5s} {'playoff':>8s} {'division':>8s} {'seed 1':>7s}")
    for r in run(json.load(open(os.path.join(HERE, 'league_data.json')))):
        print(f"{r['abbr']:4s} {r['wins']:5.1f} {r['playoff']:8.1%} {r['division']:8.1%} {r['seed1']:7.1%}")
