"""SAM's game picks: the team rating (teamrate.py), home field, the quarterback swap and missing starters, combined
by a ridge regression fitted on 2003-2024. No sportsbook number goes into SAM's own pick; "SAM + market" is a separate
second number that moves the closing line a fitted share of the way toward SAM.
Tests against the earlier 34-input model: research/picks_eval.py, research/picks_2026-12.md.

  python multifactor.py fit    # refit -> sam_params.json (rebuilds the feature rows first if cache/picks_rows.pkl is missing)
  build.py calls Picks(...).predict(game) using sam_params.json.
"""
import json, os, sys
import pandas as pd
import teamrate
from lineup import Season
from model import win_prob

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(HERE, 'sam_params.json')


def load():
    return json.load(open(PARAMS)) if os.path.exists(PARAMS) else None


def combine(coef, f):
    """(home margin, {input: points toward the home team})."""
    pts = {k: c * f[k] for k, c in coef.items()}
    return sum(pts.values()), pts


def with_market(sp, x, line):
    """(margin, home win chance) of the SAM + market number."""
    w = sp['blend']['weight_on_sam']
    m = w * x + (1 - w) * line
    return m, win_prob(m, sp['blend']['sigma'])


class Picks:
    """Predictions for one season's games, each from what was known before that game's week."""

    def __init__(self, sp, season, qb1, games_path='data/games.csv'):
        self.sp, self.rp, self.season, self.qb1 = sp, teamrate.load(), season, qb1
        first = max(teamrate.FIRST, season - 3)
        rp = self.rp
        self.R = teamrate.Ratings(range(first, season + 1), rp['k'], rp['carry'], rp['decay'], window=rp.get('window', False), window_weight=rp.get('window_weight', 1.0))
        first_game = int(pd.read_csv(games_path, usecols=['season']).season.min())
        _, self.qb_now = teamrate.qb_values(games_path, first=max(first, first_game), qb_override=qb1)
        self.lineup, self._rating = Season(season), {}

    def features(self, g):
        w, h, a = g['week'], g['home'], g['away']
        if w not in self._rating:                    # without the rating's Injuries part: `miss` below has its own weight
            self._rating[w] = teamrate.team_points(self.R.features(self.season, w), self.rp, self.qb_now)
        r, q = self._rating[w], self.qb1
        return dict(rate=r[h]['rating'] - r[a]['rating'], home=0.0 if g['neutral'] else 1.0,
                    qb=self.lineup.qb(h, q.get(h), w) - self.lineup.qb(a, q.get(a), w),
                    miss=sum(self.lineup.missing(h, w).values()) - sum(self.lineup.missing(a, w).values()))

    def predict(self, g):
        """(home margin, home win chance, {input: points toward the home team}) for a game not played yet."""
        x, pts = combine(self.sp['coef'], self.features(g))
        return x, win_prob(x, self.sp['sigma']), {k: round(float(v), 2) for k, v in pts.items()}


def fit():
    sys.path.insert(0, os.path.join(HERE, 'research'))
    import picks_eval, picks_rows
    if not os.path.exists(picks_rows.OUT):
        picks_rows.main()
    sys.argv.append('--write')
    picks_eval.main()


if __name__ == '__main__':
    if sys.argv[1:] == ['fit']:
        fit()
    else:
        print(__doc__)
