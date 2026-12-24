"""Walk-forward test of changes to the player ratings (playerrate.py).

  python research/players_rating_eval.py choose   # 2014-2020 only
  python research/players_rating_eval.py          # writes research/players_rating_results.txt
  python research/players_rating_eval.py write    # fits on 2013-2024 into player_params.json

Players are rated before weeks 5, 9 and 13 and compared with what they did from that week on. Anything fitted for a
season uses only earlier seasons (from 2013, the first with snap counts). The fitted weights and last-season weights in
player_params.json came from 2006-2022, which favours the current rating in 2021-22."""
import csv, json, os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path[:0] = [ROOT, HERE]
import playerrate as pr, players, nflv
from lineup import FIX, short

FIRST, SNAPS = 2013, (5, 9, 13)
OFFENSE, DEFENSE = ('RB', 'WR', 'TE'), ('EDGE', 'DL', 'LB', 'CB', 'S')
YARDS = {'QB': [('EPA per play', 'epa', 'plays', 100)],
         'RB': [('EPA per game', 'rr_epa', 'games', 4), ('scrimmage yards per game', 'scrim', 'games', 4), ('touches and targets per game', 'opps', 'games', 4)],
         'WR': [('receiving EPA per game', 'receiving_epa', 'games', 4), ('receiving yards per game', 'receiving_yards', 'games', 4)],
         'K': [('field goals above expected per attempt', 'fgoe', 'fg_att', 8)]}
YARDS['TE'] = YARDS['WR']
for _p in DEFENSE:
    YARDS[_p] = [('points of plays made per game', 'made', 'games', 4)]
for _p in ('EDGE', 'DL', 'LB'):
    YARDS[_p] += [('sacks per game', 'def_sacks', 'games', 4)]
YARDS['LB'] += [('stops per game', 'stop', 'games', 4)]
for _p in ('CB', 'S'):
    YARDS[_p] += [('passes defended + INT per game', 'pdi', 'games', 4)]


def future(df, season, week):
    f = pr.totals(df, season, 99, 0.0, from_week=week)
    f['scrim'] = f.rushing_yards + f.receiving_yards
    f['made'] = sum(pr.EVENT_PTS[e] * f[pr.EV_COL[e]] for e in pr.EVENT_PTS)
    f['pdi'] = f.pd + f.def_interceptions
    return f


def data():
    return pd.concat([pr.weekly(s) for s in range(FIRST - 2, 2027)], ignore_index=True)


def snapshots(df, last=2026):
    """{(position, season, week): (qualifying players with the current value and new features, their future)}."""
    P = pr.load()
    out = {}
    for s in range(FIRST, last + 1):
        snaps = pr.snap_shares(df[df.season.isin((s - 1, s))], (s - 1, s))
        for w in SNAPS:
            if s == 2026 and w > 9:
                continue
            memo, fut = {}, future(df, s, w)
            for pos in pr.POSITIONS:
                pp = P['pos'][pos]
                t = memo.setdefault(str(pp['prior']), pr.totals(df, s, w, pp['prior']))
                q = pr.estimate(t, pos, pp)
                if len(q) >= 3:
                    feats = pr.fit_features(q, pos, pp, snaps, s, w, df) if pos in DEFENSE + OFFENSE else None
                    out[pos, s, w] = (q, feats, fut.reindex(q.index))
        print(s, flush=True)
    return out


def target(pos, f):
    """What the fitted part predicts: points of plays made per game, or opportunities per game."""
    col = 'made' if pos in DEFENSE else 'opps' if pos == 'RB' else 'targets'
    return (f[col] / f.games).values


def fit(S, pos, names, season, ridge):
    X, y = [], []
    for (p, s, w), (q, feats, f) in S.items():
        if p == pos and s < season:
            ok = (f.games >= 4).values
            X.append(feats[names].values[ok]); y.append(target(pos, f)[ok])
    X, y = np.vstack(X), np.concatenate(y)
    # EDGE and DL interceptions repeat too little (split-half 0.02 and 0.03) to carry a weight
    use = [i for i, n in enumerate(names) if not (n == 'r_int' and pos in ('EDGE', 'DL'))]
    line = players.fit_line(X[:, use], y, ridge)
    while pos in DEFENSE and min(line[1:]) < 0:                      # a good play or more snaps must never lower a defender
        use.pop(int(np.argmin(line[1:])))
        line = players.fit_line(X[:, use], y, ridge)
    weights = dict(zip(use, line[1:]))
    return line[:1] + [weights.get(i, 0.0) for i in range(len(names))]


def rate_new(S, pos, names, season, week, ridge):
    q, feats, _ = S[pos, season, week]
    line = fit(S, pos, names, min(season, 2025), ridge)
    x = line[0] + feats[names].values @ np.array(line[1:])
    if pos in DEFENSE:
        return x - x.mean() + q.value.mean()
    return (q.eff.values - pr.load()['pos'][pos]['repl']) * np.maximum(x, 0)


def ranks(a):
    return pd.Series(a).rank().values


def old_scores(S):
    """{(position, season, week): the old position score (players.rankings) for the same players, NaN where it had none}."""
    out, memo, real = {}, {}, players.load
    try:
        for (pos, s, w), (q, _, _) in S.items():
            if (s, w) not in memo:
                rows = [r for r in real(s) if int(r['week']) < w]
                players.load = lambda season, rows=rows: rows
                memo[s, w] = players.rankings(s)
            score = {r['id']: r['rating'] for r in memo[s, w].get(pos, [])}
            out[pos, s, w] = np.array([score.get(i, np.nan) for i in q.index], float)
    finally:
        players.load = real
    return out


def compare(S, pos, new, lo, hi, label, num, den, mn, boot=1000, old=None):
    """Mean rank correlation with the yardstick, new and current, and a 95% interval of the gap resampling players."""
    cells = []
    for s in range(lo, hi + 1):
        for w in SNAPS:
            if (pos, s, w) not in S:
                continue
            q, _, f = S[pos, s, w]
            other = q.value.values if old is None else old[pos, s, w]
            ok = (f[den] >= mn).values & ~np.isnan(other)
            if ok.sum() > 10:
                cells.append((s, q.index.values[ok], new[s, w][ok], other[ok], (f[num] / f[den]).values[ok]))
    def mean_corr(pick):
        a = b = n = 0.0
        for s, ids, x, o, y in cells:
            ix = np.arange(len(ids)) if pick is None else np.repeat(np.arange(len(ids)), pick[s][np.searchsorted(pick[s, 'ids'], ids)])
            ry = ranks(y[ix])
            a += len(ix) * np.corrcoef(ranks(x[ix]), ry)[0, 1]; b += len(ix) * np.corrcoef(ranks(o[ix]), ry)[0, 1]; n += len(ix)
        return a / n, b / n
    a, b = mean_corr(None)
    rng = np.random.default_rng(1)
    people = {s: np.unique(np.concatenate([c[1] for c in cells if c[0] == s])) for s in {c[0] for c in cells}}
    gaps = []
    for _ in range(boot):
        pick = {}
        for s, ids in people.items():
            pick[s] = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)); pick[s, 'ids'] = ids
        x, y = mean_corr(pick)
        gaps.append(x - y)
    return dict(n=sum(len(c[1]) for c in cells), new=a, old=b, gap=a - b, lo=float(np.percentile(gaps, 2.5)), hi=float(np.percentile(gaps, 97.5)))


def sets(pos):
    if pos in DEFENSE:
        ev = [f'r_{e}' for e in pr.SPEC[pos]['events']]
        return {'refit event weights': ev, '+snap share': ev + ['snap', 'snap_prior'], '+per-snap rate': ev + ['snap', 'snap_prior', 'per_snap'],
                '+current value': ev + ['snap', 'snap_prior', 'per_snap', 'value']}
    base = ['work', 'work_recent', 'work_last']
    return {'recent workload': base, '+snap share': base + ['snap', 'snap_prior']}


def per_game(df, pos, pp):
    """What a player's value turned out to be in each game, in the units of the rating."""
    d = df[df.pos == pos]
    if pos in DEFENSE:
        x = sum(pr.EVENT_PTS[e] * d[pr.EV_COL[e]] for e in pr.SPEC[pos]['events'])
    elif pos == 'K':
        x = 3 * d.fgoe + d.xpoe
    else:
        num, den = pr.SPEC[pos]['eff']
        x = d[num] - pp['repl'] * d[den]
    return d[['season', 'week', 'player_id']].assign(x=x)


def errors(S, G, pos, pp, lo, hi):
    """(value - what happened, games rated on, games that followed) over the snapshots of seasons lo..hi."""
    out = []
    for (p, s, w), (q, feats, _) in S.items():
        if p != pos or not lo <= s <= hi:
            continue
        g = G[(G.season == s) & (G.week >= w)].groupby('player_id').x.agg(['mean', 'size']).reindex(q.index)
        value = pr.defense_value_from(q, pos, pp, feats) if 'line' in pp else q.value.values
        x = g['mean'] - g['mean'].mean()
        ok = (g['size'] >= 2).values
        v = value - value[ok].mean() if ok.any() else value
        out.append(np.column_stack([v - x, q.games, g['size']])[ok])
    return np.vstack(out)


def uncertainty(S, G, pos, pp, lo, hi):
    """[tau2, m]: the squared error left over game-to-game noise, as tau2 x m / (games + m)."""
    noise = G[(G.season >= lo) & (G.season <= hi)].groupby(['season', 'player_id']).x.var().mean()
    e, games, n = errors(S, G, pos, pp, lo, hi).T
    left = e ** 2 - noise / n
    fits = []
    for m in (0.5, 1, 2, 4, 8, 16, 32, 64):
        z = m / (games + m)
        tau2 = max(float(left @ z / (z @ z)), 0.0)
        fits.append((float(((left - tau2 * z) ** 2).sum()), round(tau2, 4), m))
    return list(min(fits)[1:]), float(noise)


def coverage(S, G, pos, pp, lo, hi, noise):
    """Share of players whose next games fell inside the 80% range."""
    e, games, n = errors(S, G, pos, pp, lo, hi).T
    tau2, m = pp['unc']
    return float(np.mean(np.abs(e) <= 1.2816 * np.sqrt(noise / n + tau2 * m / (games + m))))


def fitted(S, df, last):
    """Parameters with the defenders' lines and every position's uncertainty, fitted on seasons up to `last`."""
    P = pr.load()
    notes = {}
    for pos in pr.POSITIONS:
        pp = P['pos'][pos]
        if pos in DEFENSE:
            names = sets(pos)['+snap share']
            pp['line'] = [round(v, 6) for v in fit(S, pos, names, last + 1, 0.01)]
            v = []
            for s in range(FIRST, last + 1):
                q = pr.estimate(pr.totals(df, s, 99, pp['prior']), pos, pp)
                snaps = pr.snap_shares(df[df.season.isin((s - 1, s))], (s - 1, s))
                x = pr.defense_value(q, pos, pp, snaps, s, 99)
                v += list(x - x.mean())
            pp['value_sd'] = round(float(np.std(v)), 4)
        G = per_game(df, pos, pp)
        pp['unc'], notes[pos] = uncertainty(S, G, pos, pp, FIRST, min(last, 2020))
    return P, notes


def write(S, df, last=2024):
    """Adds the fitted lines and uncertainty to player_params.json."""
    P, _ = fitted(S, df, last)
    json.dump(P, open(pr.PARAMS, 'w'), indent=1)


def main(choose_only=False, save=False):
    df = data()
    S = snapshots(df, 2020 if choose_only else 2026)
    if save:
        return write(S, df)
    lines = []
    def say(s=''):
        print(s, flush=True); lines.append(s)
    def predictions(pos, name, ridge, lo, hi):
        return {(s, w): rate_new(S, pos, sets(pos)[name], s, w, ridge) for (p, s, w) in S if p == pos and lo <= s <= hi}
    say('Choose 2014-2020: mean rank correlation gap (new - current) over the yardsticks, per candidate')
    best = {}
    for pos in DEFENSE + OFFENSE:
        res = {}
        for name in sets(pos):
            new = predictions(pos, name, 0.01, 2014, 2020)
            r = [compare(S, pos, new, 2014, 2020, *y, boot=1) for y in YARDS[pos]]
            res[name] = [x['gap'] for x in r]
        say(f"  {pos:5s}" + '; '.join(f"{n}: {' / '.join(f'{g:+.3f}' for g in v)}" for n, v in res.items()))
        if pos in DEFENSE:
            best[pos] = '+snap share'                       # one simple choice for all five; no workload candidate helped offense
    if choose_only:
        return
    gaps = {}
    for label, lo, hi in (('choose 2014-2020', 2014, 2020), ('confirm 2021-2024', 2021, 2024), ('sanity 2025-2026', 2025, 2026)):
        say(f'\n== {label}: rank correlation with what happened next (picked candidate against the current rating)')
        for pos in pr.POSITIONS:
            if pos not in best:
                continue
            new = predictions(pos, best[pos], 0.01, lo, hi)
            for y in YARDS[pos]:
                r = compare(S, pos, new, lo, hi, *y)
                gaps.setdefault(label, []).append((r['gap'], r['lo'], r['hi']))
                say(f"  {pos:5s}{y[0]:34s} n={r['n']:5d} new {r['new']:.3f} current {r['old']:.3f} gap {r['gap']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")
    say('\nLikely range: share of players whose later games fell inside the 80% range (fitted on 2013-2020)')
    P, noise = fitted(S, df, 2020)
    for pos in pr.POSITIONS:
        pp, G = P['pos'][pos], per_game(df, pos, P['pos'][pos])
        say(f"  {pos:5s}tau2 {pp['unc'][0]:8.3f} m {pp['unc'][1]:5}  2014-2020 {coverage(S, G, pos, pp, 2014, 2020, noise[pos]):.2f}  2021-2024 {coverage(S, G, pos, pp, 2021, 2024, noise[pos]):.2f}")
    scores = old_scores(S)
    for label, lo, hi in (('choose 2014-2020', 2014, 2020), ('confirm 2021-2024', 2021, 2024), ('sanity 2025-2026', 2025, 2026)):
        say(f'\n== {label}: every position, the rating as shipped against the old position score')
        for pos in pr.POSITIONS:
            new = predictions(pos, best[pos], 0.01, lo, hi) if pos in best else {(s, w): v[0].value.values for (p, s, w), v in S.items() if p == pos and lo <= s <= hi}
            for y in YARDS[pos]:
                r = compare(S, pos, new, lo, hi, *y, old=scores)
                say(f"  {pos:5s}{y[0]:34s} n={r['n']:5d} new {r['new']:.3f} old {r['old']:.3f} gap {r['gap']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")
    for label, g in gaps.items():
        say(f'{label}: {sum(x[0] > 0 for x in g)} of {len(g)} yardsticks ahead, {sum(x[1] > 0 for x in g)} clearly, {sum(x[2] < 0 for x in g)} clearly behind, mean gap {np.mean([x[0] for x in g]):+.3f}')
    open(os.path.join(HERE, 'players_rating_results.txt'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main(sys.argv[1:] == ['choose'], sys.argv[1:] == ['write'])
