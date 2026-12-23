"""Game picks: the 34-input model of 2026-12-23 against the lean one, walk-forward (needs cache/picks_rows.pkl, see picks_rows.py).

  python research/picks_eval.py            # prints and writes research/picks_results.txt
  python research/picks_eval.py --write    # also refits on 2003-2024 -> sam_params.json

Every season is predicted by weights, spread and blend share fitted on earlier seasons only; 2025-26 use the fit through 2024.
The old inputs start in 2013, so the old model is trained from 2014 and scored from 2016."""
import datetime, json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path[:0] = [HERE, ROOT]
os.chdir(ROOT)
import bench, ratings_lib as L
from lineup import GROUPS

START, FIRST_PRED, LAST = 2003, 2005, 2024
LAMS = (10, 30, 100, 300, 1000, 3000)
LEAN = ['rate', 'home', 'qb', 'miss']
OLD_EFF = ['off_epa', 'def_epa', 'off_pass_epa', 'def_pass_epa', 'off_rush_epa', 'def_rush_epa', 'off_success', 'def_success', 'st', 'to_margin']
OLD_ALL = ['base'] + OLD_EFF + ['qb'] + ['miss_' + g for g in GROUPS] + ['home', 'rest', 'bye', 'tz_shift', 'west_early', 'wind_x_pass',
           'new_coach', 'mid_change', 'qb538', 'qb538_level', 'wepa', 'wt', 'wt_early']
RH = ['rate', 'home']
TRIED = {                                  # all compared with rate + home on 2008-2018
    'scores rating instead of team rating': ['base', 'home'], 'team rating parts as separate inputs': ['b_' + k for k in L.teamrate.FEATURES] + ['home'],
    'all 34 inputs, trained from 2003': OLD_ALL, 'team rating + all 34': ['rate'] + OLD_ALL,
    'scores, weighted EPA, QB, win totals, injuries': ['base', 'wepa_fix', 'qb538_level', 'qb538', 'wt', 'miss', 'home'],
    '+ scores rating': RH + ['base'], '+ scores rating with last season carried over': RH + ['base_carry'], '+ weighted EPA': RH + ['wepa_fix'],
    '+ ten EPA and success inputs': RH + OLD_EFF, '+ QB swap (538 value)': RH + ['qb538'], '+ QB swap (EPA per dropback)': RH + ['qb'],
    '+ QB level again (team rating version)': RH + ['b_qb'], '+ QB level again (538 version)': RH + ['qb538_level'],
    '+ win totals': RH + ['wt'], '+ win totals, 8-week fade': RH + ['wt_early'], '+ win totals, 18-week fade': RH + ['wt18'],
    '+ rest days': RH + ['rest'], '+ bye': RH + ['bye'], '+ bye before 2011 only': RH + ['bye_old'], '+ rest and bye': RH + ['rest', 'bye'],
    '+ time zones': RH + ['tz_shift'], '+ West Coast early game': RH + ['west_early'], '+ wind x passing (actual wind)': RH + ['wind_x_pass'],
    '+ new coach': RH + ['new_coach'], '+ coach fired mid-season': RH + ['mid_change'], '+ division game': RH + ['div'], '+ Thursday game': RH + ['thu'],
    '+ home edge changing through the season': RH + ['late'], '+ missing starters': RH + ['miss'], '+ missing starters, offense and defense': RH + ['miss_off', 'miss_def'],
    '+ both QB swaps': RH + ['qb', 'qb538'], '+ both QB swaps, missing': RH + ['qb', 'qb538', 'miss'], '+ QB swap, missing, rest': LEAN + ['rest'],
    '+ QB swap, missing, bye before 2011': LEAN + ['bye_old'], '+ both QB swaps, missing, division, bye before 2011': RH + ['qb', 'qb538', 'miss', 'div', 'bye_old'],
    '+ QB swap, missing, win totals': LEAN + ['wt18'], '+ QB swap, missing, scores, weighted EPA, win totals': LEAN + ['base', 'wepa_fix', 'wt_early'],
    'LEAN: team rating, home, QB swap, missing': LEAN}

lines = []


def say(*a):
    lines.append(' '.join(str(x) for x in a))
    print(lines[-1], flush=True)


def load():
    rows = pickle.load(open('cache/picks_rows.pkl', 'rb'))
    for r in rows:
        f, w = r['f'], r['week']
        f['miss_off'] = sum(f['miss_' + g] for g in ('OL', 'WR', 'TE', 'RB'))
        f['miss'] = sum(f['miss_' + g] for g in GROUPS)
        f['miss_def'] = f['miss'] - f['miss_off']
        f['wt18'], f['late'] = f['wt'] * (1 - (w - 1) / 18), f['home'] * (w - 9) / 9
    return rows


def moments(rows, names, halflife, now):
    """Weighted X'X, X'y and row count of some games: all a ridge needs, and they add up over seasons."""
    X = np.array([[r['f'][n] for n in names] for r in rows]); y = np.array([r['margin'] for r in rows], float)
    w = 0.5 ** ((now - np.array([r['season'] for r in rows])) / halflife) if halflife else np.ones(len(y))
    return X.T @ (w[:, None] * X), X.T @ (w * y), w.sum(), X, y


def solve(A, b, n, names, lam):
    sd = np.sqrt(np.diag(A) / n) + 1e-9
    P = lam * np.eye(len(names)); P[names.index('home'), names.index('home')] = 0
    return np.linalg.solve(A / np.outer(sd, sd) + P, b / sd) / sd


def ridge(rows, names, lam, halflife=None, now=None):
    """ratings_lib.fit with season weights: no intercept, home edge not penalised."""
    return solve(*moments(rows, names, halflife, now)[:3], names, lam)


def choose_lam(rows, names, halflife=None, now=None):
    """The penalty with the least error when each season is predicted from the others."""
    parts = [moments([r for r in rows if r['season'] == q], names, halflife, now) for q in sorted({r['season'] for r in rows})]
    A, b, n = (sum(p[i] for p in parts) for i in range(3))
    return min(LAMS, key=lambda lam: sum(((X @ solve(A - a, b - c, n - m, names, lam) - y) ** 2).sum() for a, c, m, X, y in parts))


def walk(rows, names, first=FIRST_PRED, last=2026, halflife=None):
    out = {}
    for s in range(first, last + 1):
        tr, te = [r for r in rows if r['season'] < min(s, LAST + 1)], [r for r in rows if r['season'] == s]
        kw = dict(halflife=halflife, now=s)
        b = ridge(tr, names, choose_lam(tr, names, **kw), **kw)
        out.update({r['id']: float(np.dot(b, [r['f'][n] for n in names])) for r in te})
    return out


def walk_old(rows):
    """The old fit as it was: standardised inputs, a free intercept, penalty by leave-one-season-out."""
    rows = [r for r in rows if r['season'] >= 2014]

    def fit(rs, lam):
        X = np.array([[r['old'][n] for n in OLD_ALL] for r in rs]); mu, sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[(X - mu) / sd, np.ones(len(X))]; P = lam * np.eye(Z.shape[1]); P[-1, -1] = 0
        b = np.linalg.solve(Z.T @ Z + P, Z.T @ np.array([r['margin'] for r in rs], float))
        return lambda q: np.c_[(np.array([[r['old'][n] for n in OLD_ALL] for r in q]) - mu) / sd, np.ones(len(q))] @ b
    out = {}
    for s in range(2016, 2027):
        tr, te = [r for r in rows if r['season'] < min(s, LAST + 1)], [r for r in rows if r['season'] == s]
        by = {q: [r for r in tr if r['season'] == q] for q in {r['season'] for r in tr}}
        lam = min((10, 30, 100, 300, 1000), key=lambda l: sum(((fit([r for r in tr if r['season'] != q], l)(v) - [r['margin'] for r in v]) ** 2).sum() for q, v in by.items()))
        out.update(zip((r['id'] for r in te), fit(tr, lam)(te).tolist()))
    return out


def phi(x, sd):
    return np.clip([L.wp(v, sd) for v in x], 1e-6, 1 - 1e-6)


def log_loss(p, win):
    return -(win * np.log(p) + (1 - win) * np.log(1 - p))


def win_sd(x, y):
    """The normal spread that gives the best win chances (log loss), ties left out."""
    nt = y != 0
    return float(min(np.arange(10, 18.01, .1), key=lambda s: log_loss(phi(x[nt], s), y[nt] > 0).mean()))


def arr(pred, G, lo, hi):
    ids = [i for i in pred if lo <= G[i]['season'] <= hi]
    return ids, np.array([pred[i] for i in ids]), np.array([G[i]['margin'] for i in ids], float)


def chances(pred, G, first, how='wins', start=0):
    """{id: home win chance}; the spread comes from the walk-forward misses of earlier seasons."""
    out = {}
    for s in range(first, 2027):
        _, x, y = arr(pred, G, start, min(s, LAST + 1) - 1)
        sd = win_sd(x, y) if how == 'wins' else float(np.std(x - y))
        ids, x, _ = arr(pred, G, s, s)
        out.update(zip(ids, phi(x, sd)))
    return out


def share(pred, line, G, lo, hi):
    ids = [i for i in pred if i in line and lo <= G[i]['season'] <= hi]
    d, e = np.array([pred[i] - line[i] for i in ids]), np.array([G[i]['margin'] - line[i] for i in ids])
    return float(np.clip(d @ e / (d @ d), 0, 1))


def blend(pred, line, G, first):
    """Closing line plus the share of (SAM - line) that was right in earlier seasons."""
    out = {}
    for s in range(first, 2027):
        w = share(pred, line, G, 0, min(s, LAST + 1) - 1)
        out.update({i: w * pred[i] + (1 - w) * line[i] for i in pred if i in line and G[i]['season'] == s})
    return out


def versus(name, new, old, G, lo, hi, pn=None, po=None):
    ids = [i for i in new if i in old and lo <= G[i]['season'] <= hi]
    a, b, y = np.array([new[i] for i in ids]), np.array([old[i] for i in ids]), np.array([G[i]['margin'] for i in ids], float)
    wk = np.array([G[i]['season'] * 100 + G[i]['week'] for i in ids]); nt = y != 0; win = y[nt] > 0
    acc = lambda x: np.mean((x[nt] > 0) == win)
    s = f'{name:52s} {lo}-{hi} n={len(ids):4d} error {np.mean((a - y) ** 2):6.2f} vs {np.mean((b - y) ** 2):6.2f}, diff %+.2f [%+.2f, %+.2f]  winners {acc(a):.3f} vs {acc(b):.3f}' % bench.interval((a - y) ** 2 - (b - y) ** 2, wk)
    if pn:
        p, q = np.array([pn[i] for i in ids])[nt], np.array([po[i] for i in ids])[nt]
        s += (f'\n{"":52s} Brier {np.mean((p - win) ** 2):.4f} vs {np.mean((q - win) ** 2):.4f}, diff x1000 %+.2f [%+.2f, %+.2f]' % bench.interval(1000 * ((p - win) ** 2 - (q - win) ** 2), wk[nt])
              + f'  log loss {log_loss(p, win).mean():.4f} vs {log_loss(q, win).mean():.4f}, diff x1000 %+.2f [%+.2f, %+.2f]' % bench.interval(1000 * (log_loss(p, win) - log_loss(q, win)), wk[nt]))
    say(s)


def reliability(name, p, G, lo, hi):
    """Chance given to the favourite against how often it won."""
    ids = [i for i in p if lo <= G[i]['season'] <= hi and G[i]['margin']]
    q = np.array([max(p[i], 1 - p[i]) for i in ids]); won = np.array([(p[i] > .5) == (G[i]['margin'] > 0) for i in ids])
    say(f'{name}, {lo}-{hi}: ' + '  '.join(f'{int(a * 100)}-{int(b * 100)}%: said {q[m].mean():.3f} won {won[m].mean():.3f} (n={m.sum()})'
                                          for a, b in ((.5, .55), (.55, .6), (.6, .65), (.65, .7), (.7, .75), (.75, .8), (.8, 1)) for m in [(q >= a) & (q < b)] if m.any()))


def summary(pred, G, p):
    ids = [i for i in pred if G[i]['season'] > LAST and G[i]['spread'] is not None]
    x, y = np.array([pred[i] for i in ids]), np.array([G[i]['margin'] for i in ids], float); nt = y != 0
    out = dict(games=len(ids), winners=round(float(np.mean((x[nt] > 0) == (y[nt] > 0))), 4), mse=round(float(np.mean((x - y) ** 2)), 1))
    if p:
        q = np.array([p[i] for i in ids])[nt]
        out.update(log_loss=round(float(log_loss(q, y[nt] > 0).mean()), 4), brier=round(float(np.mean((q - (y[nt] > 0)) ** 2)), 4))
    return out


def main():
    rows = load()
    G = {r['id']: r for r in rows}
    line = {r['id']: r['spread'] for r in rows if r['spread'] is not None}
    ref = walk(rows, RH, 2008, 2018)
    say('Ideas on the choose years, against team rating + home edge')
    for name, names in TRIED.items():
        versus(name, walk(rows, names, 2008, 2018), ref, G, 2008, 2018)
    lean = walk(rows, LEAN)
    ref_all = walk(rows, RH, 2008, 2024)
    for lo, hi in ((2019, 2024), (2008, 2024)):
        versus('LEAN vs team rating + home', lean, ref_all, G, lo, hi)
    for h in (4, 8, 15):
        versus(f'LEAN, seasons fading with a {h}-year half-life, vs LEAN', walk(rows, LEAN, 2008, 2018, h), lean, G, 2008, 2018)
    old = walk_old(rows)
    p_new, p_old = chances(lean, G, 2008, 'margin'), chances(old, G, 2018, 'margin')
    bl, blo = blend(lean, line, G, 2008), blend(old, line, G, 2018)
    say('\nOld 34-input model against LEAN')
    versus('choose years the old model covers', lean, old, G, 2016, 2018)
    versus('confirm', lean, old, G, 2019, 2024, p_new, p_old)
    versus('pooled', lean, old, G, 2016, 2024)
    versus('sanity only', lean, old, G, 2025, 2026, p_new, p_old)
    versus('average of old and LEAN, vs LEAN', {i: (lean[i] + old[i]) / 2 for i in old}, lean, G, 2016, 2018)
    say('\nWin chances: spread fitted to wins against the spread of the margin misses')
    for name, x in (('SAM', lean), ('closing line', line)):
        a, b = chances(x, G, 2008), chances(x, G, 2008, 'margin')
        for lo, hi in ((2008, 2018), (2019, 2024), (2008, 2024)):
            versus(name, x, x, G, lo, hi, a, b)
    p_line, p_bl, p_blo = chances(line, G, 2008), chances(bl, G, 2010, start=2008), chances(blo, G, 2019, 'margin')
    p_blm = chances(bl, G, 2010, 'margin', start=2008)
    for lo, hi in ((2010, 2018), (2019, 2024), (2010, 2024)):
        versus('SAM + market', bl, bl, G, lo, hi, p_bl, p_blm)
    say('\nSAM + market')
    for lo, hi in ((2010, 2018), (2019, 2024), (2010, 2024), (2025, 2026)):
        versus('new blend vs closing line', bl, line, G, lo, hi, p_bl, p_line)
    versus('new blend vs old blend', bl, blo, G, 2019, 2024, p_bl, p_blo)
    say()
    for lo, hi in ((2008, 2018), (2019, 2024)):
        reliability('SAM (LEAN)', p_new, G, lo, hi)
    reliability('Old model', p_old, G, 2019, 2024)
    reliability('SAM + market', p_bl, G, 2019, 2024)
    open(os.path.join(HERE, 'picks_results.txt'), 'w').write('\n'.join(lines) + '\n')
    if '--write' in sys.argv:
        train = [r for r in rows if r['season'] <= LAST]
        lam = choose_lam(train, LEAN)
        _, x, y = arr(lean, G, 0, LAST)
        bi, bx, by = arr(bl, G, 0, LAST)
        base = {r['id']: r['f']['base'] for r in rows}
        out = dict(made=str(datetime.date.today()), trained_on=[START, LAST], tested_on=[2025, 2026], coef=dict(zip(LEAN, ridge(train, LEAN, lam).tolist())), ridge=lam,
                   sigma=round(float(np.std(x - y)), 2), blend=dict(weight_on_sam=round(share(lean, line, G, 0, LAST), 3), sigma=round(win_sd(bx, by), 2)),
                   test=dict(sam=summary(lean, G, p_new), closing_line=summary({i: line[i] for i in lean if i in line}, G, p_line),
                             sam_plus_market=summary(bl, G, p_bl), scores_only=summary(base, G, None)))
        json.dump(out, open('sam_params.json', 'w'), indent=1)
        print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
