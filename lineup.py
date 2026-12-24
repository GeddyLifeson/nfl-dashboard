"""Lineup features: who is starting at quarterback and who is missing, known before kickoff.

Shared by the backtest (lineup_backtest.py, which fits how many points each feature is worth) and
the live predictions (build.py), so both measure absences the same way.

  qb:     (starter's EPA per dropback - team's EPA per dropback so far) x 35 dropbacks a game.
          The starter's EPA mixes this season's prior games with last season's, shrunk toward
          backup level (-0.10) by 150 dropbacks; little-used QBs count as backups.
  groups: for OL, WR, TE, RB, EDGE, DL, LB, CB, S: the sum over missing players of
          snap share x share of the team's games he played x chance he sits
          (Out 1, Doubtful .85, Questionable .25, regular who missed the last game and is not
          on the report .9, or .1 when he practised in full and carries no game status). Only games before this one are used.
"""
import csv, gzip, re
from collections import defaultdict
import nflv

GROUP = {'T': 'OL', 'OT': 'OL', 'G': 'OL', 'OG': 'OL', 'C': 'OL', 'OL': 'OL', 'WR': 'WR', 'TE': 'TE',
         'RB': 'RB', 'FB': 'RB', 'DE': 'EDGE', 'OLB': 'EDGE', 'EDGE': 'EDGE', 'DT': 'DL', 'NT': 'DL', 'DL': 'DL',
         'LB': 'LB', 'ILB': 'LB', 'MLB': 'LB', 'CB': 'CB', 'S': 'S', 'FS': 'S', 'SS': 'S', 'DB': 'S'}
GROUPS = ['OL', 'WR', 'TE', 'RB', 'EDGE', 'DL', 'LB', 'CB', 'S']
P_STATUS = {'Out': 1.0, 'Doubtful': 0.85, 'Questionable': 0.25}
P_MISSED_LAST = 0.9
P_CLEARED = 0.1                                         # missed the last game, full practice, no game status: 10% sat in 2013-18, 8.5% in 2019-26
PRIOR_EPA, PRIOR_DB, DB_PER_GAME = -0.10, 150, 35.0
FIX = {'LAR': 'LA', 'OAK': 'LV', 'SD': 'LAC', 'STL': 'LA', 'WSH': 'WAS', 'JAC': 'JAX'}


def norm(n):
    n = re.sub(r"[^a-z ]", "", (n or '').lower().replace('-', ' '))
    return re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", n).strip()


def short(n):
    p = norm(n).split()
    return (p[-1], p[0][0]) if p else ('', '')


class Season:
    """Everything needed to build lineup features for one season's games."""

    def __init__(self, season, passing=True):
        self.season = season
        self.passing = defaultdict(lambda: [0, 0.0])        # (week, team, passer) -> dropbacks, epa
        self.prev_qb = defaultdict(lambda: [0, 0.0])         # passer -> last season's dropbacks, epa
        self.prev_passing_by_team = defaultdict(lambda: [0, 0.0])
        if passing:                                         # not needed for missing(), and slow
            self._load_passing(season, self.passing)
        if passing and season - 1 >= 2011:                  # play-by-play goes back further, snap counts start 2012
            self._load_passing(season - 1, self.prev_passing_by_team)
            for (_, _, qb), (n, e) in self.prev_passing_by_team.items():
                self.prev_qb[qb][0] += n; self.prev_qb[qb][1] += e
        self.snaps = defaultdict(dict)                      # (team, week) -> {player key: (pos, share, name)}
        self.pfr = {}                                       # (team, player key) -> Pro Football Reference id
        rows, ids = [], defaultdict(set)
        for r in csv.DictReader(open(nflv.get('snaps', season), encoding='utf-8')):
            pct = max(float(r['offense_pct'] or 0), float(r['defense_pct'] or 0))
            if r['game_type'] == 'REG' and pct > 0:
                team = FIX.get(r['team'], r['team'])
                rows.append((team, pct, r)); ids[(team, short(r['player']))].add(r['pfr_player_id'])
        self.shared = {k for k, v in ids.items() if len(v) > 1}   # teammates with the same last name and initial
        for team, pct, r in rows:
            key = self.key(team, r['player'])
            self.snaps[(team, int(r['week']))][key] = (r['position'], pct, r['player'])
            self.pfr[(team, key)] = r['pfr_player_id']
        self.status = defaultdict(dict)                     # (team, week) -> {player key: status}
        self.cleared = defaultdict(dict)                    # (team, week) -> {player key: True} for a full practice and no status
        for r in csv.DictReader(open(nflv.get('injuries', season), encoding='utf-8')):
            if r['game_type'] == 'REG':
                team = FIX.get(r['team'], r['team'])
                at, key = (team, int(r['week'])), self.key(team, r['full_name'])
                if r['report_status'] in P_STATUS:
                    self.status[at][key] = r['report_status']
                elif r['practice_status'].startswith('Full'):
                    self.cleared[at][key] = True

    def key(self, team, name):
        """Last name and first initial, because sources spell first names differently; the full name when teammates share that."""
        return norm(name) if (team, short(name)) in self.shared else short(name)

    @staticmethod
    def _load_passing(season, into):
        with gzip.open(nflv.get('pbp', season), 'rt', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r['season_type'] == 'REG' and r['qb_dropback'] == '1' and r['passer_player_id'] and r['qb_epa'] not in ('', 'NA'):
                    x = into[(int(r['week']), FIX.get(r['posteam'], r['posteam']), r['passer_player_id'])]
                    x[0] += 1; x[1] += float(r['qb_epa'])

    def _est(self, qb, week):
        """A quarterback's EPA per dropback from last season and this season's earlier games, shrunk toward a backup."""
        n, e = self.prev_qb.get(qb, [0, 0.0])
        for (w, _, q), (dn, de) in self.passing.items():
            if w < week and q == qb:
                n += dn; e += de
        return (e + PRIOR_EPA * PRIOR_DB) / (n + PRIOR_DB)

    def main_qb(self, team, week):
        """The passer with the most dropbacks for this team so far (week 1: last season's)."""
        count = defaultdict(int)
        for (w, t, q), (n, _) in self.passing.items():
            if t == team and w < week:
                count[q] += n
        if not count:
            for (_, t, q), (n, _) in self.prev_passing_by_team.items():
                if t == team:
                    count[q] += n
        return max(count, key=count.get) if count else None

    def qb(self, team, starter, week):
        """Points per game the starter adds over the team's usual quarterback (0 when he is that QB)."""
        main = self.main_qb(team, week)
        if not starter or not main or starter == main:
            return 0.0
        return (self._est(starter, week) - self._est(main, week)) * DB_PER_GAME

    @staticmethod
    def _by_short(d):
        """Teammates with the same last name and initial merged, as when the weights were fitted: telling them apart
        raised the picks error on 2019-24 (research/audit_2026-12.md), so missing() waits for a refit."""
        return {k if isinstance(k, tuple) else short(k): v for k, v in d.items()}

    def missing(self, team, week):
        """{group: sum of snap share x share of games played x chance he sits} for this game."""
        weeks = sorted(w for (t, w) in self.snaps if t == team and w < week)
        out = dict.fromkeys(GROUPS, 0.0)
        if not weeks:
            return out
        role = defaultdict(list)
        for w in weeks:
            for key, (pos, pct, _) in self._by_short(self.snaps[(team, w)]).items():
                role[key].append((pos, pct))
        last = self._by_short(self.snaps[(team, weeks[-1])])
        report = self._by_short(self.status.get((team, week), {}))
        cleared = self._by_short(self.cleared.get((team, week), {}))
        for key, games in role.items():
            pos = games[-1][0]
            g = GROUP.get(pos)
            if not g:
                continue
            share = sum(p for _, p in games) / len(games)
            st = report.get(key)
            if st:
                p = P_STATUS[st]
            elif key not in last and share >= 0.5 and len(games) >= 2:
                p = P_CLEARED if key in cleared else P_MISSED_LAST
            else:
                continue
            out[g] += share * len(games) / len(weeks) * p
        return out

    def missing_players(self, team, week):
        """Readable list of the absences behind missing(): (name, position, why, weight)."""
        weeks = sorted(w for (t, w) in self.snaps if t == team and w < week)
        if not weeks:
            return []
        role = defaultdict(list)
        names = {}
        for w in weeks:
            for key, (pos, pct, name) in self.snaps[(team, w)].items():
                role[key].append((pos, pct)); names[key] = name
        last = self.snaps[(team, weeks[-1])]
        report, cleared = self.status.get((team, week), {}), self.cleared.get((team, week), {})
        rows = []
        for key, games in role.items():
            pos = games[-1][0]
            if not GROUP.get(pos):
                continue
            share = sum(p for _, p in games) / len(games)
            st = report.get(key)
            p = P_STATUS.get(st, 0.0) if st else (P_MISSED_LAST if key not in last and key not in cleared and share >= 0.5 and len(games) >= 2 else 0.0)
            if p:
                rows.append((names[key], pos, st or 'missed last game', round(share * len(games) / len(weeks) * p, 2)))
        return sorted(rows, key=lambda r: -r[3])
