"""Who each player is with today, from the nflverse season roster file (updated daily): trades, waiver claims,
practice squads and releases. Weekly stats only say who a player was with in his last game.

Run: python rosters.py     lists this season's players who are no longer with the team they last played for."""
import csv
import nflv
from lineup import FIX

FREE_AGENT = 'FA'
ON_TEAM = {'ACT', 'INA', 'RES', 'DEV', 'EXE'}      # active, inactive, reserve, practice squad, exempt list


def _rows(season):
    with open(nflv.get('roster', season), encoding='utf-8') as f:
        return list(csv.DictReader(f))


def resolve(rows):
    """[(row, team)]. A player is with a team only if his row is in that team's newest weekly list; the file
    keeps old rows for players who left. Weeks are compared per team because teams may update at different times."""
    newest = {}
    for r in rows:
        newest[r['team']] = max(newest.get(r['team'], 0), int(r['week']))
    return [(r, FIX.get(r['team'], r['team']) if r['status'] in ON_TEAM and int(r['week']) == newest[r['team']] else FREE_AGENT)
            for r in rows]


def current(season):
    """{gsis id: (team or 'FA', roster status)}"""
    return {r['gsis_id']: (team, r['status']) for r, team in resolve(_rows(season)) if r['gsis_id']}


def current_or_empty(season):
    """current(), or {} when the file can't be read, so callers fall back to the last game's team."""
    try:
        return current(season)
    except Exception as e:
        print(f"(current rosters skipped: {e})")
        return {}


def by_pfr(season):
    """{Pro Football Reference id: team or 'FA'}, for the snap counts."""
    return {r['pfr_id']: team for r, team in resolve(_rows(season)) if r['pfr_id']}


def pfr_to_gsis(season):
    return {r['pfr_id']: r['gsis_id'] for r in _rows(season) if r['pfr_id'] and r['gsis_id']}


def latest_week(season):
    return max(int(r['week']) for r in _rows(season))


def apply(ranks, now):
    """Set each ranked player's team to his current one. Returns the changes as [(name, old team, new team)]."""
    moves = []
    for rows in ranks.values():
        for r in rows:
            team = now.get(r['id'], (r['team'],))[0]
            if team != r['team']:
                moves.append((r['name'], r['team'], team))
                r['team'] = team
    return moves


if __name__ == '__main__':
    import players
    season = nflv.current_season()
    last = {p['id']: p for p in players.totals(players.load(season)).values()}
    for name, old, new in sorted(apply({'all': [dict(p, team=FIX.get(p['team'], p['team'])) for p in last.values()]}, current(season))):
        print(f"{name}: {old} -> {new}")
