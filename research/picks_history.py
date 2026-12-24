"""Picks as they stood in the last commit before each kickoff -> pick_corrections.json (needs the full git history).
Only picks without a time stamp need this: until 2026-12-23 a pick could still change after kickoff.

  python research/picks_history.py            # compare and print both records; exit 1 if the file is out of date
  python research/picks_history.py --write    # rewrite the file"""
import json, os, subprocess, sys
import pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from build import CORRECTIONS, archived_picks, grade_history, kickoff
from model import load_games

FIELDS = ('home_margin', 'home_win', 'line')


def git(*args, stdin=None):
    return subprocess.run(['git', *args], input=stdin, capture_output=True, check=True).stdout


def committed(start):
    """{game id: pick} from the last commit before each kickoff."""
    commits = []
    for l in git('log', '--reverse', '--first-parent', '-m', '--raw', '--no-abbrev', '--no-renames', '--format=C %ct', '--', 'history/*.json').decode().splitlines():
        if l.startswith('C '):
            commits.append((pd.Timestamp(int(l[2:]), unit='s', tz='UTC'), {}))
        elif l.startswith(':'):
            meta, path = l.split('\t')
            commits[-1][1][path] = meta.split()[3]
    ids = sorted({b for _, ch in commits for b in ch.values() if set(b) != {'0'}})
    raw, pos, picks = git('cat-file', '--batch', stdin='\n'.join(ids).encode() + b'\n'), 0, {}
    for b in ids:
        end = raw.index(b'\n', pos)
        size = int(raw[pos:end].split()[2])
        picks[b] = json.loads(raw[end + 1:end + 1 + size]).get('upcoming', [])
        pos = end + size + 2
    files, last = {}, {}
    for t, changed in commits:
        files.update(changed)
        shown = {p['id']: p for f in sorted(files) for p in picks.get(files[f], [])}
        last.update({i: p for i, p in shown.items() if i in start and t < start[i]})
    return last


def main():
    games = load_games()
    start = {g['id']: kickoff(g) for g in games}
    last, fixes = committed(start), {}
    for i, p in archived_picks(games, fixes={}).items():
        if 'made' in p or start[i] > pd.Timestamp.now('UTC'):
            continue
        good = {k: last[i][k] for k in FIELDS} if i in last else None          # null: first shown after kickoff, never graded
        if good != {k: p[k] for k in FIELDS}:
            fixes[i] = good
    print(f'{len(fixes)} picks changed after kickoff, by at most '
          f'{max((abs(f["home_margin"] - p["home_margin"]) for i, p in archived_picks(games, fixes={}).items() if (f := fixes.get(i))), default=0):.1f} points')
    print('as archived', grade_history(games, fixes={}))
    print('as shown before kickoff', grade_history(games, fixes=fixes))
    if '--write' in sys.argv:
        with open(CORRECTIONS, 'w') as f:
            f.write('{\n' + ',\n'.join(f' {json.dumps(i)}: {json.dumps(v)}' for i, v in sorted(fixes.items())) + '\n}\n')
    elif json.load(open(CORRECTIONS)) != fixes:
        sys.exit(f'{CORRECTIONS} is out of date: run with --write')


if __name__ == '__main__':
    main()
