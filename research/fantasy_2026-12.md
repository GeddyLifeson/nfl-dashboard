# Fantasy projections, December 2026

Scope: `fantasy.py` (QB, RB, WR, TE), `fantasy_league.py`. Scoring: full PPR, 4-point passing TD, -1 interception.
Rerun: `python research/fantasy_bench.py`. Old = commit afc7f33. Every number is walk-forward (each season fitted on
earlier seasons from 2014). Chosen on 2019-22, confirmed on 2023-24; 2025-26 is a sanity check.

## Shipped

New against old, both fitted the same way, scored on the same player-games (95% intervals over whole weeks):

| Years | MAE diff (all) | Start/sit diff, points (all) |
|---|---|---|
| choose 2019-22 | -0.105 [-0.119, -0.092] | +0.96 [+0.73, +1.19] |
| confirm 2023-24 | -0.114 [-0.141, -0.087] | +0.89 [+0.51, +1.27] |
| pooled 2019-24 | -0.108 [-0.121, -0.095] | +0.94 [+0.75, +1.14] |
| 2025-26 | -0.095 [-0.121, -0.065] | +1.22 [+0.78, +1.66] |

Pooled 2019-24 by position: MAE QB -0.474 [-0.556, -0.391], RB -0.076 [-0.096, -0.055], WR -0.062 [-0.079, -0.045],
TE -0.050 [-0.066, -0.034]. Start/sit QB +2.15 [+1.53, +2.79], RB +0.93 [+0.50, +1.36], WR +0.22 [-0.01, +0.44],
TE +0.43 [-0.23, +1.07]: the WR and TE start/sit gains are not distinguishable from zero.

What did the work (choose years, added to the old features with the fixes below):

- Role (fast-decay usage, last game's snap share, games missed): MAE -0.051, start/sit +0.37.
- Teammates sitting out (now also a regular who missed the last game and is not on the report) and the player's share
  and rank among available teammates at his position: MAE -0.031, start/sit +0.34.
- "This player is this game's starting QB": QB MAE -0.301 [-0.381, -0.222], start/sit +1.19. The old model knew the
  starter's EPA but not whether the row was the starter.

Starting QB caveat: history uses the schedule file's actual starter. Live, the file holds the expected starter, so a
late change is missed. With no knowledge of this week's starter at all (last starter assumed), the pooled gain is
still MAE -0.086 [-0.098, -0.072]; QB -0.266 instead of -0.474.

Validity fixes, none measurably worse:

- The opponent factor divided by the league average over the whole season, including later weeks. Now earlier weeks
  only. Effect on MAE 0.002.
- Wind and cold came from the observed game weather (and were blank, so 8 mph, for future games). Removed from QB,
  RB, WR and TE: MAE 4.557 without against 4.554 with.
- Scoring: fumbles lost on kick returns (28 to 38 player-games a season) and offensive fumble-recovery TDs were missing.
- Lineup: a locked FLEX starter could be moved into the RB or WR slot; reserve (IR) players could be picked.
- Week 1 had no projections at all; rostered players with a game last season now get one.

## Floor and ceiling

10th and 90th percentile of past scores at the same projection (12 bins per position). Share inside, walk-forward
2023-24: QB 76.7%, RB 86.0%, WR 85.4%, TE 88.3% (target 80%); among 8+ scorers 76.3%, 83.6%, 81.1%, 82.3%. Low
projections have a floor of 0, which is why all-player coverage runs high; QB runs a little narrow.

## Rest of season

A second ridge per position predicts points per game over the player's remaining games through week 17 (weeks 2-13,
3+ games left). Against the season average, pooled 2019-24: MAE -0.586 [-0.719, -0.465], start/sit +5.22 [+4.30,
+6.16]. On the choose years it also beat reusing the next-week model (-0.051 [-0.071, -0.032]). It assumes the player
plays; injury risk is not modelled.

## Tried and dropped (choose years 2019-22 unless said)

Differences are MAE, all positions, against the old features with the opponent fix unless said.

1. Expected fantasy points from play-by-play (yard line x air yards table fitted on 2009-12), TD over expected,
   red-zone, goal-line and end-zone counts: -0.005 [-0.009, -0.001] alone (RB -0.015, start/sit -0.02); nothing once
   role and teammate features were in (-0.000 [-0.003, +0.003]). Dropped, so no play-by-play is needed.
2. Opportunity shares built from expected points instead of box-score volume: box score was better by 0.007.
3. Boosted trees (numpy, depth 3, 250 rounds): helped before the starter flag, worse than ridge after it
   (+0.023 [+0.011, +0.035]); averaged with ridge -0.004 [-0.010, +0.001].
4. Squared and interaction terms: -0.004 [-0.009, +0.002].
5. Replacing the Out/Doubtful vacated volume with the broader one: RB +0.020 worse. Both are kept.
6. Without implied team points: 0.024 worse, so they stay.
7. Schedule strength (mean opponent factor of remaining games) in rest-of-season value: -0.001 [-0.004, +0.002].
8. Defense: opposing QB's EPA and whether he is new, plus own implied points: -0.0004 [-0.016, +0.016]. No change.
9. Kicker and defense without weather: kicker worse (+0.007 [-0.001, +0.015], confirm +0.008), defense +0.002. Kept.

About 20 feature sets and models were compared in total.

## Not tested

- Position-specific blend weights with Sleeper: only weeks 11-12 and 16-17 of 2026 are saved on this machine. The
  blend stays 50/50. `fantasy_vs_sleeper.py` needs the 2025-26 `proj_*.json` files to rerun.
- Players who did not appear: rows exist only for players with a stat line.

## Sources

- ffverse expected fantasy points, the idea behind item 1: https://github.com/ffverse/ffopportunity
- PFF, weighted opportunity against raw touches: https://www.pff.com/news/fantasy-football-weighted-opportunity-a-better-fantasy-football-predictor-than-raw-touches
- Averaging projection sources beats single ones: https://www.r-bloggers.com/who-has-the-best-fantasy-football-projections-espn-cbs-nfl-com-or-fantasypros/
