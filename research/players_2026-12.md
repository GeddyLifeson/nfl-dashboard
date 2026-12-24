# Player ratings and projections, 2026-12

Protocol: choose on 2014-2020, confirm on 2021-2024, 2025-26 is a sanity check. Anything fitted for a season uses only
earlier seasons (snap counts start in 2013). No sportsbook number is used in what ships.

Re-run: `python research/players_proj_eval.py`, `python research/players_rating_eval.py`, `python playerrate.py fit`.
Full tables: `players_proj_results.txt`, `players_rating_results.txt`, `players_results.txt`.

## Shipped

### Projections (players.py)

One ridge line per position and stat over: the old recent/last-season blend, season average, last game, last season,
share of team targets, carries or passes x team volume x steadied efficiency (also in yards, for touchdowns), snap
share x per-snap rate, and the opponent's allowance. Games with snaps and no stat line now count as zeros.

Change in squared error, pooled over the 14 stats (negative = better, 95% interval resampling weeks):

| Years | vs previous live settings | vs previous formula re-tuned on 2014-2020 |
|---|---|---|
| choose 2014-2020 | -7.0% [-7.8, -6.2] | -3.6% [-4.0, -3.1] |
| confirm 2021-2024 | -6.8% [-8.0, -5.7] | -4.0% [-4.5, -3.4] |
| sanity 2025-2026 | -7.4% [-9.0, -6.1] | -4.3% [-5.0, -3.6] |

The live settings had been tuned on 2023-2024, which favours them in the confirm years. On confirm, 14 of 14 stats are
better on the old test population (games with a stat line), 12 clearly, none clearly worse.

Accuracy is now judged by root mean squared error. Mean absolute error is lowest for the median, which for touchdowns
is zero, so it rewards under-projecting. By mean absolute error a few touchdown stats and QB rushing are level or
slightly worse (confirm: RB rushing TDs 0.395 vs 0.379, TE TDs 0.355 vs 0.335).

### Defender ratings (playerrate.py)

Ridge line from the steadied event rates plus snap share (this season, recency weighted, and last season) to points of
plays made per game over the rest of the season. Rank correlation gap, new minus current, rated before weeks 5, 9, 13:

| Years | yardsticks ahead | clearly ahead | clearly behind | mean gap |
|---|---|---|---|---|
| choose 2014-2020 | 10 of 11 | 5 | 0 | +0.022 |
| confirm 2021-2024 | 11 of 11 | 6 | 0 | +0.031 |
| sanity 2025-2026 | 11 of 11 | 4 | 0 | +0.035 |

Confirm sacks per game: EDGE +0.066 [+0.038, +0.092], DL +0.049 [+0.021, +0.076]. Passes defended + INT: CB +0.031
[+0.011, +0.051], S +0.026 [-0.011, +0.060]. CB plays made was level on choose (-0.001).

No weight in a defender line is negative: a play or a snap never lowers a player (tested in `test_ratings.py`). The
first fit had four such signs (LB QB hit -0.53, S forced fumble -0.80, and last-season snap share for EDGE, DL, LB and
S). Negative terms are now dropped one at a time and the line refitted. EDGE and DL interceptions are left out of the
line as well: split-half 0.02 and 0.03, yet they carried more weight than a sack. Against the unconstrained fit the mean
rank-correlation gap is +0.003 on choose years (LB sacks +0.009 [+0.003, +0.014], EDGE plays made +0.005 [+0.001,
+0.010], nothing clearly worse) and +0.0004 on confirm (no interval excludes zero).

The weights are fitted to predict later production, so they are not the points a play was worth. Large ones on rare
plays (DL forced fumble, LB forced fumble) sit on rates that are shrunk heavily.

LB and EDGE are told apart from the whole season's pressures and tackles (`playerrate.weekly`), so a week 5, 9 or 13
snapshot in the rating test uses later weeks to pick the class. This predates these changes and affects the old and new
rating alike.

Against the old position score (`players_results.txt`, after week 8 of 2023-2025) LB is a little behind on plays made
(0.762 vs 0.767, previous rating 0.782) and stops (0.733 vs 0.744, previous 0.763), unlike the three-snapshot test
above, where LB is ahead. LB is the weakest of the five gains.

### Likely rank range

Each value gets a standard deviation sqrt(tau2 x m / (games + m)), with tau2 and m fitted on 2013-2020 after removing
game-to-game noise. The page shows the 10th to 90th percentile rank from 2000 draws, widened to hold the shown rank.
For 8 of 10 positions the fitted m is 64 games, the top of the search grid, so games played barely change the width;
only TE and kickers narrow much with more games. Coverage check: the share of players whose later per-game value
(game noise included) fell inside the 80% interval was 0.79-0.85 on 2014-2020 and 0.79-0.85 on 2021-2024. That tests
the values, not the finishing ranks. Kickers span almost the whole table (split-half correlation of kick accuracy is
0.02), and the page says not to read their order as skill.

## Tried and dropped

Projections, choose years, pooled squared error against the set without the idea:

| Idea | Change |
|---|---|
| Changed-team flag x (last season - blend) | +0.04% |
| Target/carry share of teammates ruled out | +0.01% |
| Faster usage share (decay 0.4) | -0.03% [-0.07, +0.02] |
| Opponent allowance adjusted for the offenses it faced | +0.03% [-0.01, +0.08] |
| Expected team points from the project's own score data | -0.11% [-0.21, +0.01] |
| Raw opportunities per game, now and last season | +0.02% [-0.04, +0.09] |
| Games played | +0.02% [-0.01, +0.04] |
| Implied team points from closing lines (allowed if labelled) | -0.37% [-0.51, -0.23] |

The last one is real (confirm -0.47%) and is not shipped: it uses closing lines, which the page does not have when it
is built days ahead. It is the obvious next step if the projections page may use the current line.

Ratings, choose years, rank correlation gap on the yardsticks:

| Idea | Result |
|---|---|
| Refit event weights without snaps | CB -0.013 / -0.013, EDGE +0.002 / +0.010 |
| Add per-snap rate, or the current value, to the snap-share line | within 0.003 of snap share alone |
| Recent workload for RB, WR, TE value | RB +0.008 / -0.019 / -0.023, WR -0.005 / -0.013, TE -0.011 / -0.026 |
| The same plus snap share | RB +0.008 / -0.021 / -0.025, WR +0.002 / -0.003, TE -0.008 / -0.028 |
| Unconstrained line (negative weights allowed) | mean 0.003 below the constrained line |
| EDGE and DL interception weight kept | EDGE plays made 0.0014 below leaving it out, DL level |

Offensive ratings, the QB rating, kickers, tags and the All-time tab are unchanged.

## Open: RB and TE ratings

`players_rating_results.txt` also puts every position against the old position score, with intervals. The unchanged
offensive ratings are not uniformly ahead of it: on confirm years RB trails on scrimmage yards per game (-0.037
[-0.120, +0.043]) and touches (-0.069 [-0.157, +0.019]), and TE trails on receiving yards per game (-0.066
[-0.135, -0.001]). RB is ahead on EPA per game, WR ahead on both measures. Recent workload and snap share did not fix
this (table above).

## New data sources: present, not tested

Checked through the GitHub release listing on 2026-12-23. None was downloaded, so none has been tested.

| Release (nflverse-data) | Seasons | Current for 2026 | Size to fetch |
|---|---|---|---|
| `pfr_advstats/advstats_week_{def,rec,rush,pass}_*.csv` | 2018-2026 | yes | about 1.7 MB a season |
| `nextgen_stats/ngs_{passing,receiving,rushing}.csv.gz` | 2016-2026 | yes | 2.0 MB |
| `espn_data/qbr_week_level.csv.gz` | from 2006 | yes (2026-12-22) | 0.5 MB |
| `ftn_charting/ftn_charting_*.csv` | 2022-2026 | yes | about 8 MB a season |
| `pbp_participation/*` | 2016-2025 | no, 2026 is not published | - |

PFR's weekly defense file is the most promising: pressures and targets allowed are what EDGE, DL and CB lack. Outside
work finds pressure rate predicts later sacks better than sack rate does
([Sports Info Solutions](https://www.sportsinfosolutions.com/2024/05/28/under-pressure-projecting-sack-numbers-using-advanced-pass-rushing-metrics/),
[PFF](https://pff.com/news/nfl-true-pass-rushing-snaps-importance-player-evaluation)). With weekly files only from
2018, choosing would use 2019-2021 and confirming 2022-2024.

Releases: https://github.com/nflverse/nflverse-data/releases
