# Structure of the team rating, December 2026

Tested on its own, before the changes were combined. Final numbers for the live site: `combined_2026-12.md`.

Question: can the team part of the power rating be made more accurate or more trustworthy from public data, with no
sportsbook number? Short answer: nothing tested made it measurably more accurate. A sign bug and
overlapping inputs were fixed at no measurable cost, and every rating now has a tested margin of error.

Run `python research/structure_eval.py` for everything under "Result" (about 2 minutes). `python teamrate.py fit` does
the same and writes `rating_params.json`. Every idea tried, with its number: `research/structure_scan_results.txt`.

## What was wrong

1. **Sign bug.** `derive()` subtracted the defensive side of special teams and penalties, but those values had already
   been flipped so that bigger is better. A team was credited when opponents punted, returned and drew penalties well.
   Both parts had the bug; a refit on correct signs raises the special teams weight from 0.34 to 0.69 and cuts the
   penalties weight from 0.70 to 0.20.
2. **Overlap.** Success rate, dropback value, points and the capped margin measure much the same thing, so the fit gave
   clean passing a negative weight (offense -0.28, defense -0.11). The capped margin also went half to Offense and
   half to Defense whatever a team was good at.
3. `teamrate.py fit` still ran the November study, which would have overwritten the sliding window with the old fixed prior.

## What the rating is now

Four inputs per side (dropbacks without a turnover, runs, interceptions, points with a blowout past 21 trimmed evenly
from both teams), with one weight for offense and defense, plus special teams, penalties and the quarterback. That is 7
weights instead of 15, all positive in every fit from 2008 to 2025 without a constraint, so the non-negative fit in
commit 6789311 is not needed. The sliding window, half weight
for last season, 9-game shrink and 3% weekly fade are unchanged.

## Result

Walk-forward: each season predicted by weights fitted on earlier seasons. Mean squared error of the margin, new minus
live, with a 95% interval that resamples whole weeks.

| Games | n | new | live | difference |
|---|---|---|---|---|
| 2008-24 | 4,415 | 179.02 | 178.86 | +0.15 (-0.55 to +0.92) |
| choose, 2008-18 | 2,816 | 184.95 | 185.09 | -0.14 (-1.09 to +0.80) |
| confirm, 2019-24 | 1,599 | 168.56 | 167.89 | +0.68 (-0.37 to +1.69) |
| 2025-26, sanity only | 496 | 156.47 | 156.26 | +0.21 (-1.21 to +1.58) |

**This is not an accuracy gain.** The small gain in the choose years did not hold in the confirm years, where the new
rating came out worse, inside noise. It ships as a validity fix. Winners: 65.7% against 66.0%.

What improved is the split. Parts at weeks 5, 9 and 13 against the rest of that season, 2008-24 (correlation):

| | new | live |
|---|---|---|
| Offense with points scored | 0.52 | 0.52 |
| Defense with points prevented | 0.34 | 0.37 |
| Defense with points scored (should be low) | 0.13 | 0.32 |
| Offense with points prevented (should be low) | 0.21 | 0.29 |
| Offense part with Defense part, all weeks | 0.13 | 0.69 |

Points scored and points prevented themselves correlate 0.21. A regression of each game's points on both parts at once
is less kind: the new Defense part still moves points scored by 0.24 per point (live -0.14) and the new Offense part
moves points allowed by -0.28 (live -0.07). Some of that is real (field position, clock) and some is return touchdowns.

Scale: slope of the margin on the rating gap, where 1 means a gap of 7 is worth 7.

| Weeks | 1-2 | 3-6 | 7-12 | 13-18 |
|---|---|---|---|---|
| new | 0.87 | 0.95 | 1.07 | 1.08 |
| live | 0.89 | 0.95 | 1.09 | 1.09 |

A gap is worth a little less than it says in weeks 1 and 2, when almost all of the rating is last season's games. Shrinking
those ratings was tested and dropped (below).

Rating against the rest of the season's average margin is the same as before to within 0.01 at every week checked.

## Margin of error (rating_sd, rank_lo, rank_hi)

Freeze a team's rating before week w and look at its errors over the next six weeks. Two different games share only the
error of that team's own rating, so the average product of two errors is the variance of that error; game noise cancels.
A straight line over the weeks smooths it. One standard error is 3.7 points before week 1 and 3.3 after week 16,
so more games narrow it only a little. Single games scatter 12.4 points around true strength.

Coverage: error measured on 2008-18, checked on 2019-24. Targets are 0.80 and 0.95.

| Weeks | team-weeks | inside 80% | inside 95% |
|---|---|---|---|
| 1-4 | 768 | 0.823 | 0.943 |
| 5-9 | 960 | 0.838 | 0.960 |
| 10-15 | 1,152 | 0.805 | 0.956 |

This checks the rating against later results, which are mostly game noise, so it would catch a large mistake in the
error and not a small one. The error differs by week, not by team. The band in commit 6789311 (4.1 down to 2.6) used
end-of-season opponent ratings and a noise figure that included rating error, which makes late-season bands too narrow.
`rank_lo` and `rank_hi` are the 10th and 90th percentile rank over 4,000 redraws of all ratings within their error.

## Ideas that did not ship

About 125 settings were scored on the choose years, so a few good-looking lines are expected by luck. Differences are
2008-18 unless noted; negative is better.

| Idea | Difference | Note |
|---|---|---|
| Garbage time: no cut / 10-90% cut / two smooth win-probability weights | -0.12 / +0.12 / +0.12 / +0.12 | noise; nfelo reports the same for simple cuts |
| Per play instead of per game | +0.24 (-0.24 to +0.72) | pace does not leak in |
| Margin cap 10, 14, 17, 28, log, none | -0.09 to +0.08 | noise |
| Fumbles: add lost, add kept or lost, take them out of the margin | +0.03 to +0.15 | noise |
| Field goals against expectation, alone or out of the margin | +0.03 to +0.10 | noise |
| Third down and red zone split out | +0.61, +0.50 | worse, not significant |
| Passes defended as interception luck | +0.14 | noise |
| Ridge toward equal EPA weights | +0.10 to +0.76 | worse at strong settings |
| Fitting recent seasons more | +0.02, +0.06 | noise |
| Separate shrink for each bucket | -0.04 to +0.03 | no effect |
| Different fade or shrink for offense and defense | -0.01 to +0.15 | no effect in a like-for-like test |
| State-space rating with weekly drift | -0.13 to +1.24 | the best setting (memory of 60 weeks) is inside noise |
| Last season's games at 0.35 instead of 0.5 | -0.15 (-0.54 to +0.21) | noise; full weight +1.41, none +2.01 are clearly worse |
| Home field from the last 1, 2, 3, 5, 8 seasons | +0.29 to +0.02 against the shipped weights | shrinking home field is real, estimating it costs more |
| Bye and rest terms | -0.13 (-0.72 to +0.42) | a prediction term only; it does not change a rating |
| Shrink ratings before weeks 1 and 2 (best of five ways) | -0.20 (-0.38 to -0.02) | failed the confirm years: +0.12 (-0.18 to +0.42), pooled -0.09 (-0.24 to +0.07); the slope in those weeks was 0.75, then 1.10 |
| Success rate kept as a fifth input | +0.17 | brings the overlap back |

The first final candidate included that early shrink and scored +0.96 (-0.18 to +2.11) on the confirm years. Five simpler
versions were then scored there to see where that came from, and the early shrink was removed because its sign flipped. So
the confirm years were looked at more than once:

| Version | choose | confirm | pooled |
|---|---|---|---|
| Shipped | -0.14 | +0.68 | +0.16 (-0.55 to +0.92) |
| Live inputs, signs fixed | +0.09 | +0.31 | +0.17 (-0.34 to +0.71) |
| Live inputs, signs fixed, no negative weights | +0.03 | +0.34 | +0.14 (-0.37 to +0.69) |
| Live inputs, signs fixed, one weight for both sides | +0.02 | +0.39 | +0.16 (-0.43 to +0.77) |
| No negative weights, sign bug kept | -0.10 | +0.16 | 0.00 (-0.15 to +0.14) |

Fixing the signs alone costs about the same pooled as the shipped version, so the shipped one was kept for its split.

## Cost of the last-season rule

The sliding window was kept as required. With the new inputs, the old fixed starting point (half of last season's final
rating, worth 9 games) minus the window is -0.53 (-1.31 to +0.26) on 2008-24: -0.91 on 2008-18 and +0.16 on 2019-24. The
window may cost a little, but the cost is not measurable here.

## Limits

- nflverse's expected-points and win-probability models were trained on all seasons, including the test years.
- Home field in the prediction is the 2000-24 average, 2.26. It averaged 1.4 in 2019-24 and 2.2 in 2025. It is not in the rating.
- About 125 settings and none clearly better suggests this data is close to used up for the team part.

## Sources

- Glickman and Stern (1998), as described in Lopez, Matthews and Baumer, "How often does the best team win?": https://arxiv.org/abs/1701.05976 (state-space team strength)
- Lopez and Bliss (2024), "Bye-Bye, Bye Advantage": https://arxiv.org/abs/2408.10867 (bye worth +2.2 before 2011, +0.3 since)
- nfelo, weighted EPA: https://www.nfeloapp.com/analysis/weighted-EPA-methodology-and-performance/ (win-probability weighting; read as a search summary only, the page did not load)
- Football Perspective, fumble recovery: https://www.footballperspective.com/2014-fumble-recovery-data/ (recovery is close to luck)
- NFL Football Operations, home field in 2020: https://operations.nfl.com/gameday/analytics/stats-articles/what-does-the-nfl-s-home-field-advantage-look-like-in-2020
- FiveThirtyEight, "Why the NFL can't rely on defense": https://fivethirtyeight.com/features/why-the-nfl-cant-rely-on-defense

Sources were read as search summaries, not in full, and were used for ideas only. Every number above was measured here.
