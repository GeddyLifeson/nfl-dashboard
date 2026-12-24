# Ratings overhaul, November 2026

Goal: power rankings, team ratings, player ratings and play-style tags that are as accurate as the public data
allows, with no sportsbook number anywhere in them. Game picks are a separate model and were left alone.

Everything below can be re-run: `python research/ratings_eval.py`, `python research/players_eval.py`,
`python research/traits_eval.py`, `python research/predictions_check.py`, `python alltime.py`, `python test_ratings.py`.
Full outputs are in the `*_results.txt` files next to this one.

## What was wrong before

| Area | Problem |
|---|---|
| Power rating | It was the team part of the game-picks regression, and two of its inputs were preseason ratings made from sportsbook season win totals. It also depended on two files from someone else's project. |
| Power rating | 34 overlapping inputs with some weights pointing the wrong way (a better defensive success rate lowered the rating). It had never been tested as a rating. |
| Team card | OVR, OFF and DEF were ranks stretched to 60-99, so a tiny gap and a huge gap between neighbours looked the same. |
| Player ratings | Hand-picked weights (60/20/20 and so on) with no test behind them. |
| Player ratings | No allowance for sample size: 100 plays counted like 500. The best player was always 100 and the worst 0, so one outlier set the scale. |
| Player ratings | This season only. Defenders rated on raw tackle and sack counts. Kickers on raw field-goal %. |
| Tags | Cut-offs on raw percentiles, never checked for whether they hold up. "Deep threat" used yards per catch although target depth is in the data. |

## Team rating (teamrate.py)

The inputs, weights and test of the live rating changed on 2026-12-23: see `structure_2026-12.md`. The November study is kept below.

Every play since 1999 goes into a bucket: dropbacks that did not end in a turnover, designed runs, interceptions,
lost fumbles, penalties, field goals, punts, kickoffs, plus successful plays above average, points, and the capped
final margin (blowouts past 21 count as 21). Each bucket is in expected points per game, adjusted for opponents
and home field, weighted toward recent games (3% less per week back). Last season is a sliding window (since
2026-12-07, see "Last season" below): before week w, last season's weeks w-18 count, each game at half weight. A ridge regression fitted on 2000-2024 gives each bucket the weight that best predicted
future margins. The starting quarterback's value (public 538 formula from box-score stats, adjusted for defenses,
new QBs start at backup level) is added. Rating = Offense + Defense + Special teams + Penalties + Quarterback,
in points per game against an average team.

Test: the rating gap plus home field, on games the weights never saw.

| Rating | 2014-24, each season predicted from the others (2,879 games) | 2025-26 frozen (422 games) |
|---|---|---|
| New SAM rating, no book input | error 171.19, winners 65.1% | error 160.68, winners 63.1% |
| Old SAM rating (with book win totals) | error 173.68, winners 64.9% | error 161.76, winners 61.9% |
| Old SAM rating, win totals removed | error 173.97, winners 64.4% | error 161.69, winners 61.2% |
| Scores only | error 176.33, winners 64.0% | error 165.27, winners 62.6% |

Error is mean squared error of the margin (lower is better). New minus old on 2014-24: -2.49, 95% interval -4.28
to -0.73, so the gain there is real. On 2025-26 it is -1.08 with an interval of -5.36 to +3.41: 422 games is too
few to tell. Over all of 2000-2024 (6,447 games) the new rating beats scores-only by 3.97 (interval 2.63 to 5.36).
Rating after 4, 8 and 12 weeks against the rest of the season: correlation 0.56 / 0.55 / 0.56 for the new rating
and 0.54 for scores-only on 2002-2024; on 2025 alone the two are about level (0.34-0.38 new, 0.37-0.46 scores).
For scale only, never used in the fit: the closing line's error on 2014-24 is 167.36.

## Last season: sliding window (2026-12-07)

The owner's rule: last season should fade out week by week as this season's games are played. Preseason is all of
last season; each week played drops one week of last season; after week 18 only this season counts. Before, last
season was a fixed starting point (half of last season's final rating, worth 9 games for the team rating and 8
games / 200 plays for the picks), so it was still about 47% of the team rating's weight in week 13 and never
fell below about 40%.

Backtest (research/window_eval.py, research/window_picks.py; same games, same ridge fits):

| Team rating | 2000-24, each season from the others (6,447 games) | 2025-26 frozen (464 games) |
|---|---|---|
| Old fixed prior (9 games x half) | error 178.21, winners 65.0% | error 156.98, winners 62.1% |
| Window, last season's games in full | error 181.37, winners 64.9% | error 158.90, winners 61.3% |
| Window, last season's games at half (live) | error 178.95, winners 65.2% | error 155.98, winners 61.5% |

Full-weight window minus old: +3.15 (95% interval 2.0 to 4.3), worse at every stage of the season, so it is not
used. Half-weight window minus old: +0.74 (0.1 to 1.4) on 2000-24, -1.0 (-3.3 to +1.3) on 2025-26: about level.

| Picks model (refit on 2014-24) | 2014-24 out-of-season error | 2025-26: winners, error, log loss |
|---|---|---|
| Old fixed prior | 172.44 | 65.2%, 155.6, 0.6284 |
| Window, full weight | 174.15 | 64.7%, 156.8, 0.6292 |
| Window, half weight (live) | 172.86 | 64.5%, 155.3, 0.6263 |

In the picks model the window covers the scores rating, the opponent-adjusted EPA and success rates, and the
weighted EPA. Not changed: quarterback values (a running average over each QB's own starts), the preseason
win-total rating (picks only) and player cards.

## Player ratings (playerrate.py)

- Each stat is pulled toward the position average by an amount measured from odd weeks against even weeks,
  2006-2022. Examples for QBs: sack rate is half-trusted after 260 dropbacks, EPA per play after 340 plays,
  interception rate after 851 attempts. Kicker accuracy above expected: 822 attempts, which is to say almost never.
- Last season counts where it helped predict the rest of the season: QB 0.3, RB 0.5, defenders 0.3-0.5, WR and
  TE 0 (it made them worse), kickers the last two seasons.
- QB, RB, WR, TE: efficiency is a fitted mix of stats, value = (efficiency - bench level) x workload, in expected
  points per game.
- Defenders: each sack (1.45 points), QB hit (0.2), tackle for loss (1.0), stop (0.55), pass broken up (0.75),
  interception (3.5) and forced fumble (2.0) at its measured value, each steadied separately.
- Linebackers with at least one sack or QB hit per five tackles are rated as edge rushers (the stat file labels
  both kinds "LB").
- OVR = 72 for an average qualifier, 9 per standard deviation.
- Since 2026-12: a defender's value is what he is expected to make per game from here, fitted on 2013-2024 from those
  steadied rates and his share of snaps. Every player also has a likely rank range (80%). See `players_2026-12.md`.

Test on 2023-2025: rate after week 8, compare with weeks 9+, defenders' lines fitted on 2013-2022. Rank correlation,
new vs the old position score: ahead on 13 of 21 measures. Sacks per game are now ahead for EDGE (0.57 vs 0.54) and
DL (0.38 vs 0.37). Behind by 0.01 or less on passes defended for CB and S, LB plays made and one RB measure; further
behind on LB stops (0.73 vs 0.74), TE yards (0.56 vs 0.57) and kicker accuracy, which neither rating predicts.

Limits that no formula fixes with public data: no coverage or blocking grades, so corners who are never thrown
at and all offensive linemen cannot be rated properly; pressures are not recorded, only sacks and hits.

## Tags (traits.py)

A tag is shown only if, across 2014-2025, players (or teams) who earned it through week 8 met the same rule on
weeks 9+ alone at least 30% of the time and at least twice as often as chance. 30 of 69 rules passed. Dropped as
noise include: Accurate, Ball-safe and Game manager (QB), Big-play back and Goal-line back, Red-zone threat,
Efficient, Strip specialist, Ball hawk, every kicker tag, and for teams every defensive tag plus Turnover-prone,
Disciplined and Penalty-prone. Kept for teams: Pass-first, Run-first, Strong passing game, Strong run game,
Explosive offense. Deep threat now uses target depth.

## Game picks

Swapping the new team rating into the picks model, keeping its other factors: error 171.34 vs 172.44 on 2014-24
(interval -2.68 to +0.36) and 158.15 vs 158.43 on 2025-26. Not a measurable gain, so the picks model is unchanged.
It still uses book win totals as one input; removing them costs it nothing measurable either.

## All-time (alltime.py)

1999 is the first season with play-by-play. Team seasons use that season's games only. Player seasons are compared
with the same position that same year. Careers before 1999 are cut off at 1999. Regular season only.

## Injuries part (2026-12-23)

Regulars at other positions who are out for the next game, or have left the team, now count against it (0.61 points each). Walk-forward error
2014-24: 170.70 against 171.43, difference -0.73 (-1.24 to -0.24). A new quarterback estimate, removing the
quarterback double count, roster continuity and coaching changes did not hold up. Details: `personnel_2026-12.md`.
