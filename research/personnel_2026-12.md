# Quarterback and personnel, December 2026

Tested on its own, before the changes were combined. Final numbers for the live site: `combined_2026-12.md`.

Question: does the rating get better with a better quarterback estimate, or by knowing who else is playing?
Rerun: `python research/personnel_eval.py` (output in `personnel_results.txt`). Error is mean squared error of the
margin, walk-forward; a negative difference is better; brackets are 95% intervals over weeks. Ideas were chosen on
2008-18 and confirmed on 2019-24.

## Shipped

**Injuries part.** Regulars missing from a team's next game, other than the quarterback, count against it (released and
traded players too, because the results so far include them): snap share x share of
the team's games he played x chance he sits (`lineup.py`, already used by the picks). A player gone for weeks counts
less, since the results already show his absence. One weight for all positions: 0.61 points per full-time regular.
Snap counts and injury reports are in the cache from 2013, so the weight can first be fitted for 2014.

| 2014 on | games | error | live rating | difference |
|---|---|---|---|---|
| choose 2014-18 | 1,280 | 175.55 | 175.85 | -0.30 [-0.60, +0.02] |
| confirm 2019-24 | 1,599 | 166.82 | 167.89 | -1.07 [-1.95, -0.23] |
| pooled 2014-24 | 2,879 | 170.70 | 171.43 | -0.73 [-1.24, -0.24] |
| pooled 2008-24 (unchanged before 2014) | 4,415 | 178.39 | 178.86 | -0.47 [-0.81, -0.15] |
| 2025-26, sanity only | 496 | 155.52 | 156.26 | -0.74 [-2.73, +1.21] |
| starter-change games, choose 2014-18 | 249 | 186.54 | 186.52 | +0.01 [-0.82, +0.88] |
| starter-change games, confirm 2019-24 | 376 | 166.15 | 168.51 | -2.35 [-4.80, -0.31] |
| starter-change games, pooled 2014-24 | 625 | 174.27 | 175.68 | -1.41 [-2.93, -0.19] |

The gain is in the error, not in picking winners (66.2% against 66.1%).

How firm this is: the choose period has only five seasons and its own interval includes zero. By season the difference is
+0.16, -0.09, -0.16, -0.52, -0.89 (2014-18) and +1.18, -1.50, -0.68, -1.11, -1.26, -2.94 (2019-24), so 2024 helps most
and 2019 was worse.

The table uses final injury reports. With only snap counts, which is what the page has until a week's report is out,
the same weights give -0.33 [-0.74, +0.07] on 2014-24 (choose +0.02, confirm -0.61): no worse than leaving the part
out, but no proven gain until the report arrives. This was a check on the shipped version, not a choice between ideas.

**Which week the page uses.** Each team is scored for its own next unplayed game. The first version used the following week for
all 32 teams as soon as one game of a week was finished, so from Thursday night the teams yet to play lost their injury report.
Replaying weeks 2-15 of 2026 after the first game, the part was off by 0.36 to 0.68 points on average for those teams (1.88 at
most); it now equals the tested value for every one. The accuracy numbers did not change, since the test always used each game's own week.

**Bug fix: a starter with no history.** On the live page he got the running average of the quarterback he replaces; the
backtest always gave him backup level. In week 15 of 2026 this overrated Pittsburgh (Will Howard starting): the
quarterback part goes from -0.4 to -2.1. No accuracy claim: past predictions already used the right value.

## Tried and not shipped

**Better quarterback estimate.** EPA per play on dropbacks and runs, adjusted for defenses, memory counted in plays,
half the evidence kept between seasons, pulled toward backup level that rises with experience. 51 settings were
compared on how well they predict a starter's next game in 2008-18. Share of variance explained: 0.109 for the final
version against 0.101 for the live formula; for quarterbacks with under half of the team's recent plays 0.053 against 0.042.

- Helped there: carrying half between seasons, counting runs, adjusting for the defense.
- Made no real difference: completion percentage over expected (+0.0003), capping single plays, dropping garbage time.
- Bias by age: none (15+ years since first start: -0.001 +- 0.050). Back after 4-12 games out: -0.005 +- 0.041.
- A first start after week 1 came in 0.072 +- 0.061 EPA per play below the estimate, on 86 starts. Too few to tune on.
- Draft position was not tested: the cache has no draft data for past seasons.

**Double counting.** The offense buckets already contain the quarterbacks who produced them, so in theory the right term
is the starter minus those quarterbacks, weighted the same way. Eight ways of entering the value were compared
(2008-18 difference, all games / starter-change games):

| Version | All | Starter changes |
|---|---|---|
| New estimate, level | -0.21 | -1.32 |
| Level and window average as two terms | -0.37 | -2.01 |
| Starter minus window average | -0.59 | -3.74 |
| Starter minus window average, shrunk like the buckets | -0.70 | -3.25 |
| Level and shrunk difference | -0.72 | -3.31 |
| Live value and new level | -0.67 | -2.16 |
| Live value and shrunk difference | -0.98 [-1.83, -0.18] | -3.55 |

The eighth was the live value itself, as a check (0.00). Neither version taken to 2019-24 held up:

| Version | choose 2008-18 | confirm 2019-24 | pooled 2008-24 | starter changes, confirm |
|---|---|---|---|---|
| Shrunk difference | -0.69 [-1.74, +0.29] | +0.82 [-0.75, +2.38] | -0.15 [-1.02, +0.70] | +3.35 [-0.40, +7.42] |
| Live value and shrunk difference | -0.98 [-1.83, -0.18] | -0.01 [-1.05, +1.03] | -0.63 [-1.29, +0.03] | +1.46 [-1.45, +4.49] |

The second was looked at only after the first had failed, so it needed a clear result and did not give one. The double
count is real on paper, but removing it does not measurably improve predictions, so the quarterback part is unchanged.

**Other personnel ideas**, 2014-18 for snaps and 2008-18 for coaches, added to the rating with the new quarterback value:

| Idea | Difference |
|---|---|
| Missing regulars, offense and defense weighted separately | -0.04 [-0.56, +0.46] |
| Missing regulars, nine position weights | +2.39 [+0.44, +4.49] |
| Share of last season's snaps not back | +0.50 [-0.66, +1.95] |
| The same, scaled by the team's rating | +0.10 [-0.14, +0.37] |
| Both of those | +0.51 [-0.65, +1.96] |
| Snaps not back, offense and defense apart | +1.03 [-0.14, +2.39] |
| New head coach, fading with last season | +0.02 [-0.07, +0.12] |
| New head coach, first 10 weeks | +0.03 [-0.14, +0.20] |
| New head coach, scaled by the team's rating | +0.16 [-0.03, +0.38] |
| Head coach changed during the season | +0.10 [-0.12, +0.33] |
| Three coach terms together | +0.30 [-0.01, +0.63] |

Snaps not back is zero in week 1, because the cache has no opening-day rosters for past seasons.

The confirm years were looked at five times: the two quarterback versions, missing regulars on top of the first of them
(-1.13 [-2.04, -0.27]), missing regulars on the live rating (shipped), and the second quarterback version on top of that (-0.00).
The plan allowed one look per final candidate, so the confirm intervals are somewhat flattering. The snap-counts-only check above is a sixth look.

## Live cases, week 15 of 2026

- Starter who changed teams (Daniel Jones, Atlanta): his value follows him by player id.
- Rookie or first-time starter: backup level until he has led his team in plays.
- Back from injury: the depth chart decides who starts, and his value is kept while he is out.
- Resting in week 18: the rating uses whoever the depth chart names as starter (not checked against a real week 18). During week 18 the Injuries part counts for teams yet to play and is zero for those who have finished, so resting regulars does not lower the final rating.
- Early in the week, before the injury report, a regular who missed the last game counts as 90% likely to sit.
- Injury report or snap counts unreadable: the Injuries column is blank and the page's status line says so.

## Sources

- ELWAY method (starter against the team's rolling quarterback average, missing players worth about 0.5-1 point, new coaches): https://www.natesilver.net/p/how-our-elway-forecasts-work-methodology
- nfeloqb (draft-based start, regression toward career average): https://github.com/greerreNFL/nfeloqb
- Completion percentage over expected is only partly stable: https://sumersports.com/the-zone/cutting-through-noise-to-increase-cpoe-stability/
- Experience and quarterback play: https://www.sportsinfosolutions.com/?p=1247
