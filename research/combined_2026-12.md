# Combined result, December 2026

The write-ups `structure_2026-12.md`, `personnel_2026-12.md`, `picks_2026-12.md` and `page_2026-12.md` each tested one change on its
own. These are the numbers with all of them together, after a refit. Where a number differs, this file describes the live site.

Error is mean squared error of the margin. Each season is predicted by weights fitted on earlier seasons. Negative is
better, and brackets are 95% intervals over whole weeks.

## Power rating against the one live until 23 December 2026

| Games | n | New | Before | Difference |
|---|---|---|---|---|
| 2008-24 | 4,415 | 178.56 | 178.86 | -0.30 [-1.05, +0.52] |
| choose, 2008-18 | 2,816 | 184.81 | 185.09 | -0.28 [-1.29, +0.71] |
| confirm, 2019-24 | 1,599 | 167.54 | 167.89 | -0.34 [-1.64, +0.96] |
| 2025-26, sanity only | 496 | 155.44 | 156.26 | -0.82 [-2.80, +1.04] |

**The rating as a whole is not proven more accurate.** Both periods lean the right way and both intervals include zero. Winners:
65.6% against 66.0%. What changed for certain is validity: the sign bug is gone, every weight points the right way, and
offense and defense are told apart (correlation of the two parts 0.13, was 0.69).

The Injuries part is a proven gain on top of the new inputs: -0.71 [-1.27, -0.15] on 2014-24, confirm years -1.02 [-2.00, -0.11].
Before a week's injury report is out (snap counts only), the rating is level with the old one: -0.11 [-1.02, +0.81].

Rating error (`rating_sd`) runs from 3.75 points before week 1 to 3.21 at the end. Set on 2008-18, its 80% range held 81% to 84% of teams
in 2019-24 and its 95% range 94% to 96%.

## Players cleared to play

A regular who missed the last game but practised in full and has no game status was counted as 90% likely to sit. He sat 10% of the time in
2013-18 and 8.5% in 2019-26, so he now counts as 10%. This is a correction, not an accuracy gain: rating error +0.06 [-0.03, +0.16].
The weights for both the rating and the picks were refitted with it.

## Game picks

| Games | n | New | Old 34 inputs | Difference |
|---|---|---|---|---|
| choose, 2016-18 | 768 | 165.76 | 172.02 | -6.26 [-10.51, -1.99] |
| confirm, 2019-24 | 1,599 | 167.98 | 168.94 | -0.96 [-4.07, +2.08] |
| pooled, 2016-24 | 2,367 | 167.26 | 169.94 | -2.68 [-5.17, -0.20] |
| 2025-26, sanity only | 496 | 154.36 | 155.80 | -1.44 [-5.40, +2.31] |

The confirm years alone do not prove it. The picks use the rating without its Injuries part and add missing starters with their own weight,
so nobody is counted twice. The closing line is still better: 163.73 on 2019-24. SAM + market is not proven better than the line:
-0.44 [-0.93, +0.04] on 2010-24.
