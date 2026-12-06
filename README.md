# Undervisited Radar: Rank the Next Roblox Breakout

[![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/h05meigames/undervisited-radar-04/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/h05meigames/undervisited-radar-04/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [Undervisited Radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500, 15 paid places, free entry). The program ranks the under-25,000-visit Roblox games most likely to pass 100,000 visits within the 30 days after a snapshot.

Referral: https://make.fun/r/0ene8b3q

## How it works

`main.ts` (Node 22, stdlib only, deterministic) reads one snapshot from `MAKEFUN_INPUT_DIR` (default `/input`) and writes `{"ranked": [...]}` to `MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output`). The grader runs `node main.ts` with no arguments, 2 s per case.

1. **Week kind from the platform**: the median log-linear slope and median week2/week1 ratio over all games classify the week (none / quiet / normal / viral; the more conservative signal wins). A no-breakout week returns an empty list; list length is 0 / 2 / 5 / 10 by kind.
2. **Breakout probability**: a 13-feature logistic regression per game (slope, R², last-3-days level, week2/week1, spike ratio, favorites share, session length, age, total visits, largest daily jump, nonzero-day share, last-day level, log 30-day projection). Weights were fitted offline on the kit's 12 public practice snapshots (2,325 eligible games, 68 breakouts; gradient descent, 2,000 iterations, L2 0.001) and are hard-coded — no training or network at run time.
3. **Projection gate with a stability condition**: a pick must project to ≥ 100,000 total visits (last-3-days level grown exponentially for 30 days at the R²-discounted growth rate, capped at 0.20/day, summed over the 30 days) AND hold its level across the last 3 days (min / max ≥ 0.25). A one-day spike inflates the last-3-days mean and sails through a projection-only gate; the stability condition blocks it. If nothing passes the gate, the ungated ranking is used so a breakout week is never answered empty.

## Local results (kit's official checker, one case per run)

| case | score | bar | result |
|---|---|---|---|
| ex1 | 1.000 | 1 | pass |
| p01 (quiet) | 0.613 | 0.4 | pass |
| p02 (quiet) | 0.613 | 0.4 | pass |
| p03 (quiet) | 0.469 | 0.4 | pass |
| p04 (normal) | 0.655 | 0.4 | pass |
| p05 (normal) | 0.553 | 0.4 | pass |
| p06 (normal) | 0.637 | 0.4 | pass |
| p07 (viral) | 0.559 | 0.4 | pass |
| p08 (viral) | 0.934 | 0.4 | pass |
| p09 (viral) | 0.565 | 0.4 | pass |
| p10 (none) | 1.000 | 0.4 | pass |
| p11 (none) | 1.000 | 0.4 | pass |
| p12 (none) | 1.000 | 0.4 | pass |
| **Total** | **sum 9.60** | | **13/13** |

- v1 (projection-only ranking) measured 6/13, sum 5.53 — pure projection promotes one-day spikes and new launches and fails every quiet week. v2 (logistic model + projection gate) measured 12/13, sum 9.37 — its only miss was p01 (0.387), where an end-spike game (flat ~400/day, then 10,853 and 4,178) took the 1st pick through the inflated last-3-days mean. v3 adds the stability condition to the gate and fixes p01 (0.613) with no other case changing score. The threshold 0.25 sits in the middle of the flat plateau 0.15–0.40 where every threshold gives the same 13/13; 0.50 is too strict and breaks p02.
- Known trade-off: 9 of the 68 practice breakouts have a zero day in their last 3 (stability 0) and are gated out — all very young launches — but none of them was picked by v2 either, so no case regresses.
- Variants tried and rejected: stability as a 14th logistic feature (13/13, sum 9.31 — p08 drops); winsorized slope and week2/week1 (10/13, sum 7.46); refit with stability feature + gate (13/13, sum 9.54).
- Leave-one-case-out with the v2 recipe: 11/12 pass, sum 8.31 — not memorised.
- Deterministic: two runs of p07 are byte-identical. Runtime ~130–280 ms per case (cap 2 s).
- Synthetic checks: quiet week with two genuine growers → both picked; viral week → stable grower picked, one-day spike game not picked; declining week → empty list. Edge cases (empty games, corrupt JSON, empty file) → `{"ranked":[]}`, exit 0. No pick in any of the 13 cases has ≥ 25,000 visits.

## License

MIT
