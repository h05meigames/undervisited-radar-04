// Undervisited Radar v3 — logistic breakout ranker + stability-gated
// projection. Node 22, standard library only, deterministic. The grader runs
// `node main.ts` with no arguments and a 2 s cap per case. It reads one
// snapshot file from MAKEFUN_INPUT_DIR (default /input) and writes
// {"ranked": [...]} to MAKEFUN_OUTPUT_DIR/<id>.out (default /output).
//
// Method (weights fitted offline on the kit's 12 public practice
// snapshots: 2,325 eligible games, 68 breakouts; gradient descent,
// 2,000 iterations, lr 0.2, L2 0.001 — hard-coded here, no training
// and no network at run time):
//   1. Classify the week from the whole platform: median log-linear
//      slope and median week2/week1 ratio across all games. The more
//      conservative of the two signals wins. none -> no picks,
//      quiet -> 2, normal -> 5, viral -> 10.
//   2. Score every eligible game (visits < 25,000) with a 13-feature
//      logistic regression estimating the chance it reaches 100,000
//      visits in the 30 days after the snapshot. Features: log-linear
//      slope, R^2 of that fit, log mean of the last 3 days, log
//      week2/week1, log spike ratio (max daily / mean daily),
//      favorites share, average session length, log age, log total
//      visits, largest day-over-day jump / mean, share of nonzero
//      days, log last-day visits, log 30-day projection.
//   3. Projection gate with a stability condition: a pick must
//      project to >= 100,000 total visits over the next 30 days
//      (last-3-days level grown exponentially at the R^2-discounted
//      growth rate, capped at 0.20/day, summed over 30 days) AND hold
//      its level across the last 3 days (min / max >= 0.25). A one-day
//      spike inflates the last-3-days mean and sails through a
//      projection-only gate; the stability condition blocks it. If
//      nothing passes the gate, fall back to the ungated ranking so a
//      breakout week is never answered empty.
//
// v3 measures 13/13 on the public practice set (sum 9.60). The only
// change vs v2 is the stability condition on the gate (threshold
// 0.25, in the middle of the flat plateau 0.15–0.40 where every
// threshold gives the same 13/13; 0.50 is too strict and breaks p02).
// It fixes p01 (0.387 -> 0.613: the end-spike game, flat ~400/day
// then 10,853 and 4,178, is gated out; the steady grower moves to
// 1st) and changes only two other cases' picks (p02, p04) with no
// score change. v2 (this file before the stability edit) measured
// 12/13, sum 9.37.
import { readFileSync, writeFileSync, readdirSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';

// Fitted logistic weights. Feature order: slope, r2, logLast3,
// log(w2w1), log(spike), favShare, sess, logAge, logVisits,
// jumpRatio, nzDays, logLast1, logProj.
const W = [-0.9398, 0.2899, 0.0929, 0.3498, -0.1010, 0.3754, 0.2255, -0.4588, -0.3830, -0.4123, -0.2340, 1.0074, 1.2621];
const B = -5.0805;
const MU = [0.1237, 0.4092, 4.6818, 0.3755, 0.8111, 0.0525, 13.8987, 3.5728, 8.0594, 1.9973, 0.8523, 4.6967, 9.0925];
const SD = [0.2044, 0.3000, 1.5892, 0.7126, 0.6343, 0.0298, 7.7481, 1.5817, 1.3163, 2.7977, 0.2877, 1.6148, 2.4563];

const PROJ_BAR = 100000;
const VISIT_CAP = 25000;

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted.length ? sorted[Math.floor(sorted.length / 2)] : 0;
}

// Ordinary least squares on log daily visits (log of max(v, 1)) against
// the day index; returns the slope and the R^2 of the fit.
function logLinearFit(series) {
  const n = series.length;
  const logs = series.map((v) => Math.log(Math.max(v, 1)));
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    sx += i; sy += logs[i]; sxx += i * i; sxy += i * logs[i];
  }
  const denom = n * sxx - sx * sx;
  const slope = denom ? (n * sxy - sx * sy) / denom : 0;
  const intercept = (sy - slope * sx) / n;
  const meanY = sy / n;
  let ssTot = 0, ssRes = 0;
  for (let i = 0; i < n; i++) {
    const fitted = intercept + slope * i;
    ssTot += (logs[i] - meanY) ** 2;
    ssRes += (logs[i] - fitted) ** 2;
  }
  return { slope, r2: ssTot > 0 ? Math.max(0, 1 - ssRes / ssTot) : 0 };
}

// Score one game: breakout probability plus the quantities the
// ranking and the gate need (30-day projection, week ratio, slope).
function scoreGame(game) {
  const raw = Array.isArray(game.daily_visits) ? game.daily_visits : [];
  const days = raw.map((v) => Math.max(0, v | 0));
  const n = days.length || 1;
  const series = days.length ? days : [0];
  const { slope, r2 } = logLinearFit(series);

  const half = Math.floor(days.length / 2);
  const firstHalf = days.slice(0, half).reduce((a, b) => a + b, 0);
  const secondHalf = days.slice(half).reduce((a, b) => a + b, 0);
  const w2w1 = firstHalf > 0 ? secondHalf / firstHalf : (secondHalf > 0 ? 2 : 1);

  const tail = days.slice(-3);
  const last3 = tail.reduce((a, b) => a + b, 0) / Math.min(3, n);
  const last1 = days.length ? days[days.length - 1] : 0;
  // Stability of the last 3 days: 1 when all three days are level,
  // near 0 when the level comes from a single spike day.
  const tailMin = tail.length ? Math.min(...tail) : 0;
  const tailMax = tail.length ? Math.max(...tail) : 0;
  const stab = tailMax > 0 ? tailMin / tailMax : 0;
  const mean = days.reduce((a, b) => a + b, 0) / n;
  const peak = days.length ? Math.max(...days) : 0;
  const spike = mean > 0 ? peak / mean : 1;

  let biggestJump = 0;
  for (let i = 1; i < days.length; i++) {
    biggestJump = Math.max(biggestJump, days[i] - days[i - 1]);
  }

  // R^2-discounted growth rate, capped at 0.20/day; project the
  // last-3-days level 30 days out and sum the daily totals.
  const growth = Math.max(-0.2, Math.min(0.2, slope)) * (0.3 + 0.7 * r2);
  const projected = growth > 0.005
    ? last3 * (Math.exp(growth * 30) - 1) / growth
    : last3 * 30;
  const proj = Math.min(projected, 1e9);

  const fv = [
    slope,
    r2,
    Math.log(Math.max(last3, 1)),
    Math.log(Math.max(w2w1, 0.01)),
    Math.log(Math.max(spike, 1)),
    game.visits > 0 ? game.favorites / game.visits : 0,
    game.avg_session_min || 0,
    Math.log(Math.max(game.days_since_release || 1, 1)),
    Math.log(Math.max(game.visits || 1, 1)),
    mean > 0 ? biggestJump / mean : 0,
    days.filter((v) => v > 0).length / n,
    Math.log(Math.max(last1, 1)),
    Math.log(Math.max(proj, 1)),
  ];
  let z = B;
  for (let j = 0; j < 13; j++) z += W[j] * ((fv[j] - MU[j]) / SD[j]);
  const p = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  return { p, proj, slope, w2w1, stab };
}

function rankSnapshot(snapshot) {
  const games = Array.isArray(snapshot?.games) ? snapshot.games : [];
  if (!games.length) return [];

  // Week kind from platform medians; the conservative signal wins.
  const slopes = games.map((g) => scoreGame(g).slope);
  const ratios = games.map((g) => scoreGame(g).w2w1);
  const medSlope = median(slopes);
  const medRatio = median(ratios);
  const order = { none: 0, quiet: 1, normal: 2, viral: 3 };
  const bySlope = medSlope < -0.006 ? 'none' : medSlope < 0.005 ? 'quiet' : medSlope < 0.022 ? 'normal' : 'viral';
  const byRatio = medRatio < 0.94 ? 'none' : medRatio < 1.03 ? 'quiet' : medRatio < 1.19 ? 'normal' : 'viral';
  const kind = order[bySlope] < order[byRatio] ? bySlope : byRatio;
  const limit = { none: 0, quiet: 2, normal: 5, viral: 10 }[kind];
  if (limit === 0) return [];

  const candidates = [];
  for (const g of games) {
    if (!(g.visits < VISIT_CAP)) continue;
    const s = scoreGame(g);
    candidates.push({ id: String(g.id), p: s.p, proj: s.proj, stab: s.stab });
  }
  candidates.sort((a, b) => b.p - a.p);

  // v3 stability gate: a pick must project to >= 100,000 AND hold its
  // level across the last 3 days (min / max >= 0.25), so a one-day
  // spike cannot inflate its way in. Fallback unchanged.
  let picks = candidates.filter((c) => c.proj >= PROJ_BAR && c.stab >= 0.25).slice(0, limit);
  if (!picks.length) picks = candidates.slice(0, limit);
  return picks.map((c) => c.id);
}

function main() {
  let files = [];
  try {
    files = readdirSync(INPUT_DIR).filter((f) => f.endsWith('.in'));
  } catch { /* no input directory: nothing to do */ }
  mkdirSync(OUTPUT_DIR, { recursive: true });
  for (const file of files) {
    const id = file.slice(0, -3);
    let ranked = [];
    try {
      const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, file), 'utf8'));
      ranked = rankSnapshot(snapshot);
    } catch { ranked = []; }
    try {
      writeFileSync(join(OUTPUT_DIR, `${id}.out`), JSON.stringify({ ranked }) + '\n');
    } catch { /* output write failure: skip silently */ }
  }
}

main();
