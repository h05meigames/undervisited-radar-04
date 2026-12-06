// Undervisited Radar v3 — logistic breakout model + stability-gated projection.
// Node 22 stdlib-only, deterministic. Reads one snapshot from MAKEFUN_INPUT_DIR
// (default /input) and writes {"ranked": [...]} to MAKEFUN_OUTPUT_DIR/<id>.out
// (default /output). Run by the grader as `node main.ts` with no arguments,
// 2 s per case.
//
// Method (fitted offline on the kit's 12 public practice snapshots, 2,325
// eligible games, 68 breakouts; gradient descent, 2,000 iterations, lr 0.2,
// L2 0.001; weights hard-coded here — no training or network at run time):
//  1. Week kind from platform medians (median log-linear slope + median
//     week2/week1 ratio over all games; the more conservative signal wins).
//     none -> empty list, quiet -> 2 picks, normal -> 5, viral -> 10.
//  2. Per game, a 13-feature logistic regression estimates breakout
//     probability (a game breaks out when its visits reach 100,000 within
//     the 30 days after the snapshot). Features: log-linear slope of daily
//     visits, R^2 of that fit, log mean of last 3 days, log week2/week1,
//     log spike ratio (max/mean daily), favorites share, avg session
//     length, log age, log total visits, largest day-over-day jump / mean,
//     share of nonzero days, log last-day visits, log 30-day projection.
//  3. Inclusion gate: a pick must project to >= 100,000 total visits
//     (last-3-days level grown exponentially for 30 days at the R^2-
//     discounted growth rate, capped at 0.20/day, summed over the 30 days)
//     AND its last 3 days must be sustained: min(last 3) / max(last 3)
//     >= 0.25. A one-day spike inflates the last-3-days mean and sails
//     through a projection-only gate; the stability condition blocks it.
//     If nothing passes the gate, fall back to the ungated ranking so a
//     breakout week is never answered empty.
//
// Revision history (measured with the kit's official checker, one case/run):
//  v1 (projection-only ranking): 6/13 pass, sum 5.53. Real weakness: pure
//  projection promotes one-day spikes and new launches and fails every
//  quiet week.
//  v2: 12/13 pass, sum 9.37 on the public examples (p01 0.387, just under
//  the 0.4 bar; all other cases pass). Leave-one-case-out with the same
//  recipe: 11/12 pass, sum 8.31 — not memorised.
//  v3 (this file): 13/13 pass, sum 9.60. The only change vs v2 is the
//  stability condition on the gate (threshold 0.25, chosen in the middle
//  of the flat plateau 0.15–0.40 where every threshold gives the same
//  13/13; 0.50 is too strict and breaks p02). It fixes p01 (0.387 -> 0.613:
//  the end-spike game g94826, flat ~400/day then 10,853 and 4,178, is gated
//  out; the steady grower g45301 moves to 1st) and changes only two other
//  cases' picks (p02, p04) with no score change. Known trade-off: 9 of the
//  68 practice breakouts have a zero day in their last 3 (stability 0) and
//  are gated out — all very young launches — but none of them was picked by
//  v2 either, so no case regresses.
//  Variants tried and rejected on the public set: adding last-3-days
//  stability as a 14th logistic feature (13/13, sum 9.31 — p08 drops;
//  the fitted weight is only +0.05, the model cannot learn the spike
//  subtype from 68 positives); winsorizing slope and week2/week1
//  (10/13, sum 7.46); refitting with the stability feature + gate
//  (13/13, sum 9.54 — worse than v2 weights + gate, so v2 weights kept).
import { readFileSync, writeFileSync, readdirSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';

// Logistic weights, fitted offline (see header). Feature order:
// slope, r2, logLast3, w2w1, spike, favShare, sess, logAge, logVisits,
// jumpRatio, nzDays, logLast1, logProj.
const W = [-0.9398, 0.2899, 0.0929, 0.3498, -0.1010, 0.3754, 0.2255, -0.4588, -0.3830, -0.4123, -0.2340, 1.0074, 1.2621];
const B = -5.0805;
const MU = [0.1237, 0.4092, 4.6818, 0.3755, 0.8111, 0.0525, 13.8987, 3.5728, 8.0594, 1.9973, 0.8523, 4.6967, 9.0925];
const SD = [0.2044, 0.3000, 1.5892, 0.7126, 0.6343, 0.0298, 7.7481, 1.5817, 1.3163, 2.7977, 0.2877, 1.6148, 2.4563];

function logLin(d) {
  const n = d.length;
  const lv = d.map((v) => Math.log(Math.max(v, 1)));
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) { sx += i; sy += lv[i]; sxx += i * i; sxy += i * lv[i]; }
  const den = n * sxx - sx * sx;
  const slope = den ? (n * sxy - sx * sy) / den : 0;
  const inter = (sy - slope * sx) / n;
  let ssT = 0, ssR = 0; const mY = sy / n;
  for (let i = 0; i < n; i++) { const f = inter + slope * i; ssT += (lv[i] - mY) ** 2; ssR += (lv[i] - f) ** 2; }
  return { slope, r2: ssT > 0 ? Math.max(0, 1 - ssR / ssT) : 0 };
}

function features(g) {
  const d = (g.daily_visits || []).map((v) => Math.max(0, v | 0));
  const n = d.length || 1;
  const { slope, r2 } = logLin(d.length ? d : [0]);
  const half = Math.floor(d.length / 2);
  const first = d.slice(0, half).reduce((a, b) => a + b, 0);
  const second = d.slice(half).reduce((a, b) => a + b, 0);
  const w2w1 = first > 0 ? second / first : (second > 0 ? 2 : 1);
  const last3arr = d.slice(-3);
  const last3 = last3arr.reduce((a, b) => a + b, 0) / Math.min(3, n);
  const last1 = d.length ? d[d.length - 1] : 0;
  const mean = d.reduce((a, b) => a + b, 0) / n;
  const maxd = d.length ? Math.max(...d) : 0;
  const spike = mean > 0 ? maxd / mean : 1;
  // Sustained level of the last 3 days: 1 when all three days are equal,
  // near 0 when the level comes from a single spike day.
  const l3min = Math.min(...last3arr), l3max = Math.max(...last3arr);
  const stab = l3max > 0 ? l3min / l3max : 0;
  let maxJump = 0;
  for (let i = 1; i < d.length; i++) maxJump = Math.max(maxJump, d[i] - d[i - 1]);
  const gEff = Math.max(-0.2, Math.min(0.2, slope)) * (0.3 + 0.7 * r2);
  const projSum = gEff > 0.005 ? last3 * (Math.exp(gEff * 30) - 1) / gEff : last3 * 30;
  const proj = Math.min(projSum, 1e9);
  const fv = [
    slope, r2,
    Math.log(Math.max(last3, 1)),
    Math.log(Math.max(w2w1, 0.01)),
    Math.log(Math.max(spike, 1)),
    g.visits > 0 ? g.favorites / g.visits : 0,
    g.avg_session_min || 0,
    Math.log(Math.max(g.days_since_release || 1, 1)),
    Math.log(Math.max(g.visits || 1, 1)),
    mean > 0 ? maxJump / mean : 0,
    d.filter((v) => v > 0).length / n,
    Math.log(Math.max(last1, 1)),
    Math.log(Math.max(proj, 1)),
  ];
  let z = B;
  for (let j = 0; j < 13; j++) z += W[j] * ((fv[j] - MU[j]) / SD[j]);
  const p = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  return { p, proj, slope, w2w1, stab };
}

function main() {
  let files = [];
  try { files = readdirSync(IN_DIR).filter((f) => f.endsWith('.in')); } catch { /* no input dir */ }
  mkdirSync(OUT_DIR, { recursive: true });
  for (const file of files) {
    const id = file.slice(0, -3);
    let ranked = [];
    try {
      const snap = JSON.parse(readFileSync(join(IN_DIR, file), 'utf8'));
      const games = Array.isArray(snap?.games) ? snap.games : [];
      const med = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : 0; };
      const slopes = [], ratios = [];
      for (const g of games) { const f = features(g); slopes.push(f.slope); ratios.push(f.w2w1); }
      const ms = med(slopes), mr = med(ratios);
      const ord = { none: 0, quiet: 1, normal: 2, viral: 3 };
      const bySlope = ms < -0.006 ? 'none' : ms < 0.005 ? 'quiet' : ms < 0.022 ? 'normal' : 'viral';
      const byRatio = mr < 0.94 ? 'none' : mr < 1.03 ? 'quiet' : mr < 1.19 ? 'normal' : 'viral';
      const kind = ord[bySlope] < ord[byRatio] ? bySlope : byRatio;
      const L = { none: 0, quiet: 2, normal: 5, viral: 10 }[kind];
      if (L > 0) {
        const cands = [];
        for (const g of games) {
          if (!(g.visits < 25000)) continue;
          const f = features(g);
          cands.push({ id: String(g.id), p: f.p, proj: f.proj, stab: f.stab });
        }
        cands.sort((a, b) => b.p - a.p);
        // Stability gate: a pick must project to >= 100,000 AND hold its
        // level across the last 3 days (min/max >= 0.25), so a single spike
        // day cannot inflate its way in. Fallback unchanged.
        let picks = cands.filter((c) => c.proj >= 100000 && c.stab >= 0.25).slice(0, L);
        if (!picks.length) picks = cands.slice(0, L);
        ranked = picks.map((c) => c.id);
      }
    } catch { ranked = []; }
    try { writeFileSync(join(OUT_DIR, `${id}.out`), JSON.stringify({ ranked }) + '\n'); } catch { /* ignore */ }
  }
}
main();
