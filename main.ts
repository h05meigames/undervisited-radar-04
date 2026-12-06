// Undervisited Radar v2 base — logistic breakout model + projection gate.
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
//     discounted growth rate, capped at 0.20/day, summed over the 30 days).
//     If nothing passes the gate, fall back to the ungated ranking so a
//     breakout week is never answered empty.
//
// Revision history (measured with the kit's official checker, one case/run):
//  v1 (projection-only ranking): 6/13 pass, sum 5.53. Real weakness: pure
//  projection promotes one-day spikes and new launches and fails every
//  quiet week.
//  v2 (this file): 12/13 pass, sum 9.37 on the public examples (p01 0.387,
//  just under the 0.4 bar; all other cases pass). Leave-one-case-out with
//  the same recipe: 11/12 pass, sum 8.31 — not memorised.
//  The single p01 miss: its two breakouts are a 3-day-old launch (rank 13)
//  and a steady grower (rank 6 by probability, picked 2nd after gating).
//  The wrong 1st pick is an end-spike game: flat ~400/day for 12 days,
//  then 10,853 and 4,178 in the last two days. Its last-3-days mean is
//  inflated by the spike, so it sails through the projection gate while
//  the genuine launch does not rank high enough. v3 (next commit) closes
//  that hole with a last-3-days stability condition on the gate.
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
  const last3 = d.slice(-3).reduce((a, b) => a + b, 0) / Math.min(3, n);
  const last1 = d.length ? d[d.length - 1] : 0;
  const mean = d.reduce((a, b) => a + b, 0) / n;
  const maxd = d.length ? Math.max(...d) : 0;
  const spike = mean > 0 ? maxd / mean : 1;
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
  return { p, proj, slope, w2w1 };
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
          cands.push({ id: String(g.id), p: f.p, proj: f.proj });
        }
        cands.sort((a, b) => b.p - a.p);
        let picks = cands.filter((c) => c.proj >= 100000).slice(0, L);
        if (!picks.length) picks = cands.slice(0, L);
        ranked = picks.map((c) => c.id);
      }
    } catch { ranked = []; }
    try { writeFileSync(join(OUT_DIR, `${id}.out`), JSON.stringify({ ranked }) + '\n'); } catch { /* ignore */ }
  }
}
main();
