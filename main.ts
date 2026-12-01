// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty.
// Written from scratch: an exact line solver (forward/backward placement DP over each
// line's clue), iterated to a fixed point, plus probing and depth-first search with
// backtracking for the puzzles line solving alone cannot finish.
//
// Usage (as the grader runs it): node /bot/main.ts
//   Reads /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR), writes
//   /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR).
// Deterministic: no clock, no randomness, no environment-dependent order. The search
// budget is counted in line solves (work), never in wall time, so two executions write
// the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets per puzzle, in line solves, by size (see solvePuzzle). Calibrated
// so the whole set of 10 stays far inside the 60 s wall even on a slower machine.

// ---------------------------------------------------------------------------
// Line solver
// ---------------------------------------------------------------------------
// solveLine(line, clue, out, ws): line is an Int8Array of UNKNOWN/FILLED/EMPTY of
// length L, clue an array of block lengths. Writes into out the cells every placement
// consistent with the clue and the known cells agrees on (UNKNOWN where placements
// disagree). Returns false when no placement fits (contradiction).
//
// Method: fwd[j][i] = the first j blocks fit in cells [0, i); bwd[j][i] = blocks
// j..k-1 fit in cells [i, L). A cell may be empty when some split of the blocks around
// it is feasible on both sides; a cell may be filled when some block covering it can
// be placed with feasible blocks on both sides.
class LineWorkspace {
  constructor(maxL, maxK) {
    this.L = maxL;
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.cnt = new Int32Array((maxK + 1) * (maxL + 1));
    this.emptyPref = new Int32Array(maxL + 1);
    this.fillPref = new Int32Array(maxL + 1);
    this.fillMark = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.totF = new Float64Array((maxK + 1) * (maxL + 1));
    this.sufF = new Float64Array((maxK + 1) * (maxL + 1));
    this.diffF = new Float64Array(maxL + 1);
  }

  // Fill probabilities of each cell of `line` under a uniform distribution over
  // the line's placements consistent with `clue` and the known cells (counting
  // DP: tot = placements of a prefix, suf = placements of a suffix, combined
  // through a difference array over the blocks covering each cell). Writes into
  // out (Float64Array, length L) and returns the placement count (0 = infeasible).
  lineMarginals(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const { totF, sufF, diffF, emptyPref, fillPref } = this;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      fillPref[i + 1] = fillPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
    const noFilled = (a, b) => fillPref[b] - fillPref[a] === 0;
    // tot[j][i]: first j blocks in [0, i).
    for (let i = 0; i <= L; i++) totF[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const row = j * W;
      const prev = (j - 1) * W;
      totF[row] = 0;
      for (let i = 1; i <= L; i++) {
        let n = 0;
        if (line[i - 1] !== FILLED) n += totF[row + i - 1];
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) n += totF[s];
          else if (s >= 1 && line[s - 1] !== FILLED) n += totF[prev + s - 1];
        }
        totF[row + i] = n;
      }
    }
    const total = totF[k * W + L];
    if (total === 0) return 0;
    // suf[j][i]: blocks j..k-1 in [i, L), cell i-1 empty (or i == 0).
    for (let i = 0; i <= L; i++) sufF[k * W + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const row = j * W;
      const next = (j + 1) * W;
      sufF[row + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let n = 0;
        if (line[i] !== FILLED) n += sufF[row + i + 1];
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) n += sufF[k * W + e];
          else if (e < L && line[e] !== FILLED) n += sufF[next + e + 1];
        }
        sufF[row + i] = n;
      }
    }
    // Fill counts via a difference array over feasible block placements.
    diffF.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const row = j * W;
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        if (!noEmpty(s, e)) continue;
        let pre;
        if (s === 0) pre = j === 0 ? 1 : 0;
        else pre = line[s - 1] !== FILLED ? totF[row + s - 1] : 0;
        if (pre === 0) continue;
        let suf;
        if (j === k - 1) suf = sufF[k * W + e];
        else suf = e < L && line[e] !== FILLED ? sufF[(j + 1) * W + e + 1] : 0;
        if (suf === 0) continue;
        const contrib = pre * suf;
        diffF[s] += contrib;
        diffF[e] -= contrib;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diffF[c];
      out[c] = run / total;
    }
    return total;
  }

  // Like lineMarginals, but each placement is weighted by the product of
  // exp(logOdds[c]) over its filled cells (logOdds: per-cell log-odds from the
  // perpendicular beliefs). Returns the weighted placement count (0 = infeasible).
  // Weights are normalised per line (max log-odds subtracted) so no overflow.
  weightedMarginals(line, clue, logOdds, out) {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const { totF, sufF, diffF, emptyPref, fillPref } = this;
    let maxLO = -Infinity;
    for (let i = 0; i < L; i++) if (logOdds[i] > maxLO) maxLO = logOdds[i];
    if (!isFinite(maxLO)) maxLO = 0;
    // ew[c]: weight of filling cell c; wPref: prefix sums of (logOdds - maxLO).
    const ew = new Float64Array(L);
    const wPref = new Float64Array(L + 1);
    for (let i = 0; i < L; i++) {
      ew[i] = Math.exp(logOdds[i] - maxLO);
      wPref[i + 1] = wPref[i] + (logOdds[i] - maxLO);
    }
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      fillPref[i + 1] = fillPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
    const noFilled = (a, b) => fillPref[b] - fillPref[a] === 0;
    const blockW = (a, b) => Math.exp(wPref[b] - wPref[a]);
    for (let i = 0; i <= L; i++) totF[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const row = j * W;
      const prev = (j - 1) * W;
      totF[row] = 0;
      for (let i = 1; i <= L; i++) {
        let n = 0;
        if (line[i - 1] !== FILLED) n += totF[row + i - 1];
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          const bw = blockW(s, i);
          if (j === 1) n += bw * totF[s];
          else if (s >= 1 && line[s - 1] !== FILLED) n += bw * totF[prev + s - 1];
        }
        totF[row + i] = n;
      }
    }
    const total = totF[k * W + L];
    if (total === 0) return 0;
    for (let i = 0; i <= L; i++) sufF[k * W + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const row = j * W;
      const next = (j + 1) * W;
      sufF[row + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let n = 0;
        if (line[i] !== FILLED) n += sufF[row + i + 1];
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          const bw = blockW(i, e);
          if (j === k - 1) n += bw * sufF[k * W + e];
          else if (e < L && line[e] !== FILLED) n += bw * sufF[next + e + 1];
        }
        sufF[row + i] = n;
      }
    }
    diffF.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const row = j * W;
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        if (!noEmpty(s, e)) continue;
        let pre;
        if (s === 0) pre = j === 0 ? 1 : 0;
        else pre = line[s - 1] !== FILLED ? totF[row + s - 1] : 0;
        if (pre === 0) continue;
        let suf;
        if (j === k - 1) suf = sufF[k * W + e];
        else suf = e < L && line[e] !== FILLED ? sufF[(j + 1) * W + e + 1] : 0;
        if (suf === 0) continue;
        const contrib = pre * blockW(s, e) * suf;
        diffF[s] += contrib;
        diffF[e] -= contrib;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diffF[c];
      out[c] = run / total;
    }
    return total;
  }

  // Number of placements of `clue` consistent with `line`, capped at cap + 1
  // (so a return of cap + 1 means "more than cap"). Same DP shape as solve().
  countPlacements(line, clue, cap) {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const { cnt, emptyPref, fillPref } = this;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      fillPref[i + 1] = fillPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
    const noFilled = (a, b) => fillPref[b] - fillPref[a] === 0;
    const add = (a, b) => {
      const s = a + b;
      return s > cap ? cap + 1 : s;
    };
    for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const row = j * W;
      const prev = (j - 1) * W;
      cnt[row] = 0;
      for (let i = 1; i <= L; i++) {
        let n = 0;
        if (line[i - 1] !== FILLED) n = add(n, cnt[row + i - 1]);
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) n = add(n, cnt[s]);
          else if (s >= 1 && line[s - 1] !== FILLED) n = add(n, cnt[prev + s - 1]);
        }
        cnt[row + i] = n;
      }
    }
    return cnt[k * W + L];
  }

  // Every placement of `clue` consistent with `line`, up to `limit` of them
  // (a placement is a full Int8Array of FILLED/EMPTY). Start positions are tried
  // in decreasing order of the block's weight (weights: per-cell urgency of being
  // filled), so the first placements found are the most promising. Returns null
  // when the enumeration itself exceeds `stepBudget` steps (line too unconstrained).
  // Enumeration steps are charged to ctx.work.
  enumeratePlacements(line, clue, limit, stepBudget, weights, ctx) {
    const L = line.length;
    const k = clue.length;
    const cur = new Int8Array(L).fill(EMPTY);
    const results = [];
    // wPref[i]: sum of weights[0..i); a block's weight is wPref[e] - wPref[s].
    const wPref = new Float64Array(L + 1);
    for (let i = 0; i < L; i++) wPref[i + 1] = wPref[i] + (weights ? weights[i] : 0);
    // suffixMin[j]: cells the blocks j..k-1 need at minimum (blocks + separators).
    const suffixMin = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
    let steps = 0;
    const rec = (j, pos) => {
      if (results.length >= limit || steps > stepBudget) return;
      steps++;
      if (j === k) {
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
        results.push(cur.slice());
        return;
      }
      const len = clue[j];
      // Feasible starts, best block weight first (ties: leftmost first).
      const starts = [];
      for (let s = pos; s + len + suffixMin[j + 1] <= L; s++) {
        if (steps > stepBudget) return;
        steps++;
        let ok = true;
        for (let i = pos; i < s; i++) {
          if (line[i] === FILLED) {
            ok = false;
            break;
          }
        }
        if (!ok) break; // a filled cell in the gap blocks every later start too
        for (let i = s; i < s + len; i++) {
          if (line[i] === EMPTY) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        // The separator cell after this block (unless it is the last block)
        // must not be a known filled cell: no later block can cover it.
        if (j < k - 1 && line[s + len] === FILLED) continue;
        starts.push(s);
      }
      starts.sort((a, b) => wPref[b + len] - wPref[b] - (wPref[a + len] - wPref[a]) || a - b);
      for (const s of starts) {
        if (results.length >= limit || steps > stepBudget) return;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        rec(j + 1, s + len + 1);
        for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      }
    };
    rec(0, 0);
    ctx.work += steps;
    if (steps > stepBudget) return null;
    return results;
  }

  solve(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const { fwd, bwd, emptyPref, fillPref, fillMark, canEmpty } = this;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      fillPref[i + 1] = fillPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
    const noFilled = (a, b) => fillPref[b] - fillPref[a] === 0;

    // fwd: first j blocks in [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const row = j * W;
      const prev = (j - 1) * W;
      fwd[row] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[row + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
            else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
          }
        }
        fwd[row + i] = ok;
      }
    }
    if (fwd[k * W + L] !== 1) return false;

    // bwd: blocks j..k-1 in [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const row = j * W;
      const next = (j + 1) * W;
      bwd[row + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[row + i + 1] === 1) ok = 1;
        else {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * W + e] === 1 ? 1 : 0;
            else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
          }
        }
        bwd[row + i] = ok;
      }
    }

    // Cells that may be filled: covered by some feasible placement of some block.
    fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const row = j * W;
      const next = (j + 1) * W;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const e = s + len;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[row + s - 1] === 1;
        if (!left) continue;
        const right =
          j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    // Cells that may be empty: some split of the blocks around them is feasible.
    canEmpty.fill(0, 0, L);
    for (let j = 0; j <= k; j++) {
      const row = j * W;
      for (let c = 0; c < L; c++) {
        if (canEmpty[c] === 0 && fwd[row + c] === 1 && bwd[row + c + 1] === 1) canEmpty[c] = 1;
      }
    }

    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const mayFill = run > 0;
      const mayEmpty = line[c] !== FILLED && canEmpty[c] === 1;
      if (!mayFill && !mayEmpty) return false;
      out[c] = mayFill && mayEmpty ? UNKNOWN : mayFill ? FILLED : EMPTY;
    }
    return true;
  }

  // Boolean forward/backward feasibility DP for `line`/`clue`, into ws.fwd/bwd.
  // fwd[j][i]: first j blocks fit in [0, i); bwd[j][i]: blocks j..k-1 fit in [i, L).
  // Returns false when no placement fits at all.
  computeFwdBwd(line, clue) {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const { fwd, bwd, emptyPref, fillPref } = this;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      fillPref[i + 1] = fillPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
    const noFilled = (a, b) => fillPref[b] - fillPref[a] === 0;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const row = j * W;
      const prev = (j - 1) * W;
      fwd[row] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[row + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
            else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
          }
        }
        fwd[row + i] = ok;
      }
    }
    if (fwd[k * W + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const row = j * W;
      const next = (j + 1) * W;
      bwd[row + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[row + i + 1] === 1) ok = 1;
        else {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * W + e] === 1 ? 1 : 0;
            else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
          }
        }
        bwd[row + i] = ok;
      }
    }
    return true;
  }

  // Feasible start positions for block j of `clue` on `line` (after a
  // computeFwdBwd on the same line/clue): starts whose block cells are not
  // known-empty, whose prefix (earlier blocks + separator) and suffix (separator
  // + later blocks) are both feasible.
  feasibleStarts(line, clue, j) {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const { fwd, bwd, emptyPref, fillPref } = this;
    const len = clue[j];
    const out = [];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (emptyPref[e] - emptyPref[s] !== 0) continue;
      let pre;
      if (j === 0) pre = fillPref[s] === 0;
      else pre = s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!pre) continue;
      let suf;
      if (j === k - 1) suf = fillPref[L] - fillPref[e] === 0;
      else suf = e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!suf) continue;
      out.push(s);
    }
    return out;
  }

  // Minimum number of cell flips to make `line` satisfy `clue` (min-plus DP
  // over the blocks: placing a block costs the empty cells inside it, leaving a
  // cell empty costs it if it is filled, separators cost it if filled).
  minFlips(line, clue) {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const { emptyPref, fillPref } = this;
    // Reuse totF as the DP table (Float64Array).
    const dp = this.totF;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      fillPref[i + 1] = fillPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const INF = 1e9;
    // dp[0][i]: flips to leave [0, i) empty = filled cells there.
    for (let i = 0; i <= L; i++) dp[i] = fillPref[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const row = j * W;
      const prev = (j - 1) * W;
      dp[row] = INF;
      for (let i = 1; i <= L; i++) {
        // Cell i-1 empty: flip it if filled.
        let best = dp[row + i - 1] + (line[i - 1] === FILLED ? 1 : 0);
        // Block j-1 ends at i: occupies [s, i), s = i - len.
        const s = i - len;
        if (s >= 0) {
          const blockCost = emptyPref[i] - emptyPref[s];
          let pre;
          if (j === 1) pre = dp[s];
          else pre = s >= 1 ? dp[prev + s - 1] + (line[s - 1] === FILLED ? 1 : 0) : INF;
          if (pre < INF) best = Math.min(best, pre + blockCost);
        }
        dp[row + i] = best;
      }
    }
    return dp[k * W + L];
  }
}

// ---------------------------------------------------------------------------
// Puzzle + propagation
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function verifyGrid(puz, grid) {
  const { width: W, height: H, rows, cols } = puz;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

// propagate(puz, grid, ctx, seedRow, seedCol): line-solve to a fixed point, in place.
// seedRow/seedCol: a single row/column to start dirty (-1 = all lines dirty).
// Returns 'solved' | 'stuck' | 'contradiction' | 'over' (work budget exceeded).
// ctx: { ws, work, limit, rowBuf, rowOut, colBuf, colOut }.
function propagate(puz, grid, ctx, seedRow = -1, seedCol = -1) {
  const { width: W, height: H, rows, cols } = puz;
  const { ws } = ctx;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seedRow === -1 && seedCol === -1) {
    rowDirty.fill(1);
    colDirty.fill(1);
  } else {
    if (seedRow >= 0) rowDirty[seedRow] = 1;
    if (seedCol >= 0) colDirty[seedCol] = 1;
  }
  const rowBuf = ctx.rowBuf;
  const rowOut = ctx.rowOut;
  const colBuf = ctx.colBuf;
  const colOut = ctx.colOut;

  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.limit) return 'over';
      if (!ws.solve(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x] && rowOut[x] !== UNKNOWN) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.limit) return 'over';
      if (!ws.solve(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y] && colOut[y] !== UNKNOWN) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(puz, grid) ? 'solved' : 'contradiction';
}

// ---------------------------------------------------------------------------
// Probing: try each unknown cell both ways; a value that contradicts is ruled out,
// cells both trials agree on are fixed. Returns the same statuses as propagate.
// ---------------------------------------------------------------------------
function probe(puz, grid, ctx) {
  const { width: W, height: H } = puz;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      let trialFilled = null;
      let trialEmpty = null;
      let filledContradicts = false;
      let emptyContradicts = false;
      let solvedGrid = null;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const st = propagate(puz, g, ctx, y, x);
        if (st === 'over') return 'over';
        if (st === 'solved') {
          solvedGrid = g;
          break;
        }
        if (st === 'contradiction') {
          if (v === FILLED) filledContradicts = true;
          else emptyContradicts = true;
        } else if (v === FILLED) {
          trialFilled = g;
        } else {
          trialEmpty = g;
        }
      }
      if (solvedGrid) {
        grid.set(solvedGrid);
        return 'solved';
      }
      if (filledContradicts && emptyContradicts) return 'contradiction';
      if (filledContradicts) {
        // Filled contradicts: the empty trial's propagations hold.
        grid.set(trialEmpty);
        moved = true;
        continue;
      }
      if (emptyContradicts) {
        grid.set(trialFilled);
        moved = true;
        continue;
      }
      // Both trials stuck: set every cell both trials agree on, then re-propagate.
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && trialFilled[i] !== UNKNOWN && trialFilled[i] === trialEmpty[i]) {
          grid[i] = trialFilled[i];
          changed = true;
        }
      }
      if (changed) {
        const st = propagate(puz, grid, ctx);
        if (st === 'solved') return 'solved';
        if (st !== 'stuck') return st;
        moved = true;
      }
      if (ctx.work > ctx.limit) return 'over';
    }
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Belief propagation: iterate row/column placement marginals so each cell's
// belief combines both its row's and its column's clue. One round: every row's
// marginals are recomputed weighted by the columns' beliefs, then every
// column's weighted by the rows'. Beliefs sharpen over rounds and give the
// placement scoring a much better guide than either clue alone.
// Returns { rowB, colB }: flat [y * W + x] beliefs from the row / column side.
// ---------------------------------------------------------------------------
function computeBeliefs(puz, grid, ctx, rounds) {
  const { width: W, height: H, rows, cols } = puz;
  const { ws } = ctx;
  const N = W * H;
  let rowB = new Float64Array(N).fill(0.5);
  let colB = new Float64Array(N).fill(0.5);
  const lineBuf = new Int8Array(Math.max(W, H));
  const marg = new Float64Array(Math.max(W, H));
  const lo = new Float64Array(Math.max(W, H));
  const clampLO = (b) => {
    const c = Math.min(0.999999, Math.max(0.000001, b));
    const v = Math.log(c / (1 - c));
    return Math.max(-12, Math.min(12, v));
  };
  // Initialise with the unweighted marginals.
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x];
    if (ws.lineMarginals(lineBuf.subarray(0, W), rows[y], marg) > 0) {
      for (let x = 0; x < W; x++) rowB[y * W + x] = marg[x];
    }
    ctx.work += 2;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
    if (ws.lineMarginals(lineBuf.subarray(0, H), cols[x], marg) > 0) {
      for (let y = 0; y < H; y++) colB[y * W + x] = marg[y];
    }
    ctx.work += 2;
  }
  for (let r = 0; r < rounds; r++) {
    const newRowB = new Float64Array(N);
    const newColB = new Float64Array(N);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        lineBuf[x] = grid[y * W + x];
        lo[x] = clampLO(colB[y * W + x]);
      }
      if (ws.weightedMarginals(lineBuf.subarray(0, W), rows[y], lo, marg) > 0) {
        for (let x = 0; x < W; x++) newRowB[y * W + x] = marg[x];
      } else {
        for (let x = 0; x < W; x++) newRowB[y * W + x] = rowB[y * W + x];
      }
      ctx.work += 2;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        lineBuf[y] = grid[y * W + x];
        lo[y] = clampLO(rowB[y * W + x]);
      }
      if (ws.weightedMarginals(lineBuf.subarray(0, H), cols[x], lo, marg) > 0) {
        for (let y = 0; y < H; y++) newColB[y * W + x] = marg[y];
      } else {
        for (let y = 0; y < H; y++) newColB[y * W + x] = colB[y * W + x];
      }
      ctx.work += 2;
    }
    rowB = newRowB;
    colB = newColB;
    if (ctx.work > ctx.limit) break;
  }
  return { rowB, colB };
}

// ---------------------------------------------------------------------------
// Search: propagate, probe at shallow depth, then branch on a whole line's
// placements (the unsolved line with the fewest consistent placements), falling
// back to a single cell when every candidate line has many placements.
// ---------------------------------------------------------------------------
// How many candidate lines (fewest unknowns first) get their placements counted.
const BRANCH_CANDIDATES = 8;
// Branch on a line only when it has at most this many placements.
const BRANCH_MAX_PLACEMENTS = 48;
// Counting stops above this (a count of COUNT_CAP + 1 means "more than that").
const COUNT_CAP = 64;
// Best placements tried for a line with many placements (heuristic branch).
const K_BEST = 24;
// Enumeration work budget per branch (steps).
const ENUM_STEP_BUDGET = 20000;

// Per-cell log-odds that the perpendicular line's cell be filled, from that
// line's placement marginals (uniform over its consistent placements). For a
// row branch, the weights run over its columns (and vice versa). A placement's
// score is then the sum of its filled cells' log-odds: its log-likelihood.
function lineWeights(puz, grid, ctx, isRow, index) {
  const { width: W, height: H, rows, cols } = puz;
  const { ws } = ctx;
  const L = isRow ? W : H;
  const w = new Float64Array(L);
  // With belief propagation available, score by the perpendicular side's
  // iterated belief (the external evidence for this line's cells).
  if (ctx.bpRowB && ctx.bpColB) {
    for (let t = 0; t < L; t++) {
      const b = isRow ? ctx.bpColB[index * W + t] : ctx.bpRowB[t * W + index];
      const mc = Math.min(0.999999, Math.max(0.000001, b));
      const v = Math.log(mc / (1 - mc));
      w[t] = Math.max(-12, Math.min(12, v));
    }
    return w;
  }
  const buf = new Int8Array(Math.max(W, H));
  const marg = new Float64Array(Math.max(W, H));
  for (let t = 0; t < L; t++) {
    const LL = isRow ? H : W;
    const clue = isRow ? cols[t] : rows[t];
    for (let u = 0; u < LL; u++) buf[u] = isRow ? grid[u * W + t] : grid[t * W + u];
    const total = ws.lineMarginals(buf.subarray(0, LL), clue, marg);
    ctx.work += 2; // a marginals computation costs a few line solves
    const m = total > 0 ? marg[index] : 0.5;
    const mc = Math.min(0.999999, Math.max(0.000001, m));
    w[t] = Math.log(mc / (1 - mc));
  }
  return w;
}

function placementScore(placement, weights) {
  let s = 0;
  for (let i = 0; i < placement.length; i++) if (placement[i] === FILLED) s += weights[i];
  return s;
}

// Block branch: the first undecided block of line c, tried at each feasible
// start (best belief score first). A block branch sets the block, the gap
// before it and the separator after it, so it commits much more than one cell
// while keeping the branching factor small (the feasible starts, ~slack).
function pickBlockBranch(puz, grid, ctx, c) {
  const { width: W, height: H, rows, cols } = puz;
  const { ws } = ctx;
  const L = c.isRow ? W : H;
  const clue = c.isRow ? rows[c.index] : cols[c.index];
  const lineBuf = new Int8Array(L);
  for (let t = 0; t < L; t++) lineBuf[t] = c.isRow ? grid[c.index * W + t] : grid[t * W + c.index];
  if (!ws.computeFwdBwd(lineBuf, clue)) return null;
  ctx.work += 1;
  let j = -1;
  let starts = null;
  for (let jj = 0; jj < clue.length; jj++) {
    const st = ws.feasibleStarts(lineBuf, clue, jj);
    if (st.length === 0) return null;
    if (st.length >= 2) {
      j = jj;
      starts = st;
      break;
    }
  }
  if (j < 0) return null; // every block's start is forced already
  let prevEnd = 0;
  if (j > 0) {
    const prevStarts = ws.feasibleStarts(lineBuf, clue, j - 1);
    if (prevStarts.length !== 1) return null;
    prevEnd = prevStarts[0] + clue[j - 1];
  }
  const weights = lineWeights(puz, grid, ctx, c.isRow, c.index);
  const len = clue[j];
  const scored = starts.map((s) => {
    let sc = 0;
    for (let t = prevEnd; t < s; t++) sc -= weights[t];
    for (let t = s; t < s + len; t++) sc += weights[t];
    if (j < clue.length - 1) sc -= weights[s + len];
    return { s, sc };
  });
  scored.sort((a, b) => b.sc - a.sc || a.s - b.s);
  return { kind: 'block', isRow: c.isRow, index: c.index, block: j, prevEnd, starts: scored.map((o) => o.s) };
}

// Pick the branch: { kind: 'line', isRow, index, placements } or
// { kind: 'cell', cell }. Counts placements of the most-constrained lines.
function pickBranch(puz, grid, ctx) {
  const { width: W, height: H, rows, cols } = puz;
  const { ws } = ctx;
  // Candidate lines, fewest unknowns first (rows before columns on ties).
  const cands = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) cands.push({ isRow: true, index: y, unknown: n });
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) cands.push({ isRow: false, index: x, unknown: n });
  }
  if (cands.length === 0) return null;
  cands.sort((a, b) => a.unknown - b.unknown || (a.isRow === b.isRow ? 0 : a.isRow ? -1 : 1) || a.index - b.index);
  let best = null;
  const lineBuf = new Int8Array(Math.max(W, H));
  const take = Math.min(BRANCH_CANDIDATES, cands.length);
  for (let i = 0; i < take; i++) {
    const c = cands[i];
    const L = c.isRow ? W : H;
    const clue = c.isRow ? rows[c.index] : cols[c.index];
    for (let t = 0; t < L; t++) lineBuf[t] = c.isRow ? grid[c.index * W + t] : grid[t * W + c.index];
    const n = ws.countPlacements(lineBuf.subarray(0, L), clue, COUNT_CAP);
    ctx.work += 1; // a count costs about one line solve
    if (ctx.work > ctx.limit) return null;
    if (n <= 1) continue; // 0: contradiction (propagation missed it); 1: forced (same)
    if (!best || n < best.count || (n === best.count && c.unknown < best.unknown)) {
      best = { ...c, count: n };
    }
    if (n === 2) break; // cannot do better than a binary choice
  }
  const weightsFor = (c) => lineWeights(puz, grid, ctx, c.isRow, c.index);
  const placementsFor = (c, limit) => {
    const L = c.isRow ? W : H;
    const clue = c.isRow ? rows[c.index] : cols[c.index];
    for (let t = 0; t < L; t++) lineBuf[t] = c.isRow ? grid[c.index * W + t] : grid[t * W + c.index];
    const weights = weightsFor(c);
    const placements = ws.enumeratePlacements(lineBuf.subarray(0, L), clue, limit, ENUM_STEP_BUDGET, weights, ctx);
    if (!placements) return null;
    placements.sort((a, b) => placementScore(b, weights) - placementScore(a, weights));
    return placements;
  };
  if (best && best.count <= BRANCH_MAX_PLACEMENTS) {
    const placements = placementsFor(best, best.count);
    if (placements && placements.length === best.count) {
      return { kind: 'line', isRow: best.isRow, index: best.index, placements };
    }
    // Enumeration failed or disagreed with the count: fall through to k-best.
  }
  // Block branch: the most-constrained line's first undecided block.
  const c = best ?? cands[0];
  const blockBranch = pickBlockBranch(puz, grid, ctx, c);
  if (blockBranch) return blockBranch;
  const placements = placementsFor(c, K_BEST);

  if (placements && placements.length > 0) {
    return { kind: 'line', isRow: c.isRow, index: c.index, placements, heuristic: true };
  }
  // Fallback: first unknown cell of the most-constrained line.
  let cell = -1;
  if (c.isRow) {
    for (let x = 0; x < W; x++) {
      if (grid[c.index * W + x] === UNKNOWN) {
        cell = c.index * W + x;
        break;
      }
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (grid[y * W + c.index] === UNKNOWN) {
        cell = y * W + c.index;
        break;
      }
    }
  }
  return { kind: 'cell', cell };
}

function search(puz, grid, ctx, depth) {
  // grid is already propagated and stuck on entry.
  ctx.nodes = (ctx.nodes || 0) + 1;
  if (ctx.work > ctx.limit) return null;
  // Bench knobs (env): PROBE_DEPTH (-1 = every node), PROBE_CAP (work per probe call).
  const PROBE_DEPTH = 1;
    if (depth <= PROBE_DEPTH) {
    const ps = probe(puz, grid, ctx);
    if (ps === 'solved') return grid;
    if (ps !== 'stuck') return null;
    if (ctx.work > ctx.limit) return null;
  }
  const branch = pickBranch(puz, grid, ctx);
  if (!branch) return null;
  if (ctx.work > ctx.limit) return null;
  if (branch.kind === 'line') {
    const { width: W } = puz;
    for (const placement of branch.placements) {
      const g = grid.slice();
      if (branch.isRow) {
        for (let x = 0; x < W; x++) g[branch.index * W + x] = placement[x];
      } else {
        for (let y = 0; y < puz.height; y++) g[y * W + branch.index] = placement[y];
      }
      const st = propagate(puz, g, ctx, branch.isRow ? branch.index : -1, branch.isRow ? -1 : branch.index);
      if (st === 'solved') return g;
      if (st === 'stuck') {
        const r = search(puz, g, ctx, depth + 1);
        if (r) return r;
      }
      if (ctx.work > ctx.limit) return null;
    }
    return null;
  }
  if (branch.kind === 'block') {
    const { width: W } = puz;
    const clue = branch.isRow ? puz.rows[branch.index] : puz.cols[branch.index];
    const len = clue[branch.block];
    for (const s of branch.starts) {
      const g = grid.slice();
      const e = s + len;
      if (branch.isRow) {
        for (let x = branch.prevEnd; x < s; x++) g[branch.index * W + x] = EMPTY;
        for (let x = s; x < e; x++) g[branch.index * W + x] = FILLED;
        if (branch.block < clue.length - 1) g[branch.index * W + e] = EMPTY;
      } else {
        for (let y = branch.prevEnd; y < s; y++) g[y * W + branch.index] = EMPTY;
        for (let y = s; y < e; y++) g[y * W + branch.index] = FILLED;
        if (branch.block < clue.length - 1) g[e * W + branch.index] = EMPTY;
      }
      const st = propagate(puz, g, ctx, branch.isRow ? branch.index : -1, branch.isRow ? -1 : branch.index);
      if (st === 'solved') return g;
      if (st === 'stuck') {
        const r = search(puz, g, ctx, depth + 1);
        if (r) return r;
      }
      if (ctx.work > ctx.limit) return null;
    }
    return null;
  }
  const cell = branch.cell;
  const y = (cell / puz.width) | 0;
  const x = cell % puz.width;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    // Only the changed cell's row and column can gain information: the parent
    // grid was already at a fixed point.
    const st = propagate(puz, g, ctx, y, x);
    if (st === 'solved') return g;
    if (st === 'stuck') {
      const r = search(puz, g, ctx, depth + 1);
      if (r) return r;
    }
    if (ctx.work > ctx.limit) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Per-puzzle driver
// ---------------------------------------------------------------------------
function solvePuzzle(puz) {
  const { width: W, height: H, rows, cols } = puz;
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of [...rows, ...cols]) if (c.length > maxK) maxK = c.length;
  // Work budget by size: the small and mid-size puzzles are the ones this
  // solver can finish, so they get room; the 60-70 puzzles burn work without
  // finishing at any affordable budget, so theirs is capped to bound the wall.
  const cells = W * H;
  const budget = cells <= 900 ? 60000 : cells <= 2500 ? 200000 : 60000;
  const ctx = {
    ws: new LineWorkspace(maxL, maxK),
    work: 0,
    limit: budget,
    rowBuf: new Int8Array(W),
    rowOut: new Int8Array(W),
    colBuf: new Int8Array(H),
    colOut: new Int8Array(H),
  };
  const grid = new Int8Array(W * H);
  const st0 = propagate(puz, grid, ctx);


  if (st0 === 'stuck') {
    const rounds = 5;
    const bp = computeBeliefs(puz, grid, ctx, rounds);
    ctx.bpRowB = bp.rowB;
    ctx.bpColB = bp.colB;

  }
  let solved = null;
  if (st0 === 'solved') solved = grid;
  else if (st0 === 'stuck') solved = search(puz, grid, ctx, 0);
  const out = solved ?? grid;
  // A grid the search could not finish is still written in the stated format
  // (unknown cells as empty): it scores 0 but counts as answered.
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += out[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return { text: lines.join('\n') + '\n', solved: solved !== null, work: ctx.work, ctx };
}

// ---------------------------------------------------------------------------
// Set driver
// ---------------------------------------------------------------------------
const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  const puz = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const { text } = solvePuzzle(puz);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), text);
}
