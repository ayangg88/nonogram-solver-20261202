// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Approach: exact line solving by dynamic programming over block placements,
// iterated to a fixed point over rows and columns, then depth-first search that
// branches on whole-line placements (the line with the fewest consistent
// placements first). Every budget is counted in work (search nodes), never in
// wall-clock time, so two executions write identical bytes.
//
// A grid cell is 0 = unknown, 1 = filled, 2 = empty. A puzzle always has at
// least one solution; when the search budget runs out the best partial grid is
// still written, so every instance is answered in the stated format.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? process.env.INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? process.env.OUTPUT_DIR ?? '/output';

// Work budgets, counted in search nodes (one node = one propagation pass that
// ends stuck, plus a branch choice) and in line solves (the dominant cost).
// They bound the total work over the set; the line-solve budget is what keeps
// a run inside the wall.

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const clue = (s: string): number[] => (s === '0' ? [] : s.split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** Whether a fully decided line's runs equal its clue. */
function clueMatches(line: ArrayLike<number>, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === UNKNOWN) return false;
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

type PropStatus = 'solved' | 'stuck' | 'contradiction';
type SearchStatus = PropStatus | 'budget';

class Solver {
  readonly W: number;
  readonly H: number;
  readonly rows: number[][];
  readonly cols: number[][];
  readonly stride: number;
  readonly fwd: Uint8Array;
  readonly bwd: Uint8Array;
  readonly cnt: Float64Array;
  readonly fillMark: Int32Array;
  readonly emptyPref: Int32Array;
  readonly filledPref: Int32Array;
  readonly rowOut: Int8Array;
  readonly colBuf: Int8Array;
  readonly colOut: Int8Array;
  readonly rowUnknown: Int32Array;
  readonly colUnknown: Int32Array;
  nodes = 0;
  lineSolves = 0;
  probeTrials = 0;
  nodeBudget: number;
  probeTrialBudget: number;
  lineSolveBudget: number;
  onProgress: ((nodes: number, lineSolves: number) => void) | null = null;

  constructor(puzzle: Puzzle, nodeBudget: number, probeTrialBudget = 1000000, lineSolveBudget = 1500000) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.nodeBudget = nodeBudget;
    this.probeTrialBudget = probeTrialBudget;
    this.lineSolveBudget = lineSolveBudget;
    const maxL = Math.max(this.W, this.H);
    let maxK = 0;
    for (const c of [...this.rows, ...this.cols]) if (c.length > maxK) maxK = c.length;
    this.stride = maxL + 1;
    const cells = (maxK + 1) * this.stride;
    this.fwd = new Uint8Array(cells);
    this.bwd = new Uint8Array(cells);
    this.cnt = new Float64Array(cells);
    this.fillMark = new Int32Array(maxL + 1);
    this.emptyPref = new Int32Array(maxL + 1);
    this.filledPref = new Int32Array(maxL + 1);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
    this.rowUnknown = new Int32Array(this.H);
    this.colUnknown = new Int32Array(this.W);
  }

  gatherCol(g: Int8Array, x: number, buf: Int8Array): Int8Array {
    for (let y = 0; y < this.H; y++) buf[y] = g[y * this.W + x];
    return buf;
  }

  verify(g: Int8Array): boolean {
    for (let y = 0; y < this.H; y++) {
      if (!clueMatches(g.subarray(y * this.W, (y + 1) * this.W), this.rows[y])) return false;
    }
    for (let x = 0; x < this.W; x++) {
      this.gatherCol(g, x, this.colBuf);
      if (!clueMatches(this.colBuf, this.cols[x])) return false;
    }
    return true;
  }

  /**
   * Solve one line exactly: write into `out` the state every placement
   * consistent with the current cells agrees on (UNKNOWN where they differ).
   * Returns false when no placement fits (a contradiction).
   */
  solveLine(line: ArrayLike<number>, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const S = this.stride;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const eP = this.emptyPref;
    const fP = this.filledPref;
    for (let i = 0; i < L; i++) {
      eP[i + 1] = eP[i] + (line[i] === EMPTY ? 1 : 0);
      fP[i + 1] = fP[i] + (line[i] === FILLED ? 1 : 0);
    }
    // fwd[j][i]: blocks 0..j-1 fit in cells [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = fP[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * S] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * S;
      const prev = (j - 1) * S;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && eP[i] - eP[s] === 0) {
            if (j === 1) {
              if (fwd[s]) ok = 1;
            } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * S + L]) return false;
    // bwd[j][i]: blocks j..k-1 fit in cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * S + i] = fP[L] - fP[i] === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * S + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * S;
      const next = (j + 1) * S;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        else {
          const e = i + len;
          if (e <= L && eP[e] - eP[i] === 0) {
            if (j === k - 1) {
              if (bwd[k * S + e]) ok = 1;
            } else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    // Mark every cell each feasible block start covers.
    const fm = this.fillMark;
    for (let i = 0; i <= L; i++) fm[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (eP[s + len] - eP[s] !== 0) continue;
        let left: boolean;
        if (j === 0) left = fwd[s] === 1;
        else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * S + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        let right: boolean;
        if (j === k - 1) right = bwd[k * S + e] === 1;
        else right = e < L && line[e] !== FILLED && bwd[(j + 1) * S + e + 1] === 1;
        if (!right) continue;
        fm[s]++;
        fm[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fm[c];
      const known = line[c];
      if (known !== UNKNOWN) {
        out[c] = known;
        continue;
      }
      const f = run > 0;
      let e = false;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * S + c] && bwd[j * S + c + 1]) {
          e = true;
          break;
        }
      }
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Number of placements consistent with the line, capped at `cap`. */
  countPlacements(line: ArrayLike<number>, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const S = this.stride;
    const cnt = this.cnt;
    const eP = this.emptyPref;
    const fP = this.filledPref;
    for (let i = 0; i < L; i++) {
      eP[i + 1] = eP[i] + (line[i] === EMPTY ? 1 : 0);
      fP[i + 1] = fP[i] + (line[i] === FILLED ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) cnt[i] = fP[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      cnt[j * S] = 0;
      const len = clue[j - 1];
      const base = j * S;
      const prev = (j - 1) * S;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v = cnt[base + i - 1];
        const s = i - len;
        if (s >= 0 && eP[i] - eP[s] === 0) {
          if (j === 1) v += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
        }
        cnt[base + i] = v > cap ? cap : v;
      }
    }
    return cnt[k * S + L];
  }

  /** Every placement consistent with the line, leftmost first, at most `limit`. */
  enumeratePlacements(line: ArrayLike<number>, clue: number[], limit: number): Int8Array[] {
    const L = line.length;
    const k = clue.length;
    const eP = this.emptyPref;
    const fP = this.filledPref;
    for (let i = 0; i < L; i++) {
      eP[i + 1] = eP[i] + (line[i] === EMPTY ? 1 : 0);
      fP[i + 1] = fP[i] + (line[i] === FILLED ? 1 : 0);
    }
    const minSpan = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) minSpan[j] = clue[j] + (j + 1 < k ? 1 + minSpan[j + 1] : 0);
    const buf = new Int8Array(L);
    const out: Int8Array[] = [];
    const rec = (j: number, pos: number): void => {
      if (out.length >= limit) return;
      if (j === k) {
        // The tail is [pos, L); pos can be L + 1 when the last block ends
        // exactly at L, in which case the tail is empty.
        if (pos <= L && fP[L] - fP[pos] !== 0) return;
        for (let i = pos; i < L; i++) buf[i] = EMPTY;
        out.push(buf.slice());
        return;
      }
      const len = clue[j];
      for (let s = pos; s + minSpan[j] <= L; s++) {
        if (fP[s] - fP[pos] !== 0) break; // gap holds a filled cell: no later start works
        if (eP[s + len] - eP[s] !== 0) continue; // block would cover an empty cell
        if (s + len < L && line[s + len] === FILLED) continue; // separator must be emptyable
        for (let i = pos; i < s; i++) buf[i] = EMPTY;
        for (let i = s; i < s + len; i++) buf[i] = FILLED;
        if (s + len < L) buf[s + len] = EMPTY;
        rec(j + 1, s + len + 1);
        if (out.length >= limit) return;
      }
    };
    rec(0, 0);
    return out;
  }

  /**
   * Line solving to a fixed point, starting from the dirty lines given.
   * Only re-solves lines whose cells changed, so a search node's propagation
   * touches just the lines the branch disturbed.
   */
  propagate(g: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): SearchStatus {
    const { W, H } = this;
    const ru = this.rowUnknown;
    const cu = this.colUnknown;
    let unknown = 0;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) n++;
      ru[y] = n;
      unknown += n;
      // A line a branch just completed was never checked: check it now.
      if (n === 0 && !clueMatches(g.subarray(y * W, (y + 1) * W), this.rows[y])) {
        return 'contradiction';
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) n++;
      cu[x] = n;
      if (n === 0) {
        this.gatherCol(g, x, this.colBuf);
        if (!clueMatches(this.colBuf, this.cols[x])) return 'contradiction';
      }
    }
    if (unknown === 0) return this.verify(g) ? 'solved' : 'contradiction';
    const rowQ: number[] = [];
    const colQ: number[] = [];
    for (let y = 0; y < H; y++) if (rowDirty[y]) rowQ.push(y);
    for (let x = 0; x < W; x++) if (colDirty[x]) colQ.push(x);
    let rh = 0;
    let ch = 0;
    while (rh < rowQ.length || ch < colQ.length) {
      while (rh < rowQ.length) {
        const y = rowQ[rh++];
        rowDirty[y] = 0;
        if (ru[y] === 0) continue;
        const line = g.subarray(y * W, (y + 1) * W);
        if (++this.lineSolves > this.lineSolveBudget) return 'budget';
        if (!this.solveLine(line, this.rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          const nv = this.rowOut[x];
          if (nv !== UNKNOWN && g[y * W + x] === UNKNOWN) {
            g[y * W + x] = nv;
            unknown--;
            ru[y]--;
            cu[x]--;
            if (!colDirty[x]) {
              colDirty[x] = 1;
              colQ.push(x);
            }
            if (cu[x] === 0) {
              this.gatherCol(g, x, this.colBuf);
              if (!clueMatches(this.colBuf, this.cols[x])) return 'contradiction';
            }
          }
        }
        if (unknown === 0) return this.verify(g) ? 'solved' : 'contradiction';
      }
      while (ch < colQ.length) {
        const x = colQ[ch++];
        colDirty[x] = 0;
        if (cu[x] === 0) continue;
        for (let y = 0; y < H; y++) this.colBuf[y] = g[y * W + x];
        if (++this.lineSolves > this.lineSolveBudget) return 'budget';
        if (!this.solveLine(this.colBuf, this.cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          const nv = this.colOut[y];
          if (nv !== UNKNOWN && g[y * W + x] === UNKNOWN) {
            g[y * W + x] = nv;
            unknown--;
            cu[x]--;
            ru[y]--;
            if (!rowDirty[y]) {
              rowDirty[y] = 1;
              rowQ.push(y);
            }
            if (ru[y] === 0 && !clueMatches(g.subarray(y * W, (y + 1) * W), this.rows[y])) {
              return 'contradiction';
            }
          }
        }
        if (unknown === 0) return this.verify(g) ? 'solved' : 'contradiction';
      }
    }
    return unknown === 0 ? (this.verify(g) ? 'solved' : 'contradiction') : 'stuck';
  }

  /** The incomplete lines with the fewest unknowns first (up to 12). */
  candidateLines(g: Int8Array): { isRow: boolean; index: number; unknowns: number }[] {
    const { W, H } = this;
    const cands: { isRow: boolean; index: number; unknowns: number }[] = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push({ isRow: true, index: y, unknowns: n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push({ isRow: false, index: x, unknowns: n });
    }
    // Fewest unknowns first; rows before columns, lower index first on ties.
    cands.sort(
      (a, b) =>
        a.unknowns - b.unknowns ||
        (a.isRow === b.isRow ? a.index - b.index : a.isRow ? -1 : 1),
    );
    return cands.slice(0, 12);
  }

  /** Pick the branch: the line with the fewest consistent placements. */
  chooseBranch(g: Int8Array):
    | { isRow: boolean; index: number; placements: Int8Array[] }
    | { cell: number } {
    const { W } = this;
    let best: { isRow: boolean; index: number; unknowns: number } | null = null;
    let bestCount = Infinity;
    for (const c of this.candidateLines(g)) {
      const line = c.isRow
        ? g.subarray(c.index * W, (c.index + 1) * W)
        : this.gatherCol(g, c.index, this.colBuf);
      const clue = c.isRow ? this.rows[c.index] : this.cols[c.index];
      const cap = bestCount === Infinity ? 100000 : Math.min(bestCount, 100000);
      const n = this.countPlacements(line, clue, cap);
      if (n < bestCount) {
        bestCount = n;
        best = c;
        if (n <= 2) break;
      }
    }
    if (!best) throw new Error('chooseBranch called on a solved grid');
    if (bestCount > 128) {
      // Too loose to enumerate: branch on the first unknown cell of the line.
      let cell = -1;
      if (best.isRow) {
        for (let x = 0; x < W; x++) {
          if (g[best.index * W + x] === UNKNOWN) {
            cell = best.index * W + x;
            break;
          }
        }
      } else {
        for (let y = 0; y < this.H; y++) {
          if (g[y * W + best.index] === UNKNOWN) {
            cell = y * W + best.index;
            break;
          }
        }
      }
      return { cell };
    }
    const line = best.isRow
      ? g.subarray(best.index * W, (best.index + 1) * W)
      : this.gatherCol(g, best.index, this.colBuf);
    const clue = best.isRow ? this.rows[best.index] : this.cols[best.index];
    const placements = this.enumeratePlacements(line, clue, bestCount);
    return { isRow: best.isRow, index: best.index, placements };
  }

  /** One cell set, propagated on a copy. */
  trialCell(g: Int8Array, cell: number, value: number): { status: SearchStatus; grid: Int8Array } {
    const g2 = g.slice();
    g2[cell] = value;
    const rd = new Uint8Array(this.H);
    const cd = new Uint8Array(this.W);
    rd[(cell / this.W) | 0] = 1;
    cd[cell % this.W] = 1;
    return { status: this.propagate(g2, rd, cd), grid: g2 };
  }

  /** One whole-line placement set, propagated on a copy. */
  trialLine(
    g: Int8Array,
    isRow: boolean,
    index: number,
    place: Int8Array,
  ): { status: SearchStatus; grid: Int8Array } {
    const g2 = g.slice();
    const rd = new Uint8Array(this.H);
    const cd = new Uint8Array(this.W);
    if (isRow) {
      for (let x = 0; x < this.W; x++) {
        if (g2[index * this.W + x] === UNKNOWN) cd[x] = 1;
        g2[index * this.W + x] = place[x];
      }
    } else {
      for (let y = 0; y < this.H; y++) {
        if (g2[y * this.W + index] === UNKNOWN) rd[y] = 1;
        g2[y * this.W + index] = place[y];
      }
    }
    return { status: this.propagate(g2, rd, cd), grid: g2 };
  }

  /**
   * The unknown cells to probe: the most constrained lines' cells first, then
   * every other unknown cell in row-major order, up to `cap` cells.
   */
  probeCandidateCells(g: Int8Array, cap: number): number[] {
    const { W, H } = this;
    const cells: number[] = [];
    const seen = new Set<number>();
    const take = (cell: number): boolean => {
      if (cells.length >= cap) return false;
      if (g[cell] === UNKNOWN && !seen.has(cell)) {
        seen.add(cell);
        cells.push(cell);
      }
      return cells.length < cap;
    };
    for (const c of this.candidateLines(g)) {
      if (cells.length >= cap) break;
      if (c.isRow) {
        for (let x = 0; x < W; x++) if (!take(c.index * W + x)) break;
      } else {
        for (let y = 0; y < H; y++) if (!take(y * W + c.index)) break;
      }
    }
    for (let i = 0; i < g.length && cells.length < cap; i++) take(i);
    return cells;
  }

  /**
   * Probing: try unknown cells both ways. A value that contradicts is ruled
   * out, so the cell is forced to the other value; cells both trials agree on
   * are forced too. Returns 'solved' / 'contradiction' / 'budget' when
   * settled, or 'progress' when cells were forced, 'none' when nothing moved.
   */
  probeCells(g: Int8Array): SearchStatus | 'progress' | 'none' {
    const { W, H } = this;
    const cells = this.probeCandidateCells(g, 100000);
    let progress = false;
    for (const cell of cells) {
      if (g[cell] !== UNKNOWN) continue;
      if (this.probeTrials >= this.probeTrialBudget) break;
      const y = (cell / W) | 0;
      const x = cell % W;
      let filled: { status: SearchStatus; grid: Int8Array } | null = null;
      let empty: { status: SearchStatus; grid: Int8Array } | null = null;
      let solvedGrid: Int8Array | null = null;
      for (const v of [FILLED, EMPTY]) {
        if (this.probeTrials >= this.probeTrialBudget) break;
        this.probeTrials++;
        const t = this.trialCell(g, cell, v);
        if (t.status === 'solved') {
          solvedGrid = t.grid;
          break;
        }
        if (t.status === 'budget') return 'budget';
        if (t.status === 'stuck') {
          if (v === FILLED) filled = t;
          else empty = t;
        }
      }
      if (solvedGrid) {
        g.set(solvedGrid);
        return 'solved';
      }
      if (!filled && !empty) return 'contradiction';
      if (!filled || !empty) {
        // One side contradicts: force the other value.
        g[cell] = filled ? FILLED : EMPTY;
        const rd = new Uint8Array(H);
        const cd = new Uint8Array(W);
        rd[y] = 1;
        cd[x] = 1;
        const st = this.propagate(g, rd, cd);
        if (st !== 'stuck') return st;
        progress = true;
        continue;
      }
      // Both trials stuck: force the cells they agree on.
      const rd = new Uint8Array(H);
      const cd = new Uint8Array(W);
      let changed = false;
      for (let i = 0; i < g.length; i++) {
        if (g[i] === UNKNOWN && filled.grid[i] !== UNKNOWN && filled.grid[i] === empty.grid[i]) {
          g[i] = filled.grid[i];
          rd[(i / W) | 0] = 1;
          cd[i % W] = 1;
          changed = true;
        }
      }
      if (changed) {
        const st = this.propagate(g, rd, cd);
        if (st !== 'stuck') return st;
        progress = true;
      }
    }
    return progress ? 'progress' : 'none';
  }

  /**
   * Line probing: try every placement of the branch line. Placements that
   * contradict are dropped; a surviving placement keeps its propagated grid.
   * Placements left untested when the probe budget runs out are listed so the
   * caller can try them directly.
   */
  probeLine(
    g: Int8Array,
    pick: { isRow: boolean; index: number; placements: Int8Array[] },
  ): {
    status: SearchStatus | 'stuck';
    survivors: { place: Int8Array; grid: Int8Array }[];
    untested: Int8Array[];
  } {
    const survivors: { place: Int8Array; grid: Int8Array }[] = [];
    const untested: Int8Array[] = [];
    for (const place of pick.placements) {
      if (this.probeTrials >= this.probeTrialBudget) {
        untested.push(place);
        continue;
      }
      this.probeTrials++;
      const t = this.trialLine(g, pick.isRow, pick.index, place);
      if (t.status === 'solved') {
        g.set(t.grid);
        return { status: 'solved', survivors: [], untested: [] };
      }
      if (t.status === 'budget') return { status: 'budget', survivors: [], untested: [] };
      if (t.status === 'stuck') survivors.push({ place, grid: t.grid });
    }
    return { status: 'stuck', survivors, untested };
  }

  dfs(g: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): SearchStatus {
    let rd = rowDirty;
    let cd = colDirty;
    const freshEmpty = (): { rd: Uint8Array; cd: Uint8Array } => ({
      rd: new Uint8Array(this.H),
      cd: new Uint8Array(this.W),
    });
    for (;;) {
      const st = this.propagate(g, rd, cd);
      if (st !== 'stuck') return st;
      if (++this.nodes > this.nodeBudget) return 'budget';
      if (this.onProgress && this.nodes % 500 === 0) this.onProgress(this.nodes, this.lineSolves);
      const pr = this.probeCells(g);
      if (pr === 'solved' || pr === 'contradiction' || pr === 'budget') return pr;
      if (pr === 'progress') {
        const e = freshEmpty();
        rd = e.rd;
        cd = e.cd;
        continue;
      }
      const pick = this.chooseBranch(g);
      if ('cell' in pick) {
        for (const v of [FILLED, EMPTY]) {
          const t = this.trialCell(g, pick.cell, v);
          if (t.status === 'solved') {
            g.set(t.grid);
            return 'solved';
          }
          if (t.status === 'budget') return 'budget';
          if (t.status === 'contradiction') continue;
          const e = freshEmpty();
          const r = this.dfs(t.grid, e.rd, e.cd);
          if (r === 'solved') {
            g.set(t.grid);
            return 'solved';
          }
          if (r === 'budget') return 'budget';
        }
        return 'contradiction';
      }
      if (pick.placements.length > 32) {
        // Too many placements to probe: branch on them directly.
        for (const place of pick.placements) {
          const t = this.trialLine(g, pick.isRow, pick.index, place);
          if (t.status === 'solved') {
            g.set(t.grid);
            return 'solved';
          }
          if (t.status === 'budget') return 'budget';
          if (t.status === 'contradiction') continue;
          const e = freshEmpty();
          const r = this.dfs(t.grid, e.rd, e.cd);
          if (r === 'solved') {
            g.set(t.grid);
            return 'solved';
          }
          if (r === 'budget') return 'budget';
        }
        return 'contradiction';
      }
      const lp = this.probeLine(g, pick);
      if (lp.status === 'solved') return 'solved';
      if (lp.status === 'budget') return 'budget';
      if (lp.status === 'contradiction') return 'contradiction';
      // Try the placements probing left untested, then collect every branch grid.
      const branches: { place: Int8Array; grid: Int8Array }[] = [...lp.survivors];
      for (const place of lp.untested) {
        const t = this.trialLine(g, pick.isRow, pick.index, place);
        if (t.status === 'solved') {
          g.set(t.grid);
          return 'solved';
        }
        if (t.status === 'budget') return 'budget';
        if (t.status === 'stuck') branches.push({ place, grid: t.grid });
      }
      if (branches.length === 0) return 'contradiction';
      if (branches.length === 1) {
        // The line is forced: take the branch grid and keep going in this loop.
        g.set(branches[0].grid);
        const e = freshEmpty();
        rd = e.rd;
        cd = e.cd;
        continue;
      }
      for (const b of branches) {
        const e = freshEmpty();
        const r = this.dfs(b.grid, e.rd, e.cd);
        if (r === 'solved') {
          g.set(b.grid);
          return 'solved';
        }
        if (r === 'budget') return 'budget';
      }
      return 'contradiction';
    }
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const g = new Int8Array(this.W * this.H);
    const rd = new Uint8Array(this.H).fill(1);
    const cd = new Uint8Array(this.W).fill(1);
    const r = this.dfs(g, rd, cd);
    return { grid: g, solved: r === 'solved' };
  }
}

function nodeBudgetFor(puzzle: Puzzle): number {
  return 3000 + 40 * puzzle.width * puzzle.height;
}

/** Line-solve budget for one puzzle, by size: the binding work limit. */
function lineSolveBudgetFor(puzzle: Puzzle): number {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 625) return 30000;
  if (cells <= 900) return 60000;
  if (cells <= 2500) return 100000;
  // The 60-70 tier needs millions of line solves even with full probing (the
  // kit's own reference solver fails these too), so cap the spend: a larger
  // budget only burns wall time without solving them.
  return 60000;
}

// Total line solves over the whole set: at ~40us a solve this keeps a run
// near 20 seconds locally, well inside the 60 second wall.
const GLOBAL_LINE_SOLVE_BUDGET = 500000;

function gridText(p: Puzzle, g: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += g[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  let usedLineSolves = 0;
  for (const id of ids) {
    let puzzle: Puzzle | null = null;
    try {
      puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    } catch {
      puzzle = null;
    }
    if (!puzzle) continue;
    const remaining = GLOBAL_LINE_SOLVE_BUDGET - usedLineSolves;
    const lsBudget = Math.max(20000, Math.min(lineSolveBudgetFor(puzzle), remaining));
    const solver = new Solver(puzzle, nodeBudgetFor(puzzle), 1000000, lsBudget);
    const { grid } = solver.solve();
    usedLineSolves += solver.lineSolves;
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();
