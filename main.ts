// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty.
// Written from scratch for this competition: exact line solving by forward/backward
// dynamic programming, propagation to a fixed point, then depth-first search that
// branches on the most constrained line. Deterministic: the search is bounded by a
// fixed amount of work, never by the wall clock, so two runs write identical bytes.
// Propagation is incremental (only lines touched by a change are re-solved) and the
// hot path reuses scratch buffers, so a whole 10-puzzle set fits the 60 s wall.
//
// Usage: node main.ts  (reads $MAKEFUN_INPUT_DIR or /input, writes $MAKEFUN_OUTPUT_DIR or /output)
// Input:  /input/<id>/puzzle.txt — "<width> <height>", then one clue line per row,
//         then one per column; an empty clue is "0".
// Output: /output/<id>/solution.txt — one line per row, '#' filled, '.' empty.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (counts of line solves / search nodes). They bound
// the search by work, not by time, so repeated runs stay byte-identical.
// The line-solve cap is deliberately small: a puzzle that needs more than this
// is left partial (still a valid, formatted answer), so the whole 10-puzzle set
// stays far inside the 60 s wall instead of burning the budget on one puzzle.
const MAX_LINE_SOLVES_PER_PUZZLE = 50000;
const MAX_SEARCH_NODES_PER_PUZZLE = 20000;
const COUNT_CAP = 64;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

class Solver {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
  grid: Int8Array;
  unknowns: number;
  lineSolves = 0;
  nodes = 0;
  // Reusable scratch, sized once for the largest line of this puzzle.
  stride: number;
  maxLen: number;
  pref: Int8Array;
  suff: Int8Array;
  startPref: Int32Array;
  emptyPrefix: Int32Array;
  cnt: Int32Array;
  colBuf: Int8Array;
  colBefore: Int8Array;
  rowBefore: Int8Array;

  constructor(puzzle: Puzzle) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.grid = new Int8Array(puzzle.width * puzzle.height);
    this.unknowns = puzzle.width * puzzle.height;
    let maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;
    this.stride = maxK + 1;
    this.maxLen = Math.max(puzzle.width, puzzle.height);
    const cells = (this.maxLen + 1) * this.stride;
    this.pref = new Int8Array(cells);
    this.suff = new Int8Array(cells);
    this.cnt = new Int32Array(cells);
    this.startPref = new Int32Array(maxK * (this.maxLen + 1));
    this.emptyPrefix = new Int32Array(this.maxLen + 1);
    this.colBuf = new Int8Array(this.maxLen);
    this.colBefore = new Int8Array(this.maxLen);
    this.rowBefore = new Int8Array(this.maxLen);
  }

  /**
   * Exact line solve. `cells[0..n)` holds one row or column (UNKNOWN/FILLED/EMPTY).
   * For every cell it works out whether it can be filled and whether it can be
   * empty in some completion consistent with the clue and the known cells, using
   * two DP tables of valid placements (blocks internally separated by at least
   * one empty cell, as the clues require):
   *   pref[i][j] — the first j blocks fit in cells [0..i);
   *   suff[i][j] — blocks j..k-1 fit in cells [i..n).
   * A start of a block is only counted when the separator cells on both sides
   * can be empty, so neighbouring blocks never merge into one.
   * A cell is forced when only one of the two is possible; no possibility at all
   * for some cell means the line contradicts the clue.
   * Returns -1 on contradiction, else the number of cells it decided.
   */
  solveLine(clue: Clue, cells: Int8Array, n: number): number {
    const k = clue.length;
    const S = this.stride;
    const pref = this.pref;
    const suff = this.suff;
    const emptyPrefix = this.emptyPrefix;
    emptyPrefix[0] = 0;
    for (let i = 0; i < n; i++) emptyPrefix[i + 1] = emptyPrefix[i] + (cells[i] === EMPTY ? 1 : 0);
    const blockClear = (s: number, len: number): boolean =>
      emptyPrefix[s + len] - emptyPrefix[s] === 0;

    pref.fill(0, 0, (n + 1) * S);
    suff.fill(0, 0, (n + 1) * S);
    // pref[i][j]: the first j blocks fit in cells [0..i), blocks internally
    // separated by at least one empty cell.
    pref[0] = 1;
    for (let i = 1; i <= n; i++) {
      pref[i * S] = pref[(i - 1) * S] && cells[i - 1] !== FILLED ? 1 : 0;
      for (let j = 1; j <= k; j++) {
        let v = 0;
        if (pref[(i - 1) * S + j] && cells[i - 1] !== FILLED) {
          v = 1;
        } else {
          const s = i - clue[j - 1];
          if (s >= 0 && blockClear(s, clue[j - 1])) {
            // Block j-1 occupies [s..i); the cell before it is its separator.
            if (s === 0) {
              if (j === 1) v = 1;
            } else if (cells[s - 1] !== FILLED && pref[(s - 1) * S + j - 1]) {
              v = 1;
            }
          }
        }
        pref[i * S + j] = v;
      }
    }
    // suff[i][j]: blocks j..k-1 fit in cells [i..n), blocks internally
    // separated by at least one empty cell.
    suff[n * S + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      suff[i * S + k] = suff[(i + 1) * S + k] && cells[i] !== FILLED ? 1 : 0;
      for (let j = k - 1; j >= 0; j--) {
        let v = 0;
        if (suff[(i + 1) * S + j] && cells[i] !== FILLED) {
          v = 1;
        } else {
          const e = i + clue[j];
          if (e <= n && blockClear(i, clue[j])) {
            // Block j occupies [i..e); the cell after it is its separator.
            if (e === n) {
              if (j + 1 === k) v = 1;
            } else if (cells[e] !== FILLED && suff[(e + 1) * S + j + 1]) {
              v = 1;
            }
          }
        }
        suff[i * S + j] = v;
      }
    }
    if (!pref[n * S + k]) return -1;

    // For each block j, the starts that can actually occur, as a prefix sum:
    // startPref[j][t] = number of valid starts of block j before position t.
    // A start at st is valid when the block fits, the cells before it hold the
    // earlier blocks with an empty separator cell between them, and the cells
    // after it hold the later blocks with an empty separator cell between them.
    const startPref = this.startPref;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const base = j * (this.maxLen + 1);
      startPref[base] = 0;
      for (let st = 0; st < n; st++) {
        let ok = st + len <= n && blockClear(st, len);
        if (ok) {
          if (j === 0) {
            // No earlier block: every cell before the start must be empty-able.
            if (!pref[st * S]) ok = false;
          } else if (st === 0 || cells[st - 1] === FILLED || !pref[(st - 1) * S + j]) {
            ok = false;
          }
        }
        if (ok) {
          const e = st + len;
          if (j + 1 < k) {
            if (e >= n || cells[e] === FILLED || !suff[(e + 1) * S + j + 1]) ok = false;
          } else if (!suff[e * S + k]) {
            ok = false;
          }
        }
        startPref[base + st + 1] = startPref[base + st] + (ok ? 1 : 0);
      }
    }

    let decided = 0;
    for (let p = 0; p < n; p++) {
      if (cells[p] !== UNKNOWN) continue;
      let canFill = false;
      for (let j = 0; j < k && !canFill; j++) {
        const len = clue[j];
        const lo = Math.max(0, p - len + 1);
        const hi = Math.min(p, n - len);
        if (hi >= lo) {
          const base = j * (this.maxLen + 1);
          if (startPref[base + hi + 1] - startPref[base + lo] > 0) canFill = true;
        }
      }
      let canEmpty = false;
      for (let j = 0; j <= k && !canEmpty; j++) {
        if (pref[p * S + j] && suff[(p + 1) * S + j]) canEmpty = true;
      }
      if (!canFill && !canEmpty) return -1;
      if (canFill && !canEmpty) {
        cells[p] = FILLED;
        decided++;
      } else if (canEmpty && !canFill) {
        cells[p] = EMPTY;
        decided++;
      }
    }
    return decided;
  }

  /** Count the valid completions of a line, capped at COUNT_CAP, same DP as solveLine. */
  countLineCompletions(clue: Clue, cells: Int8Array, n: number): number {
    const k = clue.length;
    const S = this.stride;
    const cnt = this.cnt;
    const emptyPrefix = this.emptyPrefix;
    emptyPrefix[0] = 0;
    for (let i = 0; i < n; i++) emptyPrefix[i + 1] = emptyPrefix[i] + (cells[i] === EMPTY ? 1 : 0);
    cnt.fill(0, 0, (n + 1) * S);
    cnt[0] = 1;
    for (let i = 1; i <= n; i++) {
      cnt[i * S] = cells[i - 1] !== FILLED ? cnt[(i - 1) * S] : 0;
      for (let j = 1; j <= k; j++) {
        let total = cells[i - 1] !== FILLED ? cnt[(i - 1) * S + j] : 0;
        const s = i - clue[j - 1];
        if (s >= 0 && emptyPrefix[s + clue[j - 1]] - emptyPrefix[s] === 0) {
          // Block j-1 occupies [s..i); the cell before it is its separator.
          if (s === 0) {
            if (j === 1) total = Math.min(COUNT_CAP, total + 1);
          } else if (cells[s - 1] !== FILLED) {
            total = Math.min(COUNT_CAP, total + cnt[(s - 1) * S + j - 1]);
          }
        }
        cnt[i * S + j] = total;
      }
    }
    return cnt[n * S + k];
  }

  /** Propagate exact line solves over the dirty lines until none are left. */
  propagate(initRows: number[], initCols: number[]): boolean {
    const rowDirty = new Uint8Array(this.height);
    const colDirty = new Uint8Array(this.width);
    const rowQ = initRows.slice();
    const colQ = initCols.slice();
    for (const y of rowQ) rowDirty[y] = 1;
    for (const x of colQ) colDirty[x] = 1;
    let ri = 0;
    let ci = 0;
    while (ri < rowQ.length || ci < colQ.length) {
      while (ri < rowQ.length) {
        const y = rowQ[ri++];
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        if (++this.lineSolves > MAX_LINE_SOLVES_PER_PUZZLE) return false;
        const cells = this.grid.subarray(y * this.width, (y + 1) * this.width);
        this.rowBefore.set(cells);
        const r = this.solveLine(this.rows[y], cells, this.width);
        if (r < 0) return false;
        this.unknowns -= r;
        if (r > 0) {
          for (let x = 0; x < this.width; x++) {
            if (cells[x] !== this.rowBefore[x] && !colDirty[x]) {
              colDirty[x] = 1;
              colQ.push(x);
            }
          }
        }
      }
      while (ci < colQ.length) {
        const x = colQ[ci++];
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        if (++this.lineSolves > MAX_LINE_SOLVES_PER_PUZZLE) return false;
        const cells = this.colBuf;
        for (let y = 0; y < this.height; y++) cells[y] = this.grid[y * this.width + x];
        this.colBefore.set(cells.subarray(0, this.height));
        const r = this.solveLine(this.cols[x], cells, this.height);
        if (r < 0) return false;
        this.unknowns -= r;
        if (r > 0) {
          for (let y = 0; y < this.height; y++) {
            if (cells[y] !== this.colBefore[y]) {
              this.grid[y * this.width + x] = cells[y];
              if (!rowDirty[y]) {
                rowDirty[y] = 1;
                rowQ.push(y);
              }
            }
          }
        }
      }
    }
    return true;
  }

  /**
   * Enumerate the valid completions of a line (at most `cap`), each as a full
   * cell array. A completion places every block with at least one empty cell
   * between blocks, consistent with the cells already known.
   */
  lineCompletions(clue: Clue, cells: Int8Array, n: number, cap: number): Int8Array[] {
    const out: Int8Array[] = [];
    const cur = new Int8Array(n).fill(EMPTY);
    const rec = (bi: number, pos: number): void => {
      if (out.length >= cap) return;
      if (bi === clue.length) {
        for (let i = pos; i < n; i++) {
          if (cells[i] === FILLED) return;
          cur[i] = EMPTY;
        }
        out.push(cur.slice());
        return;
      }
      const len = clue[bi];
      for (let st = pos; st + len <= n; st++) {
        let ok = true;
        for (let i = pos; i < st; i++) {
          if (cells[i] === FILLED) {
            ok = false;
            break;
          }
        }
        if (!ok) break;
        for (let i = st; i < st + len; i++) {
          if (cells[i] === EMPTY) {
            ok = false;
            break;
          }
        }
        if (!ok) {
          if (cells[st] === FILLED) break;
          continue;
        }
        const e = st + len;
        if (bi + 1 < clue.length) {
          if (e >= n || cells[e] === FILLED) {
            if (cells[st] === FILLED) break;
            continue;
          }
        }
        for (let i = pos; i < st; i++) cur[i] = EMPTY;
        for (let i = st; i < e; i++) cur[i] = FILLED;
        if (e < n) cur[e] = EMPTY;
        // Last block: the tail starts at e (no separator cell to skip), so the
        // leaf still checks cell e; otherwise e is the separator, already
        // verified not filled, and the next block starts after it.
        rec(bi + 1, bi + 1 === clue.length ? e : e + 1);
        if (out.length >= cap) return;
      }
    };
    rec(0, 0);
    return out;
  }

  /**
   * Find the line (row or column) with the fewest completions in [2, cap]:
   * {isRow, index, completions}. Null when no line qualifies.
   */
  pickBranchLine(cap: number): { isRow: boolean; index: number; completions: Int8Array[] } | null {
    let best: { isRow: boolean; index: number; completions: Int8Array[] } | null = null;
    const consider = (isRow: boolean, index: number, clue: Clue, cells: Int8Array, n: number) => {
      let unknown = false;
      for (let i = 0; i < n; i++) {
        if (cells[i] === UNKNOWN) {
          unknown = true;
          break;
        }
      }
      if (!unknown) return false;
      const c = this.countLineCompletions(clue, cells, n);
      if (c >= 2 && c <= cap && (!best || c < best.completions.length)) {
        best = { isRow, index, completions: this.lineCompletions(clue, cells, n, cap) };
        return best.completions.length === 2;
      }
      return false;
    };
    for (let y = 0; y < this.height; y++) {
      if (consider(true, y, this.rows[y], this.grid.subarray(y * this.width, (y + 1) * this.width), this.width)) break;
    }
    if (!best || best.completions.length > 2) {
      for (let x = 0; x < this.width; x++) {
        for (let y = 0; y < this.height; y++) this.colBuf[y] = this.grid[y * this.width + x];
        if (consider(false, x, this.cols[x], this.colBuf, this.height)) break;
      }
    }
    return best;
  }

  /** Pick the unknown cell on the most constrained row (fewest completions). */
  pickBranchCell(): number {
    // Shortlist the rows with the fewest unknown cells, then count completions.
    let best: { idx: number; count: number } | null = null;
    const ranked: { y: number; u: number }[] = [];
    for (let y = 0; y < this.height; y++) {
      let u = 0;
      for (let x = 0; x < this.width; x++) {
        if (this.grid[y * this.width + x] === UNKNOWN) u++;
      }
      if (u > 0) ranked.push({ y, u });
    }
    ranked.sort((a, b) => a.u - b.u);
    for (const { y } of ranked.slice(0, 3)) {
      const cells = this.grid.subarray(y * this.width, (y + 1) * this.width);
      const c = this.countLineCompletions(this.rows[y], cells, this.width);
      if (c > 1 && (!best || c < best.count)) {
        let idx = -1;
        for (let x = 0; x < this.width; x++) {
          if (cells[x] === UNKNOWN) {
            idx = y * this.width + x;
            break;
          }
        }
        best = { idx, count: c };
        if (c === 2) break;
      }
    }
    if (best) return best.idx;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) return i;
    return -1;
  }

  /** Depth-first search; the grid is at a fixed point on entry. */
  searchRec(): Int8Array | null {
    if (this.unknowns === 0) return this.grid;
    if (++this.nodes > MAX_SEARCH_NODES_PER_PUZZLE) return null;
    // Branch on a whole line: fix the line to one of its few completions.
    // One fixed line cascades much further than one fixed cell.
    const line = this.pickBranchLine(24);
    if (line) {
      const saved = this.grid.slice();
      const savedUnknowns = this.unknowns;
      for (const completion of line.completions) {
        this.grid.set(saved);
        this.unknowns = savedUnknowns;
        if (line.isRow) {
          const y = line.index;
          const dirtyCols: number[] = [];
          for (let x = 0; x < this.width; x++) {
            if (this.grid[y * this.width + x] === UNKNOWN) {
              this.unknowns--;
              dirtyCols.push(x);
            }
            this.grid[y * this.width + x] = completion[x];
          }
          if (this.propagate([], dirtyCols)) {
            if (this.unknowns === 0) return this.grid;
            const found = this.searchRec();
            if (found) return found;
          }
        } else {
          const x = line.index;
          const dirtyRows: number[] = [];
          for (let y = 0; y < this.height; y++) {
            if (this.grid[y * this.width + x] === UNKNOWN) {
              this.unknowns--;
              dirtyRows.push(y);
            }
            this.grid[y * this.width + x] = completion[y];
          }
          if (this.propagate(dirtyRows, [])) {
            if (this.unknowns === 0) return this.grid;
            const found = this.searchRec();
            if (found) return found;
          }
        }
      }
      this.grid.set(saved);
      this.unknowns = savedUnknowns;
      return null;
    }
    const idx = this.pickBranchCell();
    if (idx < 0) return null;
    const y = Math.floor(idx / this.width);
    const x = idx % this.width;
    const saved = this.grid.slice();
    const savedUnknowns = this.unknowns;
    for (const value of [FILLED, EMPTY]) {
      this.grid.set(saved);
      this.unknowns = savedUnknowns;
      this.grid[idx] = value;
      this.unknowns--;
      if (this.propagate([y], [x])) {
        if (this.unknowns === 0) return this.grid;
        const found = this.searchRec();
        if (found) return found;
      }
    }
    this.grid.set(saved);
    this.unknowns = savedUnknowns;
    return null;
  }

  solve(): Int8Array {
    const allRows = Array.from({ length: this.height }, (_, i) => i);
    const allCols = Array.from({ length: this.width }, (_, i) => i);
    if (!this.propagate(allRows, allCols)) return this.grid;
    if (this.unknowns === 0) return this.grid;
    return this.searchRec() ?? this.grid;
  }
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const grid = solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
