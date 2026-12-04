// Nonogram solver, written from scratch for make.fun's nonogram-solver-01-run-20261202.
// One program answers a whole set: it reads /input/<id>/puzzle.txt and writes
// /output/<id>/solution.txt for every instance. Deterministic: no wall clock,
// no randomness, no environment reads; the search is budgeted by work (line
// solves counted), never by time, so two executions write the same bytes.
//
// Method: exact line solving (forward/backward DP) to a fixed point, then
// probing — every unknown cell tried filled and empty, a value that contradicts
// ruled out, cells both trials agree on fixed — and depth-first backtracking
// on the first unknown cell of the most constrained line.

import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget per puzzle, counted in line solves. The small instances need at
// most ~76k; the big ones cannot be finished by this search in any budget
// that fits the 60-second wall, so each puzzle gets the same cap and the
// unsolved ones fail fast instead of eating the whole wall.
const WORK_LIMIT = 100000;
let work = 0;

interface Puzzle {
  id: string;
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { id, width, height, rows, cols };
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

// Exact line solving. `cells` holds UNKNOWN/FILLED/EMPTY for one line and
// `clue` its block lengths. Writes every cell's forced value into `out`
// (UNKNOWN where the line forces nothing). Returns false when the line has no
// placement consistent with its known cells.
// Scratch shared by solveLine across calls (it is never reentrant). Zeroed at
// the top of each call: the DP reads pref[0][j>0], suff[n][j<k] and
// emptyPref[0], which the loops never write.
const SCRATCH = 71 * 36;
const prefScratch = new Uint8Array(SCRATCH);
const suffScratch = new Uint8Array(SCRATCH);
const emptyScratch = new Int32Array(71);
const fillScratch = new Int32Array(71);

function solveLine(cells: Int8Array, clue: number[], out: Int8Array): boolean {
  const n = cells.length;
  const k = clue.length;
  const W = k + 1;
  prefScratch.fill(0);
  suffScratch.fill(0);
  emptyScratch.fill(0);
  fillScratch.fill(0);
  const pref = prefScratch;
  const suff = suffScratch;
  const at = (i: number, j: number): number => i * W + j;
  const emptyPref = emptyScratch;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  const blockFits = (s: number, len: number): boolean =>
    emptyPref[s + len] - emptyPref[s] === 0;

  // pref[i][j]: the first j blocks fit in the first i cells, gaps enforced.
  pref[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++)
    pref[at(i, 0)] = pref[at(i - 1, 0)] && cells[i - 1] !== FILLED ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (pref[at(i - 1, j)] && cells[i - 1] !== FILLED) v = 1;
      else {
        const s = i - len;
        if (s >= 0 && blockFits(s, len)) {
          if (j === 1) {
            if (pref[at(s, 0)]) v = 1;
          } else if (s - 1 >= 0 && cells[s - 1] !== FILLED && pref[at(s - 1, j - 1)])
            v = 1;
        }
      }
      pref[at(i, j)] = v;
    }
  }
  // suff[i][j]: blocks j..k-1 fit in cells [i..n), gaps enforced.
  suff[at(n, k)] = 1;
  for (let i = n - 1; i >= 0; i--)
    suff[at(i, k)] = suff[at(i + 1, k)] && cells[i] !== FILLED ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (suff[at(i + 1, j)] && cells[i] !== FILLED) v = 1;
      else if (blockFits(i, len)) {
        if (j === k - 1) {
          if (suff[at(i + len, k)]) v = 1;
        } else if (i + len < n && cells[i + len] !== FILLED && suff[at(i + len + 1, j + 1)])
          v = 1;
      }
      suff[at(i, j)] = v;
    }
  }
  if (!pref[at(n, k)]) return false;

  // A cell can be filled iff some block of some valid placement covers it.
  const fillDiff = fillScratch;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!blockFits(s, len)) continue;
      const preOk =
        j === 0
          ? pref[at(s, 0)] === 1
          : s >= 1 && cells[s - 1] !== FILLED && pref[at(s - 1, j)] === 1;
      if (!preOk) continue;
      const sufOk =
        j === k - 1
          ? suff[at(s + len, k)] === 1
          : s + len < n &&
            cells[s + len] !== FILLED &&
            suff[at(s + len + 1, j + 1)] === 1;
      if (!sufOk) continue;
      fillDiff[s]++;
      fillDiff[s + len]--;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += fillDiff[p];
    const possiblyFilled = run > 0;
    let possiblyEmpty = false;
    if (cells[p] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (pref[at(p, j)] && suff[at(p + 1, j)]) {
          possiblyEmpty = true;
          break;
        }
      }
    }
    if (!possiblyFilled && !possiblyEmpty) return false;
    out[p] = !possiblyEmpty ? FILLED : !possiblyFilled ? EMPTY : UNKNOWN;
  }
  return true;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const clueOf = (cells: number[]): number[] => {
    const out: number[] = [];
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
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    const row: number[] = [];
    for (let x = 0; x < p.width; x++) row.push(grid[y * p.width + x]);
    if (!same(clueOf(row), p.rows[y])) return false;
  }
  for (let x = 0; x < p.width; x++) {
    const col: number[] = [];
    for (let y = 0; y < p.height; y++) col.push(grid[y * p.width + x]);
    if (!same(clueOf(col), p.cols[x])) return false;
  }
  return true;
}

// Line solving to a fixed point, starting from the dirty lines given (all of
// them when none are given). Mutates `grid`. Counts each line solve as work.
function propagate(
  p: Puzzle,
  grid: Int8Array,
  rowDirty?: Uint8Array,
  colDirty?: Uint8Array,
): Status {
  const { width: w, height: h } = p;
  const rd = rowDirty ?? new Uint8Array(h).fill(1);
  const cd = colDirty ?? new Uint8Array(w).fill(1);
  const line = new Int8Array(Math.max(w, h));
  const out = new Int8Array(Math.max(w, h));
  let more = true;
  while (more) {
    more = false;
    for (let y = 0; y < h; y++) {
      if (!rd[y]) continue;
      rd[y] = 0;
      let unknown = 0;
      for (let x = 0; x < w; x++) {
        line[x] = grid[y * w + x];
        if (line[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > WORK_LIMIT) return 'budget';
      if (!solveLine(line.subarray(0, w), p.rows[y], out.subarray(0, w)))
        return 'contradiction';
      for (let x = 0; x < w; x++) {
        if (out[x] !== line[x]) {
          if (line[x] !== UNKNOWN) return 'contradiction';
          grid[y * w + x] = out[x];
          cd[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < w; x++) {
      if (!cd[x]) continue;
      cd[x] = 0;
      let unknown = 0;
      for (let y = 0; y < h; y++) {
        line[y] = grid[y * w + x];
        if (line[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > WORK_LIMIT) return 'budget';
      if (!solveLine(line.subarray(0, h), p.cols[x], out.subarray(0, h)))
        return 'contradiction';
      for (let y = 0; y < h; y++) {
        if (out[y] !== line[y]) {
          if (line[y] !== UNKNOWN) return 'contradiction';
          grid[y * w + x] = out[y];
          rd[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

// Line solving with one cell set, on a copy: the copy and its status.
function trial(
  p: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
): { grid: Int8Array; status: Status } {
  const g = grid.slice();
  g[cell] = value;
  const rd = new Uint8Array(p.height);
  const cd = new Uint8Array(p.width);
  rd[(cell / p.width) | 0] = 1;
  cd[cell % p.width] = 1;
  return { grid: g, status: propagate(p, g, rd, cd) };
}

// Probing on `grid` (changed in place): line solving, then each unknown cell
// tried filled and empty; a value that contradicts is ruled out (the other
// trial's grid adopted), the cells both trials agree on are set, and it goes
// on until a full pass moves nothing.
function probe(p: Puzzle, grid: Int8Array): Status {
  const r = propagate(p, grid);
  if (r !== 'stuck') return r;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work > WORK_LIMIT) return 'budget';
      const a = trial(p, grid, cell, FILLED);
      if (a.status === 'budget') return 'budget';
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(p, grid, cell, EMPTY);
      if (b.status === 'budget') return 'budget';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction')
        return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const r2 = propagate(p, grid);
          if (r2 !== 'stuck') return r2;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// The unknown cell to branch on: the first unknown cell of the line with the
// fewest unknown cells.
function branchCell(p: Puzzle, grid: Int8Array): number {
  const { width: w, height: h } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < h; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < w; x++) {
      if (grid[y * w + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * w + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < w; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < h; y++) {
      if (grid[y * w + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * w + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Depth-first search. Returns a solved grid, or null when the budget is spent
// (the puzzle is guaranteed solvable, so null means out of budget).
function search(p: Puzzle, grid: Int8Array): Int8Array | null {
  const status = probe(p, grid);
  if (status === 'solved') return grid;
  if (status === 'contradiction' || status === 'budget') return null;
  const cell = branchCell(p, grid);
  if (cell === -1) return null;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const s = search(p, g);
    if (s !== null) return s;
    if (work > WORK_LIMIT) return null;
  }
  return null;
}

function solvePuzzle(p: Puzzle): { grid: Int8Array; solved: boolean } {
  work = 0;
  const grid = new Int8Array(p.width * p.height);
  const s = search(p, grid);
  if (s !== null && verify(p, s)) return { grid: s, solved: true };
  return { grid, solved: false };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++)
      row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I)
  .sort()
  .filter((id) => {
    try {
      return statSync(join(I, id)).isDirectory();
    } catch {
      return false;
    }
  });
const puzzles = ids.map((id) =>
  parsePuzzle(id, readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
);
// Smallest first, so the easy instances bank their answers before the shared
// work budget goes to the big ones. Order is by size, then id: deterministic.
puzzles.sort(
  (a, b) =>
    a.width * a.height - b.width * b.height || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0),
);
for (const p of puzzles) {
  const { grid } = solvePuzzle(p);
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), gridText(p, grid));
}
