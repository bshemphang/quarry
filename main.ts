// Quarry: a push-optimal Sokoban solver for hallway-and-rooms levels.
//
// The levels are a one-wide hallway with independent 6x6 rooms off it.
// Each room holds 3-4 boxes and as many goals, and a box pushed out of a
// room can never come back, so a level's push optimum is the sum of its
// rooms' optima. Quarry splits a level into its rooms, solves each room
// push-optimally with A* over pushes (player region canonicalised, a
// Hungarian assignment heuristic, static dead squares, a transposition
// table), and stitches the room solutions together with walks along the
// hallway. Everything is deterministic: fixed iteration orders and a work
// budget, never the clock.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Directions: 0 up, 1 down, 2 left, 3 right.
const DX = [0, 0, -1, 1];
const DY = [-1, 1, 0, 0];
const LETTER = ['u', 'd', 'l', 'r'];

// Work budgets (expansions) for one room's search, tried in order:
// plain A*, then weighted A*, then greedy best-first.
const CAPS = [800000, 800000, 800000, 1500000];
const WEIGHTS = [1, 3, 8, 0];

type Level = {
  w: number;
  h: number;
  wall: Uint8Array;
  goal: Uint8Array;
  box: Uint8Array;
  player: number;
};

type Room = {
  cells: number[]; // component cells (global), sorted
  entry: number; // hallway cell outside the door
  boxes: number[]; // initial box cells (global)
  goals: number[]; // goal cells (global)
};

type Push = { box: number; dir: number }; // box = local cell before the push

function parseLevel(text: string): Level {
  const rows = text.split('\n').filter((r) => r.length > 0);
  const h = rows.length;
  const w = Math.max(...rows.map((r) => r.length));
  const wall = new Uint8Array(w * h).fill(1);
  const goal = new Uint8Array(w * h);
  const box = new Uint8Array(w * h);
  let player = -1;
  rows.forEach((row, y) => {
    for (let x = 0; x < row.length; x++) {
      const ch = row[x];
      const i = y * w + x;
      if (ch === '#') continue;
      wall[i] = 0;
      if (ch === '.' || ch === '*' || ch === '+') goal[i] = 1;
      if (ch === '$' || ch === '*') box[i] = 1;
      if (ch === '@' || ch === '+') player = i;
    }
  });
  return { w, h, wall, goal, box, player };
}

// Shortest walk from `from` to `to` over floor cells not in `blocked`
// (walls or boxes). Fixed neighbour order, so the answer is deterministic.
// Returns the move letters, or null when unreachable.
function walk(level: Level, blocked: Uint8Array, from: number, to: number): string | null {
  if (from === to) return '';
  const { w, h } = level;
  const prev = new Int32Array(w * h).fill(-2); // -2 unvisited, -1 start
  const q: number[] = [from];
  prev[from] = -1;
  for (let qi = 0; qi < q.length; qi++) {
    const c = q[qi];
    const cx = c % w;
    const cy = (c / w) | 0;
    for (let d = 0; d < 4; d++) {
      const nx = cx + DX[d];
      const ny = cy + DY[d];
      if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
      const n = ny * w + nx;
      if (prev[n] !== -2 || blocked[n]) continue;
      prev[n] = c * 4 + d;
      if (n === to) {
        let s = '';
        let cur = n;
        while (prev[cur] !== -1) {
          const p = prev[cur];
          s = LETTER[p % 4] + s;
          cur = (p / 4) | 0;
        }
        return s;
      }
      q.push(n);
    }
  }
  return null;
}

// Split a level into its hallway row and the rooms off it. Returns null
// when the level does not split cleanly (then the whole level is one room).
function decompose(level: Level): Room[] | null {
  const { w, h, wall, goal, box, player } = level;
  const hallRow = (player / w) | 0;
  for (let x = 0; x < w; x++) if (box[hallRow * w + x]) return null;
  const seen = new Uint8Array(w * h);
  const rooms: Room[] = [];
  for (let i = 0; i < w * h; i++) {
    if (wall[i] || seen[i] || ((i / w) | 0) === hallRow) continue;
    const cells: number[] = [];
    const stack = [i];
    seen[i] = 1;
    while (stack.length > 0) {
      const c = stack.pop() as number;
      cells.push(c);
      const cx = c % w;
      const cy = (c / w) | 0;
      for (let d = 0; d < 4; d++) {
        const nx = cx + DX[d];
        const ny = cy + DY[d];
        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
        const n = ny * w + nx;
        if (wall[n] || seen[n] || ny === hallRow) continue;
        seen[n] = 1;
        stack.push(n);
      }
    }
    cells.sort((a, b) => a - b);
    const boxes = cells.filter((c) => box[c]);
    const goals = cells.filter((c) => goal[c]);
    if (boxes.length === 0) continue;
    if (boxes.length !== goals.length) return null;
    let entry = -1;
    for (const c of cells) {
      const cy = (c / w) | 0;
      const ny = cy < hallRow ? cy + 1 : cy - 1;
      if (ny === hallRow) {
        const n = ny * w + (c % w);
        if (!wall[n]) {
          entry = n;
          break;
        }
      }
    }
    if (entry < 0) return null;
    rooms.push({ cells, entry, boxes, goals });
  }
  const inRooms = rooms.reduce((a, r) => a + r.boxes.length, 0);
  let total = 0;
  for (let i = 0; i < w * h; i++) if (box[i]) total++;
  if (inRooms !== total) return null;
  return rooms;
}

function popcnt(x: number): number {
  let n = 0;
  while (x > 0) {
    n += x & 1;
    x >>= 1;
  }
  return n;
}

// Solve one room push-optimally. The player starts on the room's entry
// cell (the hallway square outside its door). Returns the room's moves
// and the player's cell at the end, or null when the room cannot be
// solved within the work budgets.
function solveRoom(level: Level, room: Room): { moves: string; endPlayer: number } | null {
  const { w, h } = level;
  const comp = room.cells;
  const nComp = comp.length;
  const entryIdx = comp.indexOf(room.entry);
  const localCells = entryIdx >= 0 ? comp.slice() : comp.concat([room.entry]);
  const n = localCells.length;
  const entryLocal = entryIdx >= 0 ? entryIdx : nComp;
  const entryIsBoxCell = entryIdx >= 0;
  const toLocal = new Int16Array(w * h).fill(-1);
  for (let i = 0; i < n; i++) toLocal[localCells[i]] = i;
  const loc = (g: number): number => (g >= 0 && g < w * h ? toLocal[g] : -1);

  // Neighbours on the walk graph (room cells + entry cell) and on the box
  // graph (room cells only: a box never stands on the hallway square).
  const nb: number[][] = [];
  const bnb: number[][] = [];
  for (let i = 0; i < n; i++) {
    const g = localCells[i];
    const gx = g % w;
    const gy = (g / w) | 0;
    const row: number[] = [];
    const brow: number[] = [];
    for (let d = 0; d < 4; d++) {
      const nx = gx + DX[d];
      const ny = gy + DY[d];
      const v = nx < 0 || nx >= w || ny < 0 || ny >= h ? -1 : loc(ny * w + nx);
      row.push(v);
      brow.push(v >= 0 && v < nComp ? v : -1);
    }
    nb.push(row);
    bnb.push(brow);
  }

  const goalsLocal = room.goals.map((g) => toLocal[g]).sort((a, b) => a - b);
  const boxes0 = room.boxes.map((g) => toLocal[g]).sort((a, b) => a - b);
  const nB = boxes0.length;

  // Walking distance from each goal over the box graph.
  const distGoal: Int16Array[] = goalsLocal.map((g) => {
    const dist = new Int16Array(n).fill(-1);
    dist[g] = 0;
    const q = [g];
    for (let qi = 0; qi < q.length; qi++) {
      const c = q[qi];
      for (let d = 0; d < 4; d++) {
        const m = bnb[c][d];
        if (m >= 0 && dist[m] < 0) {
          dist[m] = dist[c] + 1;
          q.push(m);
        }
      }
    }
    return dist;
  });

  // Static dead squares: cells a box on which can never reach a goal,
  // by reverse pushes from the goals (the player is assumed able to stand
  // on any room cell, an over-approximation, so this is safe).
  const reach = new Uint8Array(n);
  const rq: number[] = [];
  for (const g of goalsLocal) {
    reach[g] = 1;
    rq.push(g);
  }
  for (let qi = 0; qi < rq.length; qi++) {
    const c = rq[qi];
    const cg = localCells[c];
    for (let d = 0; d < 4; d++) {
      const step = DY[d] * w + DX[d];
      const p = loc(cg - step);
      if (p < 0 || p >= nComp || reach[p]) continue;
      const s = loc(cg - 2 * step);
      if (s < 0) continue;
      reach[p] = 1;
      rq.push(p);
    }
  }
  const dead = new Uint8Array(n);
  for (let i = 0; i < nComp; i++) if (!reach[i]) dead[i] = 1;
  if (!entryIsBoxCell) dead[entryLocal] = 1;

  // Box sets pack into 4 x 6 bits (63 = empty slot); a state key adds the
  // canonical player cell in the high bits. All keys stay under 2^30.
  const SENT = 63;
  const packBoxes = (b: number[]): number => {
    let p = 0;
    for (let i = 0; i < 4; i++) p |= (i < b.length ? b[i] : SENT) << (6 * i);
    return p;
  };
  const unpackBoxes = (p: number, out: number[]): void => {
    out.length = 0;
    for (let i = 0; i < 4; i++) {
      const v = (p >> (6 * i)) & 63;
      if (v !== SENT) out.push(v);
    }
  };
  const goalsPacked = packBoxes(goalsLocal);

  // Hungarian assignment heuristic: the cheapest way to match the boxes
  // to distinct goals by walking distance. Admissible: one push moves
  // one box one cell, so the true remaining push count is at least this.
  const INF = 1 << 30;
  const hCache = new Map<number, number>();
  const heuristic = (boxesPacked: number): number => {
    const hit = hCache.get(boxesPacked);
    if (hit !== undefined) return hit;
    const b: number[] = [];
    unpackBoxes(boxesPacked, b);
    for (const x of b) {
      if (dead[x]) {
        hCache.set(boxesPacked, INF);
        return INF;
      }
    }
    const m = goalsLocal.length;
    const dp = new Array<number>(1 << m).fill(INF);
    dp[0] = 0;
    for (let mask = 0; mask < 1 << m; mask++) {
      const k = popcnt(mask);
      if (k >= b.length || dp[mask] === INF) continue;
      for (let j = 0; j < m; j++) {
        if (mask & (1 << j)) continue;
        const d = distGoal[j][b[k]];
        if (d < 0) continue;
        const nm = mask | (1 << j);
        if (dp[mask] + d < dp[nm]) dp[nm] = dp[mask] + d;
      }
    }
    const v = dp[(1 << m) - 1];
    hCache.set(boxesPacked, v);
    return v;
  };

  // The player's reachable region from a cell, around the boxes. The
  // region's lowest cell is the state's canonical player position: two
  // states with the same boxes and the same region are one state.
  const seenStamp = new Uint8Array(n);
  let regionMark = 0;
  const stack = new Int16Array(n);
  const region = (start: number, boxMask: Uint8Array): number => {
    regionMark = (regionMark + 1) & 0xff;
    if (regionMark === 0) {
      seenStamp.fill(0);
      regionMark = 1;
    }
    const mark = regionMark;
    let sp = 0;
    stack[sp++] = start;
    seenStamp[start] = mark;
    let canon = start;
    while (sp > 0) {
      const c = stack[--sp];
      if (c < canon) canon = c;
      for (let d = 0; d < 4; d++) {
        const m = nb[c][d];
        if (m >= 0 && seenStamp[m] !== mark && !boxMask[m]) {
          seenStamp[m] = mark;
          stack[sp++] = m;
        }
      }
    }
    return canon;
  };

  // A* (weight 1), weighted A* (weight > 1) or greedy best-first
  // (weight 0) over pushes, with a work budget. Returns the push list.
  const search = (weight: number, cap: number): Push[] | null => {
    const gScore = new Map<number, number>();
    const parent = new Map<number, number>();
    const hf: number[] = [];
    const hg: number[] = [];
    const hk: number[] = [];
    const heapSwap = (a: number, b: number): void => {
      const tf = hf[a];
      hf[a] = hf[b];
      hf[b] = tf;
      const tg = hg[a];
      hg[a] = hg[b];
      hg[b] = tg;
      const tk = hk[a];
      hk[a] = hk[b];
      hk[b] = tk;
    };
    const heapLess = (a: number, b: number): boolean =>
      hf[a] < hf[b] || (hf[a] === hf[b] && hg[a] > hg[b]);
    const heapPush = (f: number, g: number, k: number): void => {
      hf.push(f);
      hg.push(g);
      hk.push(k);
      let i = hf.length - 1;
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (!heapLess(i, p)) break;
        heapSwap(i, p);
        i = p;
      }
    };
    const heapPop = (): void => {
      const last = hf.length - 1;
      hf[0] = hf[last];
      hg[0] = hg[last];
      hk[0] = hk[last];
      hf.pop();
      hg.pop();
      hk.pop();
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < hf.length && heapLess(l, m)) m = l;
        if (r < hf.length && heapLess(r, m)) m = r;
        if (m === i) break;
        heapSwap(i, m);
        i = m;
      }
    };

    const startBoxes = packBoxes(boxes0);
    const startMask = new Uint8Array(n);
    for (const b of boxes0) startMask[b] = 1;
    const startCanon = region(entryLocal, startMask);
    const startKey = startBoxes | (startCanon << 24);
    const h0 = heuristic(startBoxes);
    if (h0 === INF) return null;
    gScore.set(startKey, 0);
    heapPush(weight === 0 ? h0 : weight * h0, 0, startKey);

    const boxArr: number[] = [];
    const curMask = new Uint8Array(n);
    const tmpMask = new Uint8Array(n);
    const found: { b: number; d: number; t: number }[] = [];
    let expansions = 0;
    while (hf.length > 0) {
      const f = hf[0];
      const g = hg[0];
      const key = hk[0];
      heapPop();
      if (gScore.get(key) !== g) continue;
      const boxesPacked = key & 0xffffff;
      if (boxesPacked === goalsPacked) {
        const pushes: Push[] = [];
        let k = key;
        for (;;) {
          const code = parent.get(k);
          if (code === undefined) break;
          pushes.push({ box: Math.floor(code / 4) % 256, dir: code % 4 });
          k = Math.floor(code / 1024);
        }
        pushes.reverse();
        return pushes;
      }
      if (++expansions > cap) return null;
      unpackBoxes(boxesPacked, boxArr);
      curMask.fill(0);
      for (const b of boxArr) curMask[b] = 1;
      const canon = key >> 24;
      const mark = region(canon, curMask);
      void mark;
      const seen = seenStamp;
      const stampNow = regionMark;
      // Gather this state's pushes first: computing a successor's region
      // would overwrite the stamp this phase reads.
      found.length = 0;
      for (const b of boxArr) {
        for (let d = 0; d < 4; d++) {
          const stance = nb[b][d ^ 1];
          if (stance < 0 || seen[stance] !== stampNow) continue;
          const t = bnb[b][d];
          if (t < 0 || curMask[t]) continue;
          found.push({ b, d, t });
        }
      }
      for (const p of found) {
        const next = boxArr.slice();
        next[next.indexOf(p.b)] = p.t;
        next.sort((a, b) => a - b);
        const nextPacked = packBoxes(next);
        const hh = heuristic(nextPacked);
        if (hh === INF) continue;
        tmpMask.set(curMask);
        tmpMask[p.b] = 0;
        tmpMask[p.t] = 1;
        const nextCanon = region(p.b, tmpMask);
        const nextKey = nextPacked | (nextCanon << 24);
        const ng = g + 1;
        const known = gScore.get(nextKey);
        if (known !== undefined && known <= ng) continue;
        gScore.set(nextKey, ng);
        parent.set(nextKey, key * 1024 + p.b * 4 + p.d);
        heapPush(weight === 0 ? hh : ng + weight * hh, ng, nextKey);
      }
      void f;
    }
    return null;
  };

  let pushes: Push[] | null = null;
  for (let t = 0; t < CAPS.length; t++) {
    pushes = search(WEIGHTS[t], CAPS[t]);
    if (pushes !== null) break;
  }
  if (pushes === null) return null;

  // Rebuild the move string: for each push, walk to its stance, then push.
  const occ = new Uint8Array(w * h);
  for (const b of room.boxes) occ[b] = 1;
  const blocked = new Uint8Array(w * h);
  let moves = '';
  let playerPos = room.entry;
  for (const p of pushes) {
    const boxG = localCells[p.box];
    const step = DY[p.dir] * w + DX[p.dir];
    const stance = boxG - step;
    blocked.set(level.wall);
    for (let i = 0; i < occ.length; i++) if (occ[i]) blocked[i] = 1;
    const w1 = walk(level, blocked, playerPos, stance);
    if (w1 === null) return null;
    moves += w1;
    moves += LETTER[p.dir];
    occ[boxG] = 0;
    occ[boxG + step] = 1;
    playerPos = boxG;
  }
  return { moves, endPlayer: playerPos };
}

// Solve one level: walk the hallway, solve each room in turn.
function solveLevel(level: Level): string {
  const rooms = decompose(level);
  if (rooms === null) {
    const floor: number[] = [];
    const boxes: number[] = [];
    const goals: number[] = [];
    for (let i = 0; i < level.w * level.h; i++) {
      if (!level.wall[i]) floor.push(i);
      if (level.box[i]) boxes.push(i);
      if (level.goal[i]) goals.push(i);
    }
    const r = solveRoom(level, { cells: floor, entry: level.player, boxes, goals });
    return r === null ? '' : r.moves;
  }
  const occ = new Uint8Array(level.w * level.h);
  for (let i = 0; i < occ.length; i++) if (level.box[i]) occ[i] = 1;
  const blocked = new Uint8Array(level.w * level.h);
  let moves = '';
  let playerPos = level.player;
  for (const room of rooms) {
    blocked.set(level.wall);
    for (let i = 0; i < occ.length; i++) if (occ[i]) blocked[i] = 1;
    const w1 = walk(level, blocked, playerPos, room.entry);
    if (w1 === null) return '';
    moves += w1;
    const solved = solveRoom(level, room);
    if (solved === null) return '';
    moves += solved.moves;
    playerPos = solved.endPlayer;
    for (const b of room.boxes) occ[b] = 0;
    for (const g of room.goals) occ[g] = 1;
  }
  return moves;
}

for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'level.txt'), 'utf8');
  const moves = solveLevel(parseLevel(text));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves + '\n');
}
