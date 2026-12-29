// One shared value network ranks the legal squares. Minimax only plays the reference side.
import { mulberry32 } from 'microbot';

const lines = [
  [0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6],
  [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6],
];
const cells = Array.from({ length: 9 }, (_, i) => i);
const through = cells.map((cell) => lines.filter((line) => line.includes(cell)));
const won = (b, move) => through[move].some((line) => line.every((i) => b[i] === b[move]));
const memo = new Map();

// Return every optimal response so seeded opponents can break ties differently.
export function solve(board, side) {
  const key = board.join('') + '/' + side;
  if (memo.has(key)) return memo.get(key);
  let value = -2;
  const moves = [];
  for (const i of cells) {
    if (board[i]) continue;
    board[i] = side;
    const score = won(board, i) ? 1 : 0 - solve(board, -side).value;
    board[i] = 0;
    if (score > value) {
      value = score;
      moves.length = 0;
    }
    if (score === value) moves.push(i);
  }
  const result = { value: moves.length ? value : 0, moves };
  memo.set(key, result);
  return result;
}

// Each line through an empty square contains two other cells. Count their patterns.
export function observe(board, move, side) {
  const counts = new Array(6).fill(0);
  for (const line of through[move]) {
    let mine = 0, theirs = 0;
    for (const i of line) {
      if (board[i] === side) mine++;
      if (board[i] === -side) theirs++;
    }
    const index = mine && theirs ? 5 : mine ? mine : theirs ? theirs + 2 : 0;
    counts[index]++;
  }
  return { counts };
}

export const tictactoe = {
  name: 'tictactoe',
  reference: 'Minimax',
  decide({ board, side }, infer) {
    if (!infer) return solve(board, side).moves[0];
    let best = -Infinity, move;
    for (const i of cells) {
      if (board[i]) continue;
      const value = infer(observe(board, i, side))[0];
      if (value > best) {
        best = value;
        move = i;
      }
    }
    return move;
  },
  schema: [{ path: 'counts', type: 'vector', length: 6, scale: 4 }],
  outputDim: 1,
  goals: { points: 'max' },
  // No recurrence between candidate squares. Their enumeration order carries no information.
  budget: {
    multiStep: false, scoreTolerance: 0.02, studyGenerations: 20, trainGenerations: 50, popSize: 10, lr: 0.025,
    evalSeeds: Array.from({ length: 32 }, (_, i) => 50000 + i),
  },
  trials: 128,
  pass: (bot) => bot.perfectDraws >= 0.8 && bot.randomWins >= 0.9,
  play(seed, infer, { capture } = {}) {
    // Play both ways around against both opponents. Tie-breaking is independent of the opponent RNG.
    let perfectDraws = 0, randomWins = 0, points = 0;
    for (const us of [1, -1]) {
      for (const perfect of [true, false]) {
        const rng = mulberry32(seed * 4 + (us === 1 ? 2 : 0) + Number(perfect));
        const board = new Array(9).fill(0);
        for (let turn = 0; turn < 9; turn++) {
          const side = turn % 2 ? -1 : 1;
          let move;
          if (side === us) {
            capture?.({ board: board.slice(), side });
            move = this.decide({ board, side }, infer);
          } else {
            const options = perfect ? solve(board, side).moves : cells.filter((i) => !board[i]);
            move = options[Math.floor(rng() * options.length)];
          }
          board[move] = side;
          if (won(board, move)) {
            if (us === side) {
              points++;
              if (!perfect) randomWins++;
            }
            break;
          }
          if (turn === 8) {
            points += 0.5;
            if (perfect) perfectDraws++;
          }
        }
      }
    }
    return { points: points / 4, perfectDraws: perfectDraws / 2, randomWins: randomWins / 2 };
  },
};
