"""
Large-Scale N-Tuple TD(lambda) Learning for 2048
=================================================
Based on Szubert & Jaskowski (2014) n-tuple network approach.
39 tuple groups, afterstate values, TD(lambda) self-play.

This is the architecture that achieves 90%+ 2048 rate in the literature.
"""
import sys, time, math, random, json
from pathlib import Path
from collections import defaultdict

sys.stdout.reconfigure(line_buffering=True)

sys.path.insert(0, str(Path(__file__).parent))
from engine import Board, Direction, GameStatus
from n_tuple import NTupleLUT, tile_to_index, TUPLE_GROUPS

# ═══════════════════════════════════════════════
# Extended tuple groups (50+ groups)
# ═══════════════════════════════════════════════

def generate_all_tuples():
    """Generate comprehensive tuple groups covering the full board."""
    groups = []

    # --- 4-tuples ---
    # All 4 rows
    for r in range(4):
        groups.append([(r, 0), (r, 1), (r, 2), (r, 3)])
    # All 4 columns
    for c in range(4):
        groups.append([(0, c), (1, c), (2, c), (3, c)])
    # All 2x2 squares (9 positions)
    for r in range(3):
        for c in range(3):
            groups.append([(r, c), (r, c+1), (r+1, c), (r+1, c+1)])
    # Main diagonals (2)
    groups.append([(0, 0), (1, 1), (2, 2), (3, 3)])
    groups.append([(0, 3), (1, 2), (2, 1), (3, 0)])
    # "Bent" diagonals (4)
    groups.append([(0, 1), (1, 2), (2, 3), (3, 3)])
    groups.append([(1, 0), (2, 1), (3, 2), (3, 3)])
    groups.append([(0, 2), (1, 1), (2, 0), (3, 0)])
    groups.append([(1, 3), (2, 2), (3, 1), (3, 0)])

    # --- 6-tuples (snake and L patterns) ---
    # Snake patterns (8 variations)
    snakes = [
        [(3,0),(3,1),(2,1),(2,2),(1,2),(1,3)],
        [(3,3),(3,2),(2,2),(2,1),(1,1),(1,0)],
        [(0,0),(0,1),(1,1),(1,2),(2,2),(2,3)],
        [(0,3),(0,2),(1,2),(1,1),(2,1),(2,0)],
        [(3,0),(2,0),(2,1),(1,1),(1,2),(0,2)],
        [(3,3),(2,3),(2,2),(1,2),(1,1),(0,1)],
        [(0,0),(1,0),(1,1),(2,1),(2,2),(3,2)],
        [(0,3),(1,3),(1,2),(2,2),(2,1),(3,1)],
    ]
    groups.extend(snakes)

    # 6-tuple corner blocks (4)
    groups.append([(0,0),(0,1),(0,2),(1,0),(1,1),(2,0)])
    groups.append([(0,3),(0,2),(0,1),(1,3),(1,2),(2,3)])
    groups.append([(3,0),(3,1),(3,2),(2,0),(2,1),(1,0)])
    groups.append([(3,3),(3,2),(3,1),(2,3),(2,2),(1,3)])

    # 6-tuple edge strips (4)
    groups.append([(0,0),(0,1),(0,2),(0,3),(1,0),(2,0)])
    groups.append([(0,3),(0,2),(0,1),(0,0),(1,3),(2,3)])
    groups.append([(3,0),(3,1),(3,2),(3,3),(2,0),(1,0)])
    groups.append([(3,3),(3,2),(3,1),(3,0),(2,3),(1,3)])

    return groups

ALL_TUPLES = generate_all_tuples()

# ═══════════════════════════════════════════════
# Afterstate N-Tuple TD(lambda) Learner
# ═══════════════════════════════════════════════

class AfterstateNTupleLearner:
    """TD(λ) learner with afterstate values and N-tuple function approximation."""

    def __init__(self, tuple_groups=None):
        # Optimistic init: default=5000 encourages exploring novel states
        self.luts = [NTupleLUT(coords) for coords in (tuple_groups or ALL_TUPLES)]
        for lut in self.luts:
            lut.table = defaultdict(lambda: 5000.0)  # optimistic!
        self.n_groups = len(self.luts)
        self.games_played = 0

    def evaluate(self, grid):
        """V(s) for a board state (used for afterstate evaluation)."""
        return sum(lut.get(grid) for lut in self.luts)

    def get_move(self, board, epsilon=0.0):
        """Choose best move based on afterstate values.

        Afterstate: board AFTER move, BEFORE new tile spawn.
        The key insight: V(afterstate) is what we care about,
        because the tile spawn is random and same for all moves.
        """
        moves = board.get_available_moves()
        if not moves:
            return None

        # Epsilon-greedy exploration
        if random.random() < epsilon:
            return random.choice(moves)

        best_dir = moves[0]
        best_val = float('-inf')

        for d in moves:
            sim = board.clone()
            sim.move(d)
            val = self.evaluate(sim.grid)
            if val > best_val:
                best_val = val
                best_dir = d

        return best_dir

    def learn_episode(self, lr=0.001, lambd=0.7, gamma=1.0, epsilon=0.05):
        """Play one game with TD(λ) learning.

        Uses afterstate formulation:
        - Afterstate s' = board after a move (before tile spawn)
        - V(s') is estimated by N-tuple LUT
        - TD error: δ = r + V(s'_next) - V(s'_current)
        """
        board = Board.new_game()

        # Eligibility traces for each LUT
        traces = [defaultdict(float) for _ in range(self.n_groups)]

        prev_afterstate = None  # grid after last move
        prev_score = 0
        total_td_error = 0.0

        while board.status == GameStatus.PLAYING:
            # Choose move (epsilon-greedy on afterstate values)
            move = self.get_move(board, epsilon)
            if move is None:
                break

            # Apply move → get afterstate
            board.move(move)
            curr_afterstate = [row[:] for row in board.grid]
            score_gain = board.score - prev_score

            if prev_afterstate is not None:
                # TD error: r + V(current) - V(previous)
                v_prev = self.evaluate(prev_afterstate)
                v_curr = self.evaluate(curr_afterstate)
                td_error = score_gain + gamma * v_curr - v_prev

                # Update traces for previous afterstate
                for i, lut in enumerate(self.luts):
                    key = tuple(tile_to_index(prev_afterstate[r][c]) for r, c in lut.coords)
                    traces[i][key] = traces[i].get(key, 0.0) + 1.0

                # Apply TD update with eligibility traces
                alpha = lr / self.n_groups
                for i, lut in enumerate(self.luts):
                    decay_keys = []
                    for key, e in traces[i].items():
                        if abs(e) > 0.001:
                            lut.table[key] = lut.table.get(key, 0.0) + alpha * td_error * e
                            traces[i][key] = e * gamma * lambd
                        else:
                            decay_keys.append(key)
                    for key in decay_keys:
                        del traces[i][key]

                total_td_error += abs(td_error)

            prev_afterstate = curr_afterstate
            prev_score = board.score

        # Final update with terminal value (0 for lost game)
        if prev_afterstate is not None:
            v_prev = self.evaluate(prev_afterstate)
            final_score_gain = board.score - prev_score if board.status == GameStatus.PLAYING else 0
            td_error = final_score_gain - v_prev  # V(terminal) = 0

            for i, lut in enumerate(self.luts):
                key = tuple(tile_to_index(prev_afterstate[r][c]) for r, c in lut.coords)
                lut.table[key] = lut.table.get(key, 0.0) + (lr / self.n_groups) * td_error

        self.games_played += 1
        return board.score, board.max_tile, total_td_error

    def train(self, n_games, lr=0.001, lambd=0.7, epsilon_start=0.1, epsilon_end=0.01, log_interval=500):
        """Train for n_games with decaying epsilon."""
        print("N-Tuple TD(lambda) Training: {} games, {} groups".format(n_games, self.n_groups))
        print("  lr={} lambda={} eps={}->{}".format(lr, lambd, epsilon_start, epsilon_end))
        print()

        t0 = time.time()
        scores = []
        max_tiles = []
        reached_2048 = 0

        for i in range(n_games):
            # Decaying epsilon
            progress = i / max(n_games - 1, 1)
            epsilon = epsilon_start + (epsilon_end - epsilon_start) * progress

            score, max_tile, td_err = self.learn_episode(lr, lambd, epsilon=epsilon)
            scores.append(score)
            max_tiles.append(max_tile)
            if max_tile >= 2048:
                reached_2048 += 1

            if (i + 1) % log_interval == 0:
                elapsed = time.time() - t0
                avg_score = sum(scores[-log_interval:]) / log_interval
                avg_max = sum(max_tiles[-log_interval:]) / log_interval
                r2048 = sum(1 for t in max_tiles[-log_interval:] if t >= 2048)
                entries = sum(len(lut.table) for lut in self.luts)
                eta = (elapsed / (i + 1)) * (n_games - i - 1)

                bar_len = 30
                filled = int(bar_len * (i + 1) / n_games)
                bar = "#" * filled + "." * (bar_len - filled)

                print("[{}] {:6d}/{} | avg={:7.0f} max={:5.0f} 2048={}/{} | {}K entries | ETA:{:.0f}m".format(
                    bar, i+1, n_games, avg_score, avg_max, r2048, log_interval,
                    entries // 1000, eta / 60))

        elapsed = time.time() - t0
        print()
        print("Training complete: {:.0f}s ({:.1f}m)".format(elapsed, elapsed/60))
        avg_score = sum(scores) / len(scores)
        avg_max = sum(max_tiles) / len(max_tiles)
        print("Final: avg_score={:.0f} avg_max={:.0f} 2048_rate={:.1f}%".format(
            avg_score, avg_max, reached_2048/n_games*100))

        return avg_score, reached_2048/n_games*100

    def save(self, path):
        data = {
            "version": 4,
            "n_groups": self.n_groups,
            "games_played": self.games_played,
            "groups": [{"coords": lut.coords, "table": {str(k): v for k, v in lut.table.items()}}
                       for lut in self.luts],
        }
        Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding='utf-8')

    def load(self, path):
        p = Path(path)
        if not p.exists():
            return False
        data = json.loads(p.read_text(encoding='utf-8'))
        groups = data.get("groups", [])
        for i, gdata in enumerate(groups):
            if i < len(self.luts):
                self.luts[i].table = defaultdict(
                    float,
                    {tuple(map(int, k.strip("()").split(","))): v
                     for k, v in gdata["table"].items()}
                )
        self.games_played = data.get("games_played", 0)
        return True


# ═══════════════════════════════════════════════
# Strategy using the trained LUT
# ═══════════════════════════════════════════════

class AfterstateNTupleStrategy:
    """Strategy that uses trained afterstate N-Tuple values."""
    name = "NTupleTD"
    level = 5

    def __init__(self, lut_path=None):
        self.learner = AfterstateNTupleLearner()
        if lut_path:
            self.learner.load(lut_path)
        else:
            default_path = Path(__file__).parent.parent / "data" / "n_tuple_td.json"
            if default_path.exists():
                self.learner.load(str(default_path))

    def get_move(self, board):
        return self.learner.get_move(board, epsilon=0.0)


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000

    print("=" * 60)
    print("Large-Scale N-Tuple TD(lambda) Training")
    print("  Tuple groups: {}".format(len(ALL_TUPLES)))
    print("  Games: {}".format(N))
    print("=" * 60)

    learner = AfterstateNTupleLearner()
    learner.train(N, lr=0.001, lambd=0.7, epsilon_start=0.1, epsilon_end=0.01)

    save_path = Path(__file__).parent.parent / "data" / "n_tuple_td.json"
    learner.save(str(save_path))
    print("Saved to {}".format(save_path))

    # Quick test
    from arena import run_batch
    strategy = AfterstateNTupleStrategy(str(save_path))
    stats = run_batch(strategy, 20)
    r2048 = sum(1 for r in stats.results if r.max_tile >= 2048)
    print("Benchmark (20 games): avg={:.0f} 2048={}/20".format(stats.avg_score, r2048))
