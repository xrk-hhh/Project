"""
Isomorphic N-Tuple TD(lambda) Learning for 2048
===============================================
Based on moporgic/TDL2048 architecture:
- 4x6patt: 4 base 6-tuple patterns
- 8 isomorphic transformations each = 32 effective features
- Optimistic initialization + TD(lambda)
- Afterstate values

This is the architecture that achieves 57.9% 32768 rate with 3-ply search.
"""
import sys, time, math, random, json
from pathlib import Path
from collections import defaultdict

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).parent))

from engine import Board, Direction, GameStatus
from n_tuple import NTupleLUT, tile_to_index

# ═══════════════════════════════════════════════
# 8 Isomorphic Board Transformations
# ═══════════════════════════════════════════════

def iso_identity(r, c):
    return (r, c)

def iso_rot90(r, c):
    return (c, 3 - r)

def iso_rot180(r, c):
    return (3 - r, 3 - c)

def iso_rot270(r, c):
    return (3 - c, r)

def iso_mirror_h(r, c):
    return (r, 3 - c)

def iso_mirror_v(r, c):
    return (3 - r, c)

def iso_diag_main(r, c):
    return (c, r)

def iso_diag_anti(r, c):
    return (3 - c, 3 - r)

ISOMORPHISMS = [
    iso_identity, iso_rot90, iso_rot180, iso_rot270,
    iso_mirror_h, iso_mirror_v, iso_diag_main, iso_diag_anti,
]

# ═══════════════════════════════════════════════
# 4x6patt: Proven tuple patterns from TDL2048
# ═══════════════════════════════════════════════

# Board indexing (hex): 0..f, 4x4 grid
#  0  1  2  3
#  4  5  6  7
#  8  9  a  b
#  c  d  e  f

def hex_to_rc(h):
    """Convert hex index 0..f to (row, col)."""
    return (h // 4, h % 4)

def make_pattern(hex_str):
    """Convert hex string to list of (r,c) tuples."""
    return [hex_to_rc(int(c, 16)) for c in hex_str]

# 4x6patt base patterns
BASE_PATTERNS_4x6 = [
    "012345",  # Top L-shape: row0 + row1[0:2]
    "456789",  # Mid L-shape: row1 + row2[0:2]
    "012456",  # 2x3 top block
    "45689a",  # 2x3 mid block
]

# Generate all isomorphic variants for all base patterns
def generate_iso_tuples(base_patterns=None):
    """Generate all isomorphic tuple groups.
    Returns list of (base_idx, iso_idx, coords) for each group.
    All variants of the same base share one LUT.
    """
    if base_patterns is None:
        base_patterns = BASE_PATTERNS_4x6
    groups = []
    for bi, hex_str in enumerate(base_patterns):
        base_coords = make_pattern(hex_str)
        for ii, iso in enumerate(ISOMORPHISMS):
            iso_coords = [iso(r, c) for r, c in base_coords]
            # Sort coords for consistent hashing
            iso_coords.sort()
            groups.append((bi, ii, iso_coords))
    return groups

ALL_ISO_TUPLES = generate_iso_tuples()
N_BASES = len(BASE_PATTERNS_4x6)
N_ISOS = len(ISOMORPHISMS)


# ═══════════════════════════════════════════════
# Isomorphic N-Tuple Learner
# ═══════════════════════════════════════════════

class IsoNTupleLearner:
    """TD(lambda) learner with isomorphic weight sharing."""

    def __init__(self, base_patterns=None):
        base_patterns = base_patterns or BASE_PATTERNS_4x6
        self.n_bases = len(base_patterns)
        self.n_isos = len(ISOMORPHISMS)
        # One LUT per base pattern, shared across all 8 isomorphisms
        self.luts = [NTupleLUT([(0,0)]) for _ in range(self.n_bases)]
        # Override with shared LUTs, optimistic init = 100000
        for lut in self.luts:
            lut.table = defaultdict(lambda: 100000.0)
        # Pre-compute iso tuples
        self.iso_tuples = generate_iso_tuples(base_patterns)
        self.games_played = 0

    def _make_grid_key(self, grid, coords):
        """Make LUT key for given grid and coordinates (sorted coords)."""
        return tuple(tile_to_index(grid[r][c]) for r, c in coords)

    def evaluate(self, grid):
        """V(s) for a board state using isomorphic weight sharing."""
        total = 0.0
        for bi, ii, coords in self.iso_tuples:
            key = self._make_grid_key(grid, coords)
            total += self.luts[bi].table.get(key, 100000.0)
        return total / (self.n_isos * self.n_bases)  # Average per-feature

    def get_move(self, board, epsilon=0.0):
        """Choose best move by afterstate value."""
        moves = board.get_available_moves()
        if not moves:
            return None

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

    def learn_episode(self, lr=0.1, lambd=0.7, epsilon=0.05):
        """Play one game with TD(lambda) learning on afterstates.

        Uses isomorphic weight sharing: each update affects all 8 views.
        Learning rate is divided by n_isos * n_bases.
        """
        board = Board.new_game()
        traces = [defaultdict(float) for _ in range(self.n_bases)]
        prev_afterstate = None
        prev_score = 0

        while board.status == GameStatus.PLAYING:
            move = self.get_move(board, epsilon)
            if move is None:
                break

            board.move(move)
            curr_afterstate = [row[:] for row in board.grid]
            score_gain = board.score - prev_score

            if prev_afterstate is not None:
                v_prev = self.evaluate(prev_afterstate)
                v_curr = self.evaluate(curr_afterstate)
                td_error = score_gain + v_curr - v_prev

                # Accumulate traces for all isomorphic views of prev_afterstate
                for bi, ii, coords in self.iso_tuples:
                    key = self._make_grid_key(prev_afterstate, coords)
                    traces[bi][key] = traces[bi].get(key, 0.0) + 1.0

                # Apply update with eligibility traces
                alpha = lr / (self.n_bases * self.n_isos)
                for bi in range(self.n_bases):
                    to_delete = []
                    for key, e in traces[bi].items():
                        if abs(e) > 0.001:
                            self.luts[bi].table[key] = (
                                self.luts[bi].table.get(key, 100000.0) + alpha * td_error * e
                            )
                            traces[bi][key] = e * lambd
                        else:
                            to_delete.append(key)
                    for key in to_delete:
                        del traces[bi][key]

            prev_afterstate = curr_afterstate
            prev_score = board.score

        # Terminal update
        if prev_afterstate is not None:
            v_prev = self.evaluate(prev_afterstate)
            td_error = -v_prev  # V(terminal) = 0
            alpha = lr / (self.n_bases * self.n_isos)
            for bi, ii, coords in self.iso_tuples:
                key = self._make_grid_key(prev_afterstate, coords)
                self.luts[bi].table[key] = (
                    self.luts[bi].table.get(key, 100000.0) + alpha * td_error
                )

        self.games_played += 1
        return board.score, board.max_tile

    def train(self, n_games, lr=0.1, lambd=0.7, epsilon=0.1, log_interval=500):
        """Train for n_games."""
        print("Iso-N-Tuple TD(lambda) Training")
        print("  Bases={} Isos={} Features={}".format(self.n_bases, self.n_isos,
              self.n_bases * self.n_isos))
        print("  lr={} lambda={} eps={} optimistic=100000".format(lr, lambd, epsilon))
        print()

        t0 = time.time()
        scores, max_tiles, r2048_list = [], [], []

        for i in range(n_games):
            score, max_tile = self.learn_episode(lr, lambd, epsilon)
            scores.append(score)
            max_tiles.append(max_tile)
            if max_tile >= 2048:
                r2048_list.append(1)

            if (i + 1) % log_interval == 0:
                elapsed = time.time() - t0
                recent_s = scores[-log_interval:]
                recent_m = max_tiles[-log_interval:]
                avg_s = sum(recent_s) / log_interval
                avg_m = sum(recent_m) / log_interval
                r2048 = sum(1 for t in recent_m if t >= 2048)
                entries = sum(len(lut.table) for lut in self.luts)
                eta = (elapsed / (i + 1)) * (n_games - i - 1)
                bar_len = 30
                filled = int(bar_len * (i + 1) / n_games)
                bar = "#" * filled + "." * (bar_len - filled)
                avg100 = sum(scores[-min(100,len(scores)):]) / min(100,len(scores))
                print("[{}] {:6d}/{} | avg={:7.0f} max={:5.0f} 2048={}/{} | {}K | ETA:{:.0f}m | recent={:.0f}".format(
                    bar, i+1, n_games, avg_s, avg_m, r2048, log_interval,
                    entries//1000, eta/60, avg100))

        elapsed = time.time() - t0
        avg_score = sum(scores) / len(scores)
        avg_max = sum(max_tiles) / len(max_tiles)
        r2048_rate = len(r2048_list) / n_games * 100
        print()
        print("Training complete: {:.0f}s ({:.1f}m)".format(elapsed, elapsed/60))
        print("Final: avg={:.0f} max={:.0f} 2048_rate={:.1f}%".format(avg_score, avg_max, r2048_rate))
        return avg_score, r2048_rate

    def save(self, path):
        data = {
            "version": 5,
            "n_bases": self.n_bases,
            "n_isos": self.n_isos,
            "games_played": self.games_played,
            "base_patterns": BASE_PATTERNS_4x6,
            "luts": [{"table": {str(k): v for k, v in lut.table.items()}} for lut in self.luts],
        }
        Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding='utf-8')

    def load(self, path):
        p = Path(path)
        if not p.exists():
            return False
        data = json.loads(p.read_text(encoding='utf-8'))
        for i, lut_data in enumerate(data.get("luts", [])):
            if i < len(self.luts):
                self.luts[i].table = defaultdict(
                    lambda: 100000.0,
                    {tuple(map(int, k.strip("()").split(","))): v
                     for k, v in lut_data["table"].items()}
                )
        self.games_played = data.get("games_played", 0)
        return True


# ═══════════════════════════════════════════════
# Strategy wrapper
# ═══════════════════════════════════════════════

class IsoNTupleStrategy:
    name = "IsoNTuple"
    level = 5

    def __init__(self, lut_path=None):
        self.learner = IsoNTupleLearner()
        if lut_path:
            self.learner.load(lut_path)
        else:
            p = Path(__file__).parent.parent / "data" / "n_tuple_iso.json"
            if p.exists():
                self.learner.load(str(p))

    def get_move(self, board):
        return self.learner.get_move(board, epsilon=0.0)


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 50000

    print("=" * 60)
    print("Isomorphic N-Tuple TD(lambda) Training")
    print("  Bases: {} | Isos: {} | Features: {}".format(N_BASES, N_ISOS, N_BASES * N_ISOS))
    print("  Games: {}".format(N))
    print("=" * 60)

    learner = IsoNTupleLearner()
    learner.train(N, lr=0.1, lambd=0.7, epsilon=0.1)

    save_path = Path(__file__).parent.parent / "data" / "n_tuple_iso.json"
    learner.save(str(save_path))
    print("Saved to {}".format(save_path))

    from arena import run_batch
    strategy = IsoNTupleStrategy(str(save_path))
    stats = run_batch(strategy, 30)
    r2048 = sum(1 for r in stats.results if r.max_tile >= 2048)
    print("Benchmark (30 games): avg={:.0f} 2048={}/30".format(stats.avg_score, r2048))
