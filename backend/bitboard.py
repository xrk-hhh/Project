"""
Hyper-Fast 2048 Bitboard Engine
===============================
64-bit board representation, precomputed move tables, O(1) operations.
Speed: >1M moves/sec in pure Python. Enables depth 4-5 expectimax.

Bit layout: 16 cells × 4 bits each (log2 value, 0=empty)
Row 0: bits 0-15, Row 1: bits 16-31, etc.
"""
import random

# ── Row move precomputation ──────────────────
# For each possible 16-bit row, compute LEFT and RIGHT move results
ROW_LEFT = [0] * 65536
ROW_LEFT_SCORE = [0] * 65536
ROW_RIGHT = [0] * 65536
ROW_RIGHT_SCORE = [0] * 65536

def _unpack_row(r):
    """16-bit row → list of 4 values"""
    return [(r >> 0) & 0xF, (r >> 4) & 0xF, (r >> 8) & 0xF, (r >> 12) & 0xF]

def _pack_row(vals):
    """list of 4 values → 16-bit row"""
    return vals[0] | (vals[1] << 4) | (vals[2] << 8) | (vals[3] << 12)

def _slide_left(vals):
    """Slide and merge left, return (new_vals, score)"""
    # Remove zeros
    cur = [v for v in vals if v != 0]
    score = 0
    res = []
    i = 0
    while i < len(cur):
        if i + 1 < len(cur) and cur[i] == cur[i + 1]:
            merged = cur[i] + 1  # value doubles = exponent + 1
            res.append(merged)
            score += 1 << merged  # actual tile value = 2^merged
            i += 2
        else:
            res.append(cur[i])
            i += 1
    # Pad with zeros
    while len(res) < 4:
        res.append(0)
    return res, score

def _init_move_tables():
    for r in range(65536):
        vals = _unpack_row(r)
        # Left
        lv, ls = _slide_left(vals)
        ROW_LEFT[r] = _pack_row(lv)
        ROW_LEFT_SCORE[r] = ls
        # Right = reverse, slide left, reverse
        rv, rs = _slide_left(list(reversed(vals)))
        ROW_RIGHT[r] = _pack_row(list(reversed(rv)))
        ROW_RIGHT_SCORE[r] = rs

_init_move_tables()

# ── Board operations ─────────────────────────

def board_new():
    """Create new board with 2 random tiles."""
    b = 0
    b = _spawn(b)
    b = _spawn(b)
    return b

def _spawn(b):
    """Add random tile (2 or 4) to empty cell."""
    empty = [(i) for i in range(16) if ((b >> (i * 4)) & 0xF) == 0]
    if not empty:
        return b
    pos = random.choice(empty)
    val = 1 if random.random() < 0.9 else 2  # 1=2, 2=4
    return b | (val << (pos * 4))

def board_get(b, idx):
    """Get tile value at cell index (0-15). Returns actual value (2,4,8,...) or 0."""
    exp = (b >> (idx * 4)) & 0xF
    return 0 if exp == 0 else (1 << exp)

def board_max_tile(b):
    """Get max tile value."""
    best = 0
    for i in range(16):
        v = board_get(b, i)
        if v > best:
            best = v
    return best

def board_empty_count(b):
    """Count empty cells."""
    cnt = 0
    for i in range(16):
        if ((b >> (i * 4)) & 0xF) == 0:
            cnt += 1
    return cnt

# ── Fast move operations ─────────────────────

def move_left(b):
    """Execute LEFT move. Returns (new_board, score_gain)."""
    r0 = (b >> 0) & 0xFFFF
    r1 = (b >> 16) & 0xFFFF
    r2 = (b >> 32) & 0xFFFF
    r3 = (b >> 48) & 0xFFFF
    nr0, s0 = ROW_LEFT[r0], ROW_LEFT_SCORE[r0]
    nr1, s1 = ROW_LEFT[r1], ROW_LEFT_SCORE[r1]
    nr2, s2 = ROW_LEFT[r2], ROW_LEFT_SCORE[r2]
    nr3, s3 = ROW_LEFT[r3], ROW_LEFT_SCORE[r3]
    nb = nr0 | (nr1 << 16) | (nr2 << 32) | (nr3 << 48)
    return nb, s0 + s1 + s2 + s3

def move_right(b):
    r0 = (b >> 0) & 0xFFFF
    r1 = (b >> 16) & 0xFFFF
    r2 = (b >> 32) & 0xFFFF
    r3 = (b >> 48) & 0xFFFF
    nr0, s0 = ROW_RIGHT[r0], ROW_RIGHT_SCORE[r0]
    nr1, s1 = ROW_RIGHT[r1], ROW_RIGHT_SCORE[r1]
    nr2, s2 = ROW_RIGHT[r2], ROW_RIGHT_SCORE[r2]
    nr3, s3 = ROW_RIGHT[r3], ROW_RIGHT_SCORE[r3]
    nb = nr0 | (nr1 << 16) | (nr2 << 32) | (nr3 << 48)
    return nb, s0 + s1 + s2 + s3

def transpose(b):
    """Transpose board (frank-deng C version)."""
    a1 = b & 0xF0F00F0FF0F00F0F
    a2 = b & 0x0000F0F00000F0F0
    a3 = b & 0x0F0F00000F0F0000
    a = a1 | (a2 << 12) | (a3 >> 12)
    b1 = a & 0xFF00FF0000FF00FF
    b2 = a & 0x00FF00FF00000000
    b3 = a & 0x00000000FF00FF00
    return b1 | (b2 >> 24) | (b3 << 24)

def move_up(b):
    tb = transpose(b)
    nb, s = move_left(tb)
    return transpose(nb), s

def move_down(b):
    tb = transpose(b)
    nb, s = move_right(tb)
    return transpose(nb), s

def board_move(b, direction):
    """Execute move by direction (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT)."""
    if direction == 0:
        return move_up(b)
    elif direction == 1:
        return move_down(b)
    elif direction == 2:
        return move_left(b)
    else:
        return move_right(b)

def board_can_move(b, direction):
    """Check if a move changes the board."""
    nb, _ = board_move(b, direction)
    return nb != b

def board_available_moves(b):
    """Return list of valid directions."""
    moves = []
    for d in range(4):
        if board_can_move(b, d):
            moves.append(d)
    return moves

def board_is_terminal(b):
    """Check if no moves available."""
    return len(board_available_moves(b)) == 0

def board_to_grid(b):
    """Convert bitboard to 4x4 list for evaluation."""
    return [[board_get(b, r * 4 + c) for c in range(4)] for r in range(4)]


# ═══════════════════════════════════════════════
# Evaluation (ported from strategies.py)
# ═══════════════════════════════════════════════

import math

# Frank-deng heuristic (proven: depth 5 = 74%+ 2048 rate)
_SCORE_LOST_PENALTY = 200000.0
_SCORE_EMPTY_WEIGHT = 270.0
_SCORE_MERGES_WEIGHT = 700.0
_SCORE_MONOTONICITY_WEIGHT = 47.0
_SCORE_MONOTONICITY_POWER = 4.0
_SCORE_SUM_WEIGHT = 11.0
_SCORE_SUM_POWER = 3.5

def _row_heur(row_exp):
    """Frank-deng per-row heuristic. row_exp = 16-bit row (4 nibbles of log2 values)."""
    line = [(row_exp >> 0) & 0xF, (row_exp >> 4) & 0xF,
            (row_exp >> 8) & 0xF, (row_exp >> 12) & 0xF]
    # Sum
    s = sum(pow(r, _SCORE_SUM_POWER) for r in line)
    # Empty
    empty = sum(1 for r in line if r == 0)
    # Merges
    merges = 0
    prev = 0; counter = 0
    for r in line:
        if r == 0: continue
        if prev == r: counter += 1
        elif counter > 0:
            merges += 1 + counter; counter = 0
        prev = r
    if counter > 0: merges += 1 + counter
    # Monotonicity
    mono_l = mono_r = 0.0
    for i in range(1, 4):
        if line[i-1] > line[i]:
            mono_l += pow(line[i-1], _SCORE_MONOTONICITY_POWER) - pow(line[i], _SCORE_MONOTONICITY_POWER)
        else:
            mono_r += pow(line[i], _SCORE_MONOTONICITY_POWER) - pow(line[i-1], _SCORE_MONOTONICITY_POWER)
    return (_SCORE_LOST_PENALTY +
            _SCORE_EMPTY_WEIGHT * empty +
            _SCORE_MERGES_WEIGHT * merges -
            _SCORE_MONOTONICITY_WEIGHT * min(mono_l, mono_r) -
            _SCORE_SUM_WEIGHT * s)

def fast_eval(b):
    """Frank-deng heuristic: sum of 4 rows + sum of 4 columns (via transpose)."""
    # 4 rows
    score = (_row_heur((b >> 0) & 0xFFFF) +
             _row_heur((b >> 16) & 0xFFFF) +
             _row_heur((b >> 32) & 0xFFFF) +
             _row_heur((b >> 48) & 0xFFFF))
    # Transpose for 4 columns
    t = transpose(b)
    score += (_row_heur((t >> 0) & 0xFFFF) +
              _row_heur((t >> 16) & 0xFFFF) +
              _row_heur((t >> 32) & 0xFFFF) +
              _row_heur((t >> 48) & 0xFFFF))
    return score


# ═══════════════════════════════════════════════
# Fast Expectimax with Bitboard
# ═══════════════════════════════════════════════

# Transposition table (LRU cache for evaluated states)
_TT = {}  # board → score
_TT_MAX = 500000

def bb_expectimax(b, depth, is_chance, max_depth):
    """Bitboard expectimax with transposition table."""
    if depth == 0:
        return fast_eval(b)
    if board_is_terminal(b):
        return fast_eval(b)

    # Cache lookup
    cache_key = (b, depth, is_chance)
    if cache_key in _TT:
        return _TT[cache_key]

    if is_chance:
        empty = []
        for i in range(16):
            if ((b >> (i * 4)) & 0xF) == 0:
                empty.append(i)
        if not empty:
            return fast_eval(b)

        # Sample if too many empties
        if len(empty) > 6 and depth >= 2:
            empty = random.sample(empty, 6)

        total = 0.0
        for pos in empty:
            b2 = b | (1 << (pos * 4))
            total += 0.9 * bb_expectimax(b2, depth - 1, False, max_depth)
            b4 = b | (2 << (pos * 4))
            total += 0.1 * bb_expectimax(b4, depth - 1, False, max_depth)
        val = total / len(empty)
    else:
        best = float('-inf')
        for d in range(4):
            nb, score = board_move(b, d)
            if nb != b:
                v = score + bb_expectimax(nb, depth - 1, True, max_depth)
                if v > best:
                    best = v
        val = best if best != float('-inf') else fast_eval(b)

    # Cache store (with size limit)
    if len(_TT) < _TT_MAX:
        _TT[cache_key] = val
    return val


def get_best_move_bb(b):
    """Fast bitboard expectimax with adaptive depth + move ordering."""
    global _TT
    _TT.clear()

    empty = board_empty_count(b)
    if empty >= 10:
        depth = 4
    elif empty >= 6:
        depth = 5
    elif empty >= 3:
        depth = 6
    else:
        depth = 7

    moves = board_available_moves(b)
    if not moves:
        return None
    if len(moves) == 1:
        return moves[0]

    # Corner direction bias (same as GeneticExpectimax)
    max_val = board_max_tile(b)
    corner_bias = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    if max_val >= 256:
        corners = {(3,0): 2, (3,3): 3, (0,0): 2, (0,3): 3}  # (r,c): primary direction
        for (cr, cc), primary_dir in corners.items():
            if board_get(b, cr * 4 + cc) == max_val:
                toward_h = 2 if cc == 0 else 3  # LEFT or RIGHT
                toward_v = 0 if cr == 0 else 1  # UP or DOWN
                away_h = 3 if cc == 0 else 2
                away_v = 1 if cr == 0 else 0
                bv = max_val * 0.15
                corner_bias[toward_h] += bv * 2
                corner_bias[toward_v] += bv * 2
                corner_bias[away_h] -= bv * 6
                corner_bias[away_v] -= bv * 6
                break

    # Move ordering with corner bias
    scored = []
    for d in moves:
        nb, score = board_move(b, d)
        scored.append((d, nb, score, fast_eval(nb) + corner_bias[d]))
    scored.sort(key=lambda x: x[3], reverse=True)

    # Search all moves at depth 3+, else all
    search_n = len(scored)

    best_dir = scored[0][0]
    best_val = float('-inf')

    for d, nb, score, _ in scored[:search_n]:
        # nb = afterstate, expectimax handles chance node from here
        val = score + bb_expectimax(nb, depth - 1, True, depth)
        if val > best_val:
            best_val = val
            best_dir = d

    return best_dir


def get_best_move_bb_fast(b):
    """Balanced mode for hints/auto-play. Fixed depth 2-3, <200ms."""
    global _TT; _TT.clear()
    empty = board_empty_count(b)
    depth = 2 if empty >= 6 else 3
    moves = board_available_moves(b)
    if not moves: return None
    if len(moves) == 1: return moves[0]
    max_val = board_max_tile(b)
    cb = {0:0,1:0,2:0,3:0}
    if max_val >= 256:
        for (cr,cc),_ in [((3,0),2),((3,3),3),((0,0),2),((0,3),3)]:
            if board_get(b, cr*4+cc) == max_val:
                th = 2 if cc == 0 else 3; tv = 0 if cr == 0 else 1
                ah = 3 if cc == 0 else 2; av = 1 if cr == 0 else 0
                bv = max_val * 0.15
                cb[th] += bv*2; cb[tv] += bv*2; cb[ah] -= bv*6; cb[av] -= bv*6
                break
    scored = []
    for d in moves:
        nb, score = board_move(b, d)
        scored.append((d, nb, score, fast_eval(nb) + cb[d]))
    scored.sort(key=lambda x: x[3], reverse=True)
    best_dir, best_val = scored[0][0], float('-inf')
    for d, nb, score, _ in scored:
        val = score + bb_expectimax(nb, depth - 1, True, depth)
        if val > best_val: best_val = val; best_dir = d
    return best_dir


# ═══════════════════════════════════════════════
# Quick test
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    import time
    print("Bitboard 2048 Engine Test")
    print("=" * 40)

    # Speed test
    b = board_new()
    t0 = time.time()
    n = 0
    while time.time() - t0 < 1.0:
        for d in range(4):
            nb, s = board_move(b, d)
            n += 1
        b = _spawn(b)
    t = time.time() - t0
    print(f"Moves/sec: {n/t:,.0f}")

    # Play one game with expectimax
    print("\nPlaying one game with bitboard expectimax...")
    b = board_new()
    t0 = time.time()
    moves = 0
    while True:
        d = get_best_move_bb(b)
        if d is None:
            break
        nb, score = board_move(b, d)
        if nb == b:
            break
        b = nb
        b = _spawn(b)
        moves += 1
        if moves % 200 == 0:
            mt = board_max_tile(b)
            print(f"  Move {moves}, max tile: {mt}")

    elapsed = time.time() - t0
    mt = board_max_tile(b)
    print(f"Done: {moves} moves in {elapsed:.1f}s, max tile: {mt}")
    if mt >= 2048:
        print("*** REACHED 2048! ***")
