"""
N-Tuple 快速评估表 for 2048 (v3.0: 扩展 tuple 组 + TD(λ) + Teacher 预训练)
======================================================================
用多组 tuple 预计算局面质量，搜索时 O(1) 查表。

v3.0 升级:
- 16 组 tuple (4行 + 4列 + 4边 + 2对角线 + 2蛇形)
- TD(λ) 替代 TD(0)，信用分配更好
- Teacher 监督预训练 (用最强策略生成训练数据)
- 集成: Expectimax / MCTS 叶子节点加速
"""

import math
import random
import json
from pathlib import Path
from collections import defaultdict
from typing import List, Tuple, Dict, Optional

# ═══════════════════════════════════════════════
# 16 组元组定义 (v3.0: 扩展覆盖)
# ═══════════════════════════════════════════════

# 每组是一个坐标列表，覆盖棋盘关键路径
TUPLE_GROUPS: List[List[Tuple[int, int]]] = [
    # ── 4 条边 (4-tuple) ──
    [(0, 0), (0, 1), (0, 2), (0, 3)],   # 0: 顶行
    [(3, 0), (3, 1), (3, 2), (3, 3)],   # 1: 底行
    [(0, 0), (1, 0), (2, 0), (3, 0)],   # 2: 左列
    [(0, 3), (1, 3), (2, 3), (3, 3)],   # 3: 右列

    # ── 4 条内部行/列 (4-tuple) ──
    [(1, 0), (1, 1), (1, 2), (1, 3)],   # 4: 第2行
    [(2, 0), (2, 1), (2, 2), (2, 3)],   # 5: 第3行
    [(0, 1), (1, 1), (2, 1), (3, 1)],   # 6: 第2列
    [(0, 2), (1, 2), (2, 2), (3, 2)],   # 7: 第3列

    # ── 2 条对角线 (4-tuple) ──
    [(0, 0), (1, 1), (2, 2), (3, 3)],   # 8: 主对角线
    [(0, 3), (1, 2), (2, 1), (3, 0)],   # 9: 反对角线

    # ── 2 组 2×2 方块核心 (4-tuple) ──
    [(0, 0), (0, 1), (1, 0), (1, 1)],   # 10: 左上 2×2
    [(2, 2), (2, 3), (3, 2), (3, 3)],   # 11: 右下 2×2

    # ── 2 条蛇形路径 (6-tuple，覆盖更多格子) ──
    [(3, 0), (3, 1), (2, 1), (2, 2), (1, 2), (1, 3)],   # 12: 蛇形 a
    [(3, 3), (3, 2), (2, 2), (2, 1), (1, 1), (1, 0)],   # 13: 蛇形 b

    # ── 2 条反向蛇形 (6-tuple) ──
    [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3)],   # 14: 蛇形 c
    [(0, 3), (0, 2), (1, 2), (1, 1), (2, 1), (2, 0)],   # 15: 蛇形 d
]

# 方块值量化表（log2 压缩值域，减少 LUT 大小）
# 0 → 0, 2→1, 4→2, 8→3, 16→4, 32→5, ..., 8192→13
def tile_to_index(val: int) -> int:
    if val <= 0:
        return 0
    return int(math.log2(val))


class NTupleLUT:
    """一组 tuple 的查表字典"""

    def __init__(self, coords: List[Tuple[int, int]]):
        self.coords = coords
        self.size = len(coords)
        # 用嵌套 defaultdict 支持稀疏存储
        self.table: Dict[tuple, float] = defaultdict(float)
        self._hit_count = 0
        self._miss_count = 0

    def get(self, grid: List[List[int]]) -> float:
        """查表获取分数"""
        key = tuple(tile_to_index(grid[r][c]) for r, c in self.coords)
        val = self.table.get(key, 0.0)
        if key in self.table:
            self._hit_count += 1
        else:
            self._miss_count += 1
        return val

    def set(self, grid: List[List[int]], value: float):
        """设置表值"""
        key = tuple(tile_to_index(grid[r][c]) for r, c in self.coords)
        self.table[key] = value

    def update(self, grid: List[List[int]], delta: float):
        """增量更新"""
        key = tuple(tile_to_index(grid[r][c]) for r, c in self.coords)
        self.table[key] = self.table.get(key, 0.0) + delta

    def size_info(self) -> str:
        return f"entries={len(self.table)}, hit_rate={self._hit_count / max(1, self._hit_count+self._miss_count)*100:.1f}%"


class NTupleEvaluator:
    """N-Tuple 评估器 (v3.0: 16 组 tuple + TD(λ) + Teacher 预训练)"""

    def __init__(self):
        self.luts = [NTupleLUT(coords) for coords in TUPLE_GROUPS]
        self._trained = False
        self._n_groups = len(TUPLE_GROUPS)

    def evaluate(self, grid: List[List[int]]) -> float:
        """N 组 LUT 求和"""
        return sum(lut.get(grid) for lut in self.luts)

    # ── TD(0) 学习（保留向后兼容）──────────────────
    def train_from_game(self, game_states: List[List[List[int]]],
                        final_score: float, lr: float = 0.005,
                        gamma: float = 0.99):
        """TD(0) 学习：从一局游戏的棋盘轨迹中更新 LUT"""
        for t in range(len(game_states) - 1):
            curr = game_states[t]
            nxt = game_states[t + 1]
            v_curr = self.evaluate(curr)
            v_next = self.evaluate(nxt)
            if t == len(game_states) - 2:
                td_error = (final_score - v_curr) * lr
            else:
                td_error = (gamma * v_next - v_curr) * lr
            for lut in self.luts:
                lut.update(curr, td_error / self._n_groups)

    # ── TD(λ) 学习（v3.0 新增）────────────────────
    def train_from_game_td_lambda(self, game_states: List[List[List[int]]],
                                   final_score: float, lr: float = 0.005,
                                   gamma: float = 0.99, lambd: float = 0.7):
        """TD(λ) 学习：使用 eligibility traces 加速信用分配

        λ=0 → TD(0), λ=1 → MC. 通常 λ=0.7 效果最好。
        """
        # 初始化 eligibility traces (每个 tuple 组的每个 key 一个 trace)
        traces = [defaultdict(float) for _ in range(self._n_groups)]

        for t in range(len(game_states) - 1):
            curr = game_states[t]
            nxt = game_states[t + 1]

            v_curr = self.evaluate(curr)
            v_next = self.evaluate(nxt)

            # TD error
            if t == len(game_states) - 2:
                td_error = final_score - v_curr
            else:
                td_error = gamma * v_next - v_curr

            # 为当前状态的特征添加上下文
            for i, lut in enumerate(self.luts):
                key = tuple(tile_to_index(curr[r][c]) for r, c in lut.coords)
                traces[i][key] = traces[i].get(key, 0.0) + 1.0

            # 用 eligibility traces × TD error 更新所有 LUT
            alpha = lr / self._n_groups
            for i, lut in enumerate(self.luts):
                for key, e in traces[i].items():
                    if e > 0.01:
                        lut.table[key] = lut.table.get(key, 0.0) + alpha * td_error * e
                        traces[i][key] = e * gamma * lambd  # trace decay

    # ── Teacher 监督预训练（v3.0 新增）─────────────
    def supervised_pretrain(self, teacher_strategy, n_games: int = 500,
                            lr: float = 0.01):
        """用 Teacher 策略生成训练数据，监督学习预训练 LUT

        与 TD 学习不同，这里直接用 teacher 的行为作为 ground truth：
        对每个棋盘状态 s，用 teacher 的下一步分数作为 V(s) 的目标值。
        """
        from engine import Board, GameStatus, Direction

        print(f"[N-Tuple] Supervised pretraining with teacher ({n_games} games, lr={lr})...")
        for game_idx in range(n_games):
            board = Board.new_game()
            states = []
            scores = []  # teacher 的累计分数

            while board.status == GameStatus.PLAYING:
                states.append([row[:] for row in board.grid])
                scores.append(board.score)
                move = teacher_strategy.get_move(board)
                if move is None:
                    break
                board.move(move)

            # 最后一步的目标值 = 最终分数
            states.append([row[:] for row in board.grid])
            scores.append(board.score)

            # 监督学习: 对每一步，V(s_t) 应该预测 score_t (即当前步的累计分数)
            for t in range(len(states)):
                curr = states[t]
                v_pred = self.evaluate(curr)
                # 目标: 用最终分数做回归目标
                target = board.score  # final score
                td_error = (target - v_pred) * lr
                for lut in self.luts:
                    lut.update(curr, td_error / self._n_groups)

            if (game_idx + 1) % 100 == 0:
                stats = self.stats()
                print(f"  ... {game_idx + 1}/{n_games} games, "
                      f"{stats['total_entries']} LUT entries")

    def save(self, path: str):
        """保存 LUT 到 JSON"""
        data = {
            "version": 3,
            "n_groups": self._n_groups,
            "groups": [
                {
                    "coords": lut.coords,
                    "table": {str(k): v for k, v in lut.table.items()},
                }
                for lut in self.luts
            ],
        }
        Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding='utf-8')

    def load(self, path: str) -> bool:
        """从 JSON 加载 LUT（兼容 v2 和 v3 格式）"""
        p = Path(path)
        if not p.exists():
            return False
        data = json.loads(p.read_text(encoding='utf-8'))
        groups = data.get("groups", [])

        # 兼容旧版 (8 组) 和新版 (16 组)
        for i, gdata in enumerate(groups):
            if i < len(self.luts):
                self.luts[i].table = defaultdict(
                    float,
                    {tuple(map(int, k.strip("()").split(","))): v
                     for k, v in gdata["table"].items()}
                )
        self._trained = True
        return True

    def stats(self) -> dict:
        return {
            "total_entries": sum(len(lut.table) for lut in self.luts),
            "luts": [lut.size_info() for lut in self.luts],
        }


# ═══════════════════════════════════════════════
# 训练函数
# ═══════════════════════════════════════════════

def train_n_tuple(n_games: int = 1000, lr: float = 0.005,
                  save_path: str = None, strategy=None,
                  use_td_lambda: bool = True, lambd: float = 0.7,
                  teacher_pretrain: bool = False, pretrain_games: int = 500,
                  teacher_strategy=None) -> NTupleEvaluator:
    """训练 N-Tuple 评估器 (v3.0: Teacher预训练 + TD(λ))

    Args:
        n_games: TD 学习游戏局数
        lr: 学习率
        save_path: 保存路径
        strategy: TD 学习用的行为策略 (None=默认EvalFunction)
        use_td_lambda: True=TD(λ), False=TD(0)
        lambd: TD(λ) 参数 (0=TD(0), 1=MC)
        teacher_pretrain: 是否先做 Teacher 监督预训练
        pretrain_games: 预训练局数
        teacher_strategy: Teacher 策略 (None=用GeneticExpectimax)
    """
    from engine import Board, GameStatus

    if strategy is None:
        from strategies import EvalFunctionStrategy
        strategy = EvalFunctionStrategy()

    evaluator = NTupleEvaluator()

    # Phase 1: Teacher supervised pretraining
    if teacher_pretrain:
        if teacher_strategy is None:
            try:
                from strategies import GeneticExpectimaxStrategy
                teacher_strategy = GeneticExpectimaxStrategy()
            except Exception:
                teacher_strategy = strategy
        evaluator.supervised_pretrain(teacher_strategy, n_games=pretrain_games, lr=lr * 2)

    # Phase 2: TD learning
    mode_str = f"TD(λ={lambd})" if use_td_lambda else "TD(0)"
    print(f"[N-Tuple] {mode_str} training with {n_games} self-play games (lr={lr})...")
    for game_idx in range(n_games):
        board = Board.new_game()
        states = []
        states.append([row[:] for row in board.grid])

        while board.status == GameStatus.PLAYING:
            move = strategy.get_move(board)
            if move is None:
                break
            board.move(move)
            states.append([row[:] for row in board.grid])

        if use_td_lambda:
            evaluator.train_from_game_td_lambda(states, board.score, lr, lambd=lambd)
        else:
            evaluator.train_from_game(states, board.score, lr)

        if (game_idx + 1) % 100 == 0:
            stats = evaluator.stats()
            print(f"  ... {game_idx + 1}/{n_games} games, "
                  f"{stats['total_entries']} LUT entries")

    evaluator._trained = True

    if save_path:
        evaluator.save(save_path)
        print(f"[N-Tuple] Saved to {save_path}")

    print(f"[N-Tuple] Training complete: {evaluator.stats()}")
    return evaluator


# ═══════════════════════════════════════════════
# 训练启动入口
# ═══════════════════════════════════════════════

def train_and_save(n_games: int = 500, output_dir: str = None,
                   use_td_lambda: bool = True) -> NTupleEvaluator:
    """训练并保存 N-Tuple LUT (v3.0: 16 组 tuple + TD(λ))"""
    if output_dir is None:
        output_dir = Path(__file__).parent.parent / "data"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    save_path = output_dir / "n_tuple_lut.json"
    evaluator = train_n_tuple(n_games=n_games, save_path=str(save_path),
                              use_td_lambda=use_td_lambda)
    return evaluator


# ═══════════════════════════════════════════════
# 快速测试
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 50)
    print("N-Tuple Evaluator - Quick Test")
    print("=" * 50)

    # 小规模训练
    evaluator = train_n_tuple(n_games=100, lr=0.01)

    # 测试评估
    from engine import Board
    board = Board.new_game()
    score = evaluator.evaluate(board.grid)
    print(f"\nInitial board N-Tuple score: {score:.2f}")
    print(f"Stats: {evaluator.stats()}")

    # 保存
    save_path = Path(__file__).parent.parent / "data" / "n_tuple_lut.json"
    evaluator.save(str(save_path))
    print(f"Saved to {save_path}")

    # 加载测试
    e2 = NTupleEvaluator()
    e2.load(str(save_path))
    s2 = e2.evaluate(board.grid)
    print(f"Reloaded score: {s2:.2f} (should match {score:.2f})")
