"""
2048 策略引擎 — 5 级策略体系
============================
Level 1: 经典启发式 (Corner, Snake, Greedy, MaxEmpty)
Level 2: 多维评估函数 (6 维加权)
Level 3: 搜索策略 (Expectimax + MCTS)
Level 4: 自适应混合 (阶段感知 + 动态权重)
Level 5: 遗传进化 (在 genetic.py 中实现)

每个策略都实现为可调用对象，接受 Board 返回 Direction。
"""

import random
import math
import time
from pathlib import Path
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Callable
from engine import Board, Direction, GameStatus


# ═══════════════════════════════════════════════
# 基础接口
# ═══════════════════════════════════════════════

class Strategy(ABC):
    """策略基类"""

    @abstractmethod
    def get_move(self, board: Board) -> Optional[Direction]:
        """给定棋盘，返回推荐方向。无可走方向返回 None"""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    def level(self) -> int:
        return 1

    def _simulate(self, board: Board, direction: Direction) -> Board:
        """模拟走一步后的棋盘（所有子类共用）"""
        b = board.clone()
        b.move(direction)
        return b

    def __repr__(self):
        return f"<{self.name} L{self.level}>"


# ═══════════════════════════════════════════════
# Level 1: 经典启发式
# ═══════════════════════════════════════════════

class CornerStrategy(Strategy):
    """角落策略：始终将最大值锁定在左下角"""

    name = "Corner"
    level = 1

    # 方向优先级：左 > 下 > 右 > （永不向上）
    # 上方向仅在没有其他选择时使用
    PRIORITY = [Direction.LEFT, Direction.DOWN, Direction.RIGHT, Direction.UP]

    def get_move(self, board: Board) -> Optional[Direction]:
        moves = board.get_available_moves()
        if not moves:
            return None
        for d in self.PRIORITY:
            if d in moves:
                return d
        return moves[0]


class SnakeStrategy(Strategy):
    """蛇形策略：棋盘沿蛇形路径 (左下→右下→右上→左上) 单调递减

    蛇形路径示意（每行从左到右，奇数行反向）：
    [15][14][13][12]
    [8] [9] [10][11]
    [7] [6] [5] [4]
    [0] [1] [2] [3]
    """

    name = "Snake"
    level = 1

    # 蛇形权重矩阵：左上角权重最高，蛇形递减
    SNAKE_WEIGHTS = [
        [15, 14, 13, 12],
        [8,  9,  10, 11],
        [7,  6,  5,  4],
        [0,  1,  2,  3],
    ]

    def _snake_score(self, board: Board) -> float:
        """计算蛇形布局得分"""
        score = 0.0
        for r in range(4):
            for c in range(4):
                if board.grid[r][c] > 0:
                    score += board.grid[r][c] * self.SNAKE_WEIGHTS[r][c]
        return score

    def get_move(self, board: Board) -> Optional[Direction]:
        moves = board.get_available_moves()
        if not moves:
            return None
        return max(moves, key=lambda d: self._snake_score(self._simulate(board, d)))

class GreedyStrategy(Strategy):
    """贪心策略：每步选合并得分最高的方向"""

    name = "Greedy"
    level = 1

    def get_move(self, board: Board) -> Optional[Direction]:
        moves = board.get_available_moves()
        if not moves:
            return None
        best_dir = moves[0]
        best_score = -1
        for d in moves:
            b = board.clone()
            b.move(d)
            if b.score - board.score > best_score:
                best_score = b.score - board.score
                best_dir = d
        return best_dir


class MaxEmptyStrategy(Strategy):
    """最大空格策略：优先走完后空格最多的方向"""

    name = "MaxEmpty"
    level = 1

    def get_move(self, board: Board) -> Optional[Direction]:
        moves = board.get_available_moves()
        if not moves:
            return None

        def empty_count(d: Direction) -> int:
            b = board.clone()
            b.move(d)
            return sum(1 for r in range(4) for c in range(4) if b.grid[r][c] == 0)

        return max(moves, key=empty_count)


# ═══════════════════════════════════════════════
# Level 2: 多维评估函数
# ═══════════════════════════════════════════════

class EvalFunctionStrategy(Strategy):
    """10 维评估函数策略 (v2.0: 6→10 维，权重可配置)"""

    name = "EvalFunction"
    level = 2

    # 4 个角落坐标
    CORNERS = [(3, 0), (3, 3), (0, 0), (0, 3)]  # 左下/右下/左上/右上

    # 4 种蛇形权重矩阵
    SNAKE_PATTERNS = [
        [[15, 14, 13, 12], [8, 9, 10, 11], [7, 6, 5, 4], [0, 1, 2, 3]],   # 0: 标准蛇
        [[0, 1, 2, 3], [7, 6, 5, 4], [8, 9, 10, 11], [15, 14, 13, 12]],   # 1: 反转蛇
        [[12, 13, 14, 15], [11, 10, 9, 8], [4, 5, 6, 7], [3, 2, 1, 0]],   # 2: 镜像蛇
        [[3, 2, 1, 0], [4, 5, 6, 7], [11, 10, 9, 8], [12, 13, 14, 15]],   # 3: 对角蛇
    ]

    def __init__(self, weights: Optional[dict] = None):
        self.weights = weights or {
            'smoothness': -0.10,
            'monotonicity': 0.25,
            'empty': 0.27,
            'max_corner': 0.20,
            'merge_potential': 0.10,
            'clustering': 0.08,
            'corner_preference': 0.0,   # 新增: 默认不指定具体角落
            'snake_pattern': 0.0,        # 新增: 默认标准蛇形
            'depth_weight': 0.0,         # 新增: 默认中性
            'risk_tolerance': 0.0,       # 新增: 默认中性
        }

    @property
    def name(self):
        return "EvalFunction"

    def get_move(self, board: Board) -> Optional[Direction]:
        moves = board.get_available_moves()
        if not moves:
            return None
        return max(moves, key=lambda d: self.evaluate(self._simulate(board, d)))

    # ── 十大评估维度 ──────────────────────────

    def evaluate(self, board: Board) -> float:
        """综合评估函数 (v3.0: 10 维 + 硬约束)"""
        w = self.weights
        total = 0.0
        total += w.get('smoothness', 0) * self._smoothness(board)
        total += w.get('monotonicity', 0) * self._monotonicity(board)
        total += w.get('empty', 0) * self._empty_count(board)
        total += w.get('max_corner', 0) * self._max_corner_bonus(board)
        total += w.get('merge_potential', 0) * self._merge_potential(board)
        total += w.get('clustering', 0) * self._clustering(board)
        total += w.get('corner_preference', 0) * self._corner_pref_score(board)
        total += w.get('snake_pattern', 0) * self._snake_pattern_score(board)
        total += w.get('depth_weight', 0) * self._depth_bias(board)
        total += w.get('risk_tolerance', 0) * self._risk_modulation(board)

        # 硬约束 v1: 大数不在角落 → 重罚 (最简单最有效)
        g = board.grid
        max_val = max(max(r) for r in g)
        if max_val >= 128:
            corners = [(0,0),(0,3),(3,0),(3,3)]
            if not any(g[r][c] == max_val for r,c in corners):
                total -= max_val * 3.0

        return total

    # ── 新增 4 个维度 ────────────────────────

    def _corner_pref_score(self, board: Board) -> float:
        """指定角落有最大值的奖励（平滑插值版 — GA 友好）

        用 soft 加权替代 int() 硬切换：
        corner_preference 在 [0,3] 之间，离哪个整数近就偏向哪个角落
        """
        cp = self.weights.get('corner_preference', 0)
        g = board.grid
        max_val = max(max(r) for r in g)
        if max_val == 0:
            return 0

        # 4 个角落的得分
        corner_scores = []
        for target_r, target_c in self.CORNERS:
            if g[target_r][target_c] == max_val:
                corner_scores.append(math.log2(max_val) * 8)
            else:
                corner_scores.append(-math.log2(max_val) * 3)

        # 软加权：离整数 i 的距离决定权重
        total_weight = 0.0
        total_score = 0.0
        for i in range(4):
            dist = abs(cp - i)
            # 用 exp(-dist) 做软分配，离得近的权重大
            w = math.exp(-dist * 2.0)  # *2 让衰减更陡
            total_weight += w
            total_score += w * corner_scores[i]

        return total_score / max(total_weight, 1e-9)

    def _snake_pattern_score(self, board: Board) -> float:
        """指定蛇形路径的加权得分（平滑插值版 — GA 友好）"""
        sp = self.weights.get('snake_pattern', 0)
        g = board.grid

        # 4 种蛇形的得分
        pattern_scores = []
        for pattern in self.SNAKE_PATTERNS:
            s = 0.0
            for r in range(4):
                for c in range(4):
                    if g[r][c] > 0:
                        s += g[r][c] * pattern[r][c]
            pattern_scores.append(s)

        # 软加权
        total_weight = 0.0
        total_score = 0.0
        for i in range(4):
            dist = abs(sp - i)
            w = math.exp(-dist * 2.0)
            total_weight += w
            total_score += w * pattern_scores[i]

        return total_score / max(total_weight, 1e-9)

    def _depth_bias(self, board: Board) -> float:
        """搜索深度偏好: 空多时正值鼓励扩展，空少时负值鼓励保守"""
        empty = sum(1 for r in range(4) for c in range(4) if board.grid[r][c] == 0)
        dw = self.weights.get('depth_weight', 0)
        # 空格多→正偏置(乐观)、空格少→负偏置(保守)
        return dw * (empty - 6) * 50

    def _risk_modulation(self, board: Board) -> float:
        """风险容忍：计算棋盘风险，高容忍=忽略风险、低容忍=规避风险"""
        rt = self.weights.get('risk_tolerance', 0)
        g = board.grid
        # 风险启发式：大数字周围空格少 → 高风险
        risk = 0.0
        for r in range(4):
            for c in range(4):
                if g[r][c] >= 64:
                    empty_neighbors = 0
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 4 and 0 <= nc < 4 and g[nr][nc] == 0:
                            empty_neighbors += 1
                    if empty_neighbors <= 1:
                        risk += g[r][c] * 0.5
        # 正 tolerance → 加分(冒险)、负 tolerance → 扣分(保守)
        return rt * risk

    @staticmethod
    def _smoothness(board: Board) -> float:
        """平滑度：相邻格差异之和。越低越平滑，所以取负值"""
        total = 0
        g = board.grid
        for r in range(4):
            for c in range(4):
                if g[r][c] == 0:
                    continue
                # 右邻居
                if c + 1 < 4 and g[r][c + 1] != 0:
                    total += abs(g[r][c] - g[r][c + 1])
                # 下邻居
                if r + 1 < 4 and g[r + 1][c] != 0:
                    total += abs(g[r][c] - g[r + 1][c])
        return -total  # 负值 → 不平滑 = 惩罚

    @staticmethod
    def _monotonicity(board: Board) -> float:
        """单调性：评估 4 个方向（左/右/上/下）的单调递减程度"""
        g = board.grid
        scores = [0, 0, 0, 0]

        # 各行从左到右单调递减
        for r in range(4):
            for c in range(3):
                if g[r][c] >= g[r][c + 1] and g[r][c] != 0:
                    scores[0] += g[r][c] - g[r][c + 1]

        # 各行从右到左单调递减
        for r in range(4):
            for c in range(3, 0, -1):
                if g[r][c] >= g[r][c - 1] and g[r][c] != 0:
                    scores[1] += g[r][c] - g[r][c - 1]

        # 各列从上到下单调递减
        for c in range(4):
            for r in range(3):
                if g[r][c] >= g[r + 1][c] and g[r][c] != 0:
                    scores[2] += g[r][c] - g[r + 1][c]

        # 各列从下到上单调递减
        for c in range(4):
            for r in range(3, 0, -1):
                if g[r][c] >= g[r - 1][c] and g[r][c] != 0:
                    scores[3] += g[r][c] - g[r - 1][c]

        return max(scores)  # 取最好的单调方向

    @staticmethod
    def _empty_count(board: Board) -> int:
        """空格数"""
        return sum(1 for r in range(4) for c in range(4) if board.grid[r][c] == 0)

    @staticmethod
    def _max_corner_bonus(board: Board) -> float:
        """最大数字在角落的奖励"""
        g = board.grid
        corners = [(0, 0), (0, 3), (3, 0), (3, 3)]
        max_val = max(max(row) for row in g)
        if max_val == 0:
            return 0
        for r, c in corners:
            if g[r][c] == max_val:
                return math.log2(max_val) * 10  # 奖励与最大值成正比
        return -math.log2(max_val) * 5  # 惩罚

    @staticmethod
    def _merge_potential(board: Board) -> int:
        """可合并的对数（横向 + 纵向）"""
        g = board.grid
        count = 0
        for r in range(4):
            for c in range(3):
                if g[r][c] != 0 and g[r][c] == g[r][c + 1]:
                    count += 1
        for c in range(4):
            for r in range(3):
                if g[r][c] != 0 and g[r][c] == g[r + 1][c]:
                    count += 1
        return count

    @staticmethod
    def _clustering(board: Board) -> float:
        """聚集度：大数字是否靠近彼此"""
        g = board.grid
        score = 0.0
        for r in range(4):
            for c in range(4):
                if g[r][c] <= 0:
                    continue
                # 考虑相邻格子的值的乘积（大数相邻 = 高分）
                if c + 1 < 4 and g[r][c + 1] > 0:
                    score += math.log2(g[r][c]) * math.log2(g[r][c + 1]) * 0.1
                if r + 1 < 4 and g[r + 1][c] > 0:
                    score += math.log2(g[r][c]) * math.log2(g[r + 1][c]) * 0.1
        return score


# ═══════════════════════════════════════════════
# Level 3: 搜索策略
# ═══════════════════════════════════════════════

class ExpectimaxStrategy(Strategy):
    """Expectimax 搜索 (v2.0: 自适应深度 + 方向预筛剪枝)

    升级:
    - 空格数自适应深度 (2→3→4→6→8 层)
    - 方向预筛剪枝 (< best_score × 0.4 跳过)
    - MAX 节点也做方向排序加速
    """

    name = "Expectimax"
    level = 3
    DEFAULT_DEPTH = 3
    PRUNE_RATIO = 0.4  # 评估值低于最优此比例的方向被剪枝

    def __init__(self, depth: int = None, eval_func: EvalFunctionStrategy = None,
                 use_n_tuple: bool = False):
        self.depth = depth or self.DEFAULT_DEPTH
        self.base_depth = self.depth
        self.evaluator = eval_func or EvalFunctionStrategy()
        self.use_n_tuple = use_n_tuple
        self._n_tuple = None
        self._nodes_evaluated = 0

    def _get_evaluator(self):
        """返回当前评估器（可能为 N-Tuple 加速）"""
        if self.use_n_tuple and self._n_tuple is None:
            try:
                from n_tuple import NTupleEvaluator
                lut_path = Path(__file__).parent.parent / "data" / "n_tuple_lut.json"
                if not lut_path.exists():
                    # LUT 文件未训练 → 回退到基础评估器
                    self.use_n_tuple = False
                    return self.evaluator
                self._n_tuple = NTupleEvaluator()
                self._n_tuple.load(str(lut_path))
            except Exception:
                self.use_n_tuple = False
        return self._n_tuple if self.use_n_tuple else self.evaluator

    def get_move(self, board: Board) -> Optional[Direction]:
        moves = board.get_available_moves()
        if not moves:
            return None

        # 自适应深度
        self.depth = self._adaptive_depth(board)

        # 方向预筛：用评估函数快速排序（复用模拟棋盘避免双 clone）
        scored = []
        for d in moves:
            simmed = self._simulate(board, d)
            s = self.evaluator.evaluate(simmed)
            scored.append((d, s, simmed))
        scored.sort(key=lambda x: x[1], reverse=True)

        # 剪枝：评估值低于最优 × RATIO 的跳过
        best_score = scored[0][1]
        if best_score >= 0:
            threshold = best_score * self.PRUNE_RATIO
        else:
            # 负分时用绝对值：best=-50 时 threshold=-125（保留更多方向）
            threshold = best_score * (2.0 - self.PRUNE_RATIO)
        pruned = [(d, s, sim) for d, s, sim in scored if s >= threshold]
        if not pruned:
            pruned = [scored[0]]  # 至少保留最优

        self._nodes_evaluated = 0
        return max(pruned, key=lambda item: self._expectimax(
            item[2], self.depth - 1, is_max=False))[0]

    def _adaptive_depth(self, board: Board) -> int:
        """空格数 → 搜索深度"""
        empty = sum(1 for r in range(4) for c in range(4) if board.grid[r][c] == 0)
        if empty >= 12:
            return 2
        elif empty >= 8:
            return 3
        elif empty >= 5:
            return 4
        elif empty >= 2:
            return 6
        else:
            return 8

    def _leaf_eval(self, board: Board) -> float:
        """叶子节点评估（支持 N-Tuple 加速）"""
        if self.use_n_tuple and self._n_tuple is not None:
            return self._n_tuple.evaluate(board.grid)
        return self.evaluator.evaluate(board)

    def _expectimax(self, board: Board, depth: int, is_max: bool) -> float:
        """递归 expectimax（剪枝版）"""
        self._nodes_evaluated += 1
        if depth == 0 or board.status != GameStatus.PLAYING:
            return self._leaf_eval(board)

        if is_max:
            # Max 节点：评估所有方向，可选剪枝
            moves = board.get_available_moves()
            if not moves:
                return self._leaf_eval(board)

            if len(moves) == 1:
                return self._expectimax(self._simulate(board, moves[0]), depth - 1, is_max=False)

            # 方向排序 + 可选剪枝（复用模拟棋盘避免双 clone）
            scored = []
            for d in moves:
                simmed = self._simulate(board, d)
                s = self.evaluator.evaluate(simmed)
                scored.append((d, s, simmed))
            scored.sort(key=lambda x: x[1], reverse=True)

            best_val = float('-inf')
            if depth >= 2:
                bs = scored[0][1]
                if bs >= 0:
                    threshold = bs * self.PRUNE_RATIO
                else:
                    threshold = bs * (2.0 - self.PRUNE_RATIO)
            else:
                threshold = float('-inf')
            for d, s, simmed in scored:
                if s < threshold:
                    continue  # 剪枝
                val = self._expectimax(simmed, depth - 1, is_max=False)
                if val > best_val:
                    best_val = val
            return best_val if best_val != float('-inf') else scored[0][1]
        else:
            # Chance 节点：随机落子算期望
            empty = [(r, c) for r in range(4) for c in range(4)
                     if board.grid[r][c] == 0]
            if not empty:
                return self._leaf_eval(board)

            # 空格少时全算，多时采样加速
            if len(empty) > 8 and depth >= 3:
                # 采样 8 个空格（深度搜索时加速）
                sampled = random.sample(empty, 8)
            else:
                sampled = empty

            total = 0.0
            for r, c in sampled:
                # 复用一次 clone：先放 2 评估，再改放 4 评估
                b = board.clone()
                b.grid[r][c] = 2
                total += 0.9 * self._expectimax(b, depth - 1, is_max=True)
                b.grid[r][c] = 4
                total += 0.1 * self._expectimax(b, depth - 1, is_max=True)

            return total / len(sampled)


class MCTSNode_V2:
    """MCTS 树节点 — poomstas/2048_MCTS 风格"""
    __slots__ = ('move', 'parent', 'children', 'visits', 'score', 'untried_moves')

    def __init__(self, move=None, parent=None, untried_moves=None):
        self.move = move
        self.parent = parent
        self.children = []
        self.visits = 0
        self.score = 0.0
        self.untried_moves = list(untried_moves) if untried_moves else []

    def select_child_uct(self, C=100.0):
        s = sorted(self.children, key=lambda c: c.score / max(c.visits, 1) +
                   C * math.sqrt(math.log(self.visits + 1) / max(c.visits, 1)))
        return s[-1]

    def add_child(self, move, untried_moves):
        child = MCTSNode_V2(move=move, parent=self, untried_moves=untried_moves)
        self.untried_moves.remove(move)
        self.children.append(child)
        return child

    def update(self, result):
        self.visits += 1
        self.score += result


class MCTSStrategy(Strategy):
    """蒙特卡洛树搜索 — poomstas/2048_MCTS 风格

    50 次搜索，纯随机 rollout 深度 5，UCT 探索常数 100。
    简单、可靠、不卡死。
    """
    name = "MCTS"
    level = 3
    N_SEARCH = 50
    N_DEPTH = 5
    UCB_C = 100.0

    def __init__(self, simulations=None, use_n_tuple=False):
        # 兼容旧接口，新参数固定
        pass

    def get_move(self, board: Board) -> Optional[Direction]:
        moves = board.get_available_moves()
        if not moves:
            return None
        if len(moves) == 1:
            return moves[0]

        root_board = board.clone()
        root = MCTSNode_V2(untried_moves=list(moves))

        for _ in range(self.N_SEARCH):
            node = root
            sim = root_board.clone()

            while not node.untried_moves and node.children:
                node = node.select_child_uct(C=self.UCB_C)
                sim.move(node.move)

            if node.untried_moves and sim.status == GameStatus.PLAYING:
                m = random.choice(node.untried_moves)
                sim.move(m)
                node = node.add_child(m, list(sim.get_available_moves()))

            depth = 0
            while sim.status == GameStatus.PLAYING and depth < self.N_DEPTH:
                avail = sim.get_available_moves()
                if not avail:
                    break
                sim.move(random.choice(avail))
                depth += 1

            result = sim.score
            while node is not None:
                node.update(result)
                node = node.parent

        if root.children:
            best = sorted(root.children, key=lambda c: c.visits)[-1]
            return best.move
        return random.choice(moves)  # fallback



# ═══════════════════════════════════════════════
# Level 5: Genetic + Expectimax 混合 (GA 权重 + 浅层搜索)
# ═══════════════════════════════════════════════

class GeneticExpectimaxStrategy(Strategy):
    """GA 进化权重 + 浅层 Expectimax 搜索 — 专为目标 2048

    核心理念: 1-ply 评估看不到战术序列，但全深度 expectimax 太慢。
    用 GA 学到的优秀权重做 leaf evaluator，搜 1-3 层，大幅提升决策质量。

    深度策略 (比普通 Expectimax 浅，因为权重更好):
    - ≥10 空: depth=1 (开局快速扩展，等价于原 Genetic)
    - 5-9 空: depth=2 (中局浅搜)
    - 2-4 空: depth=3 (残局深搜)
    - ≤1 空: depth=4 (绝境全搜)

    加速手段:
    - Chance 节点最多采样 6 个空格
    - 方向预排序 + 轻量剪枝
    - 复用 _simulate 避免双 clone
    """

    name = "GeneticExpectimax"
    level = 5
    MAX_CHANCE_SAMPLES = 12  # 更多采样 → 更准
    PRUNE_RATIO = 0.3

    def __init__(self, weights: dict = None):
        self._weights = weights  # None 时自动加载冠军基因
        self.evaluator = None
        self._init_evaluator()
        self._nodes = 0

    def _init_evaluator(self):
        """初始化评估器：优先用传入权重，否则加载冠军基因"""
        if self._weights is None:
            try:
                import json
                data_path = Path(__file__).parent.parent / "data" / "champion_genes.json"
                if data_path.exists():
                    data = json.loads(data_path.read_text(encoding='utf-8'))
                    self._weights = data.get('weights', {})
            except Exception:
                pass
        if not self._weights:
            self._weights = {
                'smoothness': -0.10, 'monotonicity': 0.25, 'empty': 0.27,
                'max_corner': 0.20, 'merge_potential': 0.10, 'clustering': 0.08,
                'corner_preference': 0.0, 'snake_pattern': 0.0,
                'depth_weight': 0.0, 'risk_tolerance': 0.0,
            }
        self.evaluator = EvalFunctionStrategy(weights=dict(self._weights))

    def get_move(self, board: Board) -> Optional[Direction]:
        moves = board.get_available_moves()
        if not moves:
            return None
        if len(moves) == 1:
            return moves[0]

        # 自适应深度
        empty = sum(1 for r in range(4) for c in range(4) if board.grid[r][c] == 0)
        if empty >= 10:
            depth = 1
        elif empty >= 5:
            depth = 2
        elif empty >= 2:
            depth = 3
        else:
            depth = 4

        # 角落方向 bias: 大数在角时, 向角移动=好, 远离角=坏
        g = board.grid
        max_val = max(max(r) for r in g)
        corner_bias = {d: 0.0 for d in Direction}
        if max_val >= 256:
            corner_pos = None
            for r,c in [(0,0),(0,3),(3,0),(3,3)]:
                if g[r][c] == max_val:
                    corner_pos = (r,c)
                    break
            if corner_pos is not None:
                cr, cc = corner_pos
                bias_val = max_val * 0.15
                # 向角方向 = 向 cr,cc 移动 (LEFT if cc==0 else RIGHT; UP if cr==0 else DOWN)
                toward_h = Direction.LEFT if cc == 0 else Direction.RIGHT
                toward_v = Direction.UP if cr == 0 else Direction.DOWN
                away_h = Direction.RIGHT if cc == 0 else Direction.LEFT
                away_v = Direction.DOWN if cr == 0 else Direction.UP
                corner_bias[toward_h] += bias_val * 2
                corner_bias[toward_v] += bias_val * 2
                corner_bias[away_h] -= bias_val * 6
                corner_bias[away_v] -= bias_val * 6

        # 方向预排序 (含 corner bias)
        scored = []
        for d in moves:
            simmed = self._simulate(board, d)
            s = self.evaluator.evaluate(simmed) + corner_bias.get(d, 0)
            scored.append((d, s, simmed))
        scored.sort(key=lambda x: x[1], reverse=True)

        self._nodes = 0
        best_dir = scored[0][0]
        best_val = float('-inf')

        if depth <= 1:
            return best_dir

        # 全方向搜索
        for d, s, simmed in scored:
            val = self._expectimax(simmed, depth - 1, is_max=False)
            if val > best_val:
                best_val = val
                best_dir = d

        return best_dir

    def _expectimax(self, board: Board, depth: int, is_max: bool) -> float:
        """快速 expectimax（轻量版，专为浅层搜索优化）"""
        self._nodes += 1
        if depth == 0 or board.status != GameStatus.PLAYING:
            return self.evaluator.evaluate(board)

        if is_max:
            moves = board.get_available_moves()
            if not moves:
                return self.evaluator.evaluate(board)
            best_val = float('-inf')
            for d in moves:
                simmed = self._simulate(board, d)
                val = self._expectimax(simmed, depth - 1, is_max=False)
                if val > best_val:
                    best_val = val
            return best_val
        else:
            empty = [(r, c) for r in range(4) for c in range(4)
                     if board.grid[r][c] == 0]
            if not empty:
                return self.evaluator.evaluate(board)

            # 全算不采样 — 消除蒙特卡洛噪声, 期望值精确
            sampled = empty

            total = 0.0
            for r, c in sampled:
                b = board.clone()
                b.grid[r][c] = 2
                total += 0.9 * self._expectimax(b, depth - 1, is_max=True)
                b.grid[r][c] = 4
                total += 0.1 * self._expectimax(b, depth - 1, is_max=True)

            return total / len(sampled)

    @property
    def nodes_evaluated(self):
        return self._nodes


# ═══════════════════════════════════════════════
# Level 4: 自适应混合策略
# ═══════════════════════════════════════════════

class AdaptiveStrategy(Strategy):
    """自适应混合策略：根据游戏阶段自动切换底层策略"""

    name = "Adaptive"
    level = 4

    def __init__(self):
        self.corner = CornerStrategy()
        self.greedy = GreedyStrategy()
        self.empty = MaxEmptyStrategy()
        self.eval_func = EvalFunctionStrategy()
        # 使用升级后的默认参数：自适应深度 + 剪枝
        self.expectimax = ExpectimaxStrategy()
        # 使用升级后的默认参数：UCB1 + 渐进模拟 + 快速 rollout
        self.mcts = MCTSStrategy()
        self.danger_level = 0.0

    @property
    def name(self):
        return "Adaptive"

    def _get_phase(self, board: Board) -> str:
        """检测游戏阶段"""
        empty_count = sum(1 for r in range(4) for c in range(4)
                          if board.grid[r][c] == 0)

        if empty_count >= 11:
            return 'opening'    # 开局
        elif empty_count >= 5:
            return 'midgame'    # 中局
        elif empty_count >= 2:
            return 'endgame'    # 残局
        else:
            return 'crisis'     # 绝境

    def _detect_danger(self, board: Board) -> float:
        """检测危险信号，返回 0(安全) ~ 1(极度危险)"""
        danger = 0.0
        g = board.grid

        # 1. 碎片化检查：最高值和次高值差距过大
        vals = [g[r][c] for r in range(4) for c in range(4) if g[r][c] > 0]
        if len(vals) >= 2:
            vals.sort(reverse=True)
            if vals[0] > vals[1] * 4:
                danger += 0.3

        # 2. 关键空格不足
        empty = sum(1 for v in vals if v == 0) if 0 in vals else sum(
            1 for r in range(4) for c in range(4) if g[r][c] == 0)
        if empty <= 3:
            danger += 0.3
        if empty <= 1:
            danger += 0.3

        # 3. 角落失守
        corners = [(0, 0), (0, 3), (3, 0), (3, 3)]
        max_val = max(vals) if vals else 0
        max_in_corner = any(g[r][c] == max_val for r, c in corners)
        if not max_in_corner and max_val > 64:
            danger += 0.2

        return min(danger, 1.0)

    def get_move(self, board: Board) -> Optional[Direction]:
        moves = board.get_available_moves()
        if not moves:
            return None

        phase = self._get_phase(board)
        self.danger_level = self._detect_danger(board)

        # 根据阶段选择策略
        if phase == 'opening':
            # 开局：贪心扩展，快速积累
            return self.empty.get_move(board)
        elif phase == 'midgame':
            # 中局：评估函数 + 危险信号微调
            if self.danger_level > 0.5:
                # 危险时偏向保守角落策略
                return self.corner.get_move(board)
            return self.eval_func.get_move(board)
        elif phase == 'endgame':
            # 残局：深度搜索
            return self.expectimax.get_move(board)
        else:  # crisis
            # 绝境：MCTS 全力搜索
            return self.mcts.get_move(board)


# ═══════════════════════════════════════════════
# N-Tuple 2048 专用策略
# ═══════════════════════════════════════════════

class NTuple2048Strategy(Strategy):
    """N-Tuple 评估策略：用大量 self-play 训练的 LUT 直接选方向

    专为目标：达到 2048/4096，而非追求高分。
    通过 N-Tuple 的 TD 学习来理解局面价值，选择 V(s') 最高的方向。
    """
    name = "NTuple2048"
    level = 4

    def __init__(self):
        self._evaluator = None
        self._init_evaluator()

    def _init_evaluator(self):
        try:
            from n_tuple import NTupleEvaluator
            lut_path = Path(__file__).parent.parent / "data" / "n_tuple_lut.json"
            if lut_path.exists():
                self._evaluator = NTupleEvaluator()
                self._evaluator.load(str(lut_path))
        except Exception:
            self._evaluator = None

    def get_move(self, board: Board) -> Optional[Direction]:
        moves = board.get_available_moves()
        if not moves:
            return None
        if self._evaluator is None:
            return moves[0]
        best_d = moves[0]
        best_v = float('-inf')
        for d in moves:
            sim = board.clone()
            sim.move(d)
            v = self._evaluator.evaluate(sim.grid)
            if v > best_v:
                best_v = v
                best_d = d
        return best_d


class NTupleExpectimaxStrategy(Strategy):
    """N-Tuple LUT + Expectimax 深度搜索 — 终极 2048 策略

    核心理念: N-Tuple 评估是 O(1) 的（仅 16 次 LUT 查表），
    极快的评估速度使得在合理时间内搜 depth=3-4 成为可能。

    深度策略:
    - ≥8 空: depth=2 + 6 采样
    - 4-7 空: depth=3 + 6 采样
    - ≤3 空: depth=4 + 全算

    这是原始 2048 论文达成 90%+ 2048 率的路线。
    """
    name = "NTupleExpectimax"
    level = 5
    MAX_CHANCE_SAMPLES = 6

    def __init__(self):
        self._evaluator = None
        self._fallback = None
        self._init()
        self._nodes = 0

    def _init(self):
        try:
            from n_tuple import NTupleEvaluator
            lut_path = Path(__file__).parent.parent / "data" / "n_tuple_lut.json"
            if lut_path.exists():
                self._evaluator = NTupleEvaluator()
                self._evaluator.load(str(lut_path))
        except Exception:
            self._evaluator = None

        # Fallback: GeneticExpectimax (GA weights + expectimax)
        if self._evaluator is None:
            try:
                self._fallback = GeneticExpectimaxStrategy()
            except Exception:
                self._fallback = ExpectimaxStrategy(depth=2)

    def get_move(self, board: Board) -> Optional[Direction]:
        if self._evaluator is None:
            return self._fallback.get_move(board)

        moves = board.get_available_moves()
        if not moves:
            return None
        if len(moves) == 1:
            return moves[0]

        empty = sum(1 for r in range(4) for c in range(4) if board.grid[r][c] == 0)
        if empty >= 8:
            depth = 2
        elif empty >= 4:
            depth = 3
        else:
            depth = 4

        self._nodes = 0
        best_dir = moves[0]
        best_val = float('-inf')

        for d in moves:
            sim = board.clone()
            sim.move(d)
            # 直接用 N-Tuple 评估做方向预排序
            quick_val = self._evaluator.evaluate(sim.grid)
            val = self._expectimax(sim, depth - 1, is_max=False)
            # 组合快速评估和深度搜索
            combined = quick_val * 0.2 + val * 0.8
            if combined > best_val:
                best_val = combined
                best_dir = d

        return best_dir

    def _expectimax(self, board: Board, depth: int, is_max: bool) -> float:
        self._nodes += 1
        if depth == 0 or board.status != GameStatus.PLAYING:
            return self._evaluator.evaluate(board.grid)

        if is_max:
            moves = board.get_available_moves()
            if not moves:
                return self._evaluator.evaluate(board.grid)
            best_val = float('-inf')
            for d in moves:
                sim = self._simulate(board, d)
                val = self._expectimax(sim, depth - 1, is_max=False)
                if val > best_val:
                    best_val = val
            return best_val
        else:
            empty = [(r, c) for r in range(4) for c in range(4)
                     if board.grid[r][c] == 0]
            if not empty:
                return self._evaluator.evaluate(board.grid)

            if len(empty) > self.MAX_CHANCE_SAMPLES:
                sampled = random.sample(empty, self.MAX_CHANCE_SAMPLES)
            else:
                sampled = empty

            total = 0.0
            for r, c in sampled:
                b = board.clone()
                b.grid[r][c] = 2
                total += 0.9 * self._expectimax(b, depth - 1, is_max=True)
                b.grid[r][c] = 4
                total += 0.1 * self._expectimax(b, depth - 1, is_max=True)

            return total / len(sampled)

    @property
    def nodes_evaluated(self):
        return self._nodes


# ═══════════════════════════════════════════════
# Level 5: Bitboard Expectimax (frank-deng 启发式, 90% 2048 率)
# ═══════════════════════════════════════════════

class BitboardStrategy(Strategy):
    """位板 Expectimax + frank-deng — 90% 2048 率"""
    name = "Bitboard"
    level = 5

    def __init__(self):
        try:
            from bitboard import get_best_move_bb
            self._get_move = get_best_move_bb
            self._ready = True
        except Exception:
            self._ready = False

    def get_move(self, board: Board) -> Optional[Direction]:
        if not self._ready:
            return None
        # Convert Board.grid to bitboard
        b = 0
        for r in range(4):
            for c in range(4):
                v = board.grid[r][c]
                exp = 0 if v == 0 else int(math.log2(v))
                b |= (exp << ((r * 4 + c) * 4))
        d = self._get_move(b)
        if d is None:
            return None
        return [Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT][d]


# ═══════════════════════════════════════════════
# 策略注册表
# ═══════════════════════════════════════════════

ALL_STRATEGIES: List[Strategy] = [
    CornerStrategy(),
    SnakeStrategy(),
    GreedyStrategy(),
    MaxEmptyStrategy(),
    EvalFunctionStrategy(),
    ExpectimaxStrategy(depth=3),
    MCTSStrategy(simulations=500),
    AdaptiveStrategy(),
    NTuple2048Strategy(),
    GeneticExpectimaxStrategy(),
    NTupleExpectimaxStrategy(),
    BitboardStrategy(),
]

# 快速版 Bitboard
class FastBitboardStrategy(BitboardStrategy):
    name = "BitboardFast"
    def __init__(self):
        super().__init__()
        try:
            from bitboard import get_best_move_bb_fast
            self._get_move = get_best_move_bb_fast
        except Exception:
            pass

ALL_STRATEGIES.append(FastBitboardStrategy())


def _load_genetic_strategy() -> Optional[Strategy]:
    """尝试从 data/champion_genes.json 加载进化冠军策略"""
    try:
        import json
        from pathlib import Path
        data_path = Path(__file__).parent.parent / "data" / "champion_genes.json"
        if data_path.exists():
            data = json.loads(data_path.read_text(encoding='utf-8'))
            weights = data.get('weights', {})
            class GeneticEval(EvalFunctionStrategy):
                name = "Genetic"
                level = 5
            return GeneticEval(weights=weights)
    except (FileNotFoundError, json.JSONDecodeError, KeyError, ValueError):
        # 冠军基因文件不存在或格式错误时静默回退
        pass
    return None


_genetic = _load_genetic_strategy()
if _genetic:
    ALL_STRATEGIES.append(_genetic)

STRATEGY_REGISTRY = {s.name.lower(): s for s in ALL_STRATEGIES}


def get_strategy(name: str) -> Optional[Strategy]:
    """根据名称获取策略实例"""
    return STRATEGY_REGISTRY.get(name.lower())


# ═══════════════════════════════════════════════
# 快速测试
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    from engine import Board, GameMode

    print("=" * 50)
    print("策略功能验证")
    print("=" * 50)

    board = Board.new_game()
    print(f"初始棋盘: score={board.score}, max={board.max_tile}")

    for strategy in ALL_STRATEGIES:
        b = board.clone()
        move = strategy.get_move(b)
        print(f"  {strategy.name:15s} → {move.value if move else 'None':6s}")

    # 快速对战测试
    print("\n--- 快速对战 (每种策略 50 局) ---")
    for strategy in ALL_STRATEGIES[:4]:  # Level 1
        results = []
        for _ in range(50):
            b = Board.new_game()
            while b.status == GameStatus.PLAYING:
                move = strategy.get_move(b)
                if move is None:
                    break
                b.move(move)
            results.append((b.score, b.max_tile, b.status.value))

        avg_score = sum(r[0] for r in results) / len(results)
        wins = sum(1 for r in results if r[2] == 'won')
        avg_max = sum(r[1] for r in results) / len(results)
        print(f"  {strategy.name:15s} | Avg Score: {avg_score:8.0f} | "
              f"Max Tile: {avg_max:6.0f} | Wins: {wins}/{len(results)}")
    print("Done!")
