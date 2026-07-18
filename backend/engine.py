"""
2048 游戏引擎 + 三种变异模式 (暗黑/腐烂/僵尸)
==============================================
纯 Python 实现，不依赖任何第三方库。
支持快照/回滚，方便策略模拟时的多分支探索。
"""

import random
import copy
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Callable


# ═══════════════════════════════════════════════
# 常量和枚举
# ═══════════════════════════════════════════════

class Direction(Enum):
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"


class GameMode(Enum):
    NORMAL = "normal"       # 标准模式
    DARK = "dark"           # 暗黑模式 — 炸弹方块
    DECAY = "decay"         # 腐烂模式 — 方块降级
    ZOMBIE = "zombie"       # 僵尸模式 — 计时方块


class GameStatus(Enum):
    PLAYING = "playing"
    WON = "won"             # 达到 2048，但可继续
    LOST = "lost"


# ═══════════════════════════════════════════════
# 核心棋盘
# ═══════════════════════════════════════════════

@dataclass
class Board:
    """2048 游戏棋盘，支持变异模式"""
    size: int = 4
    grid: List[List[int]] = field(default_factory=list)
    score: int = 0
    moves: int = 0
    max_tile: int = 0
    max_moves: int = 0           # 步数上限，0=不限制
    status: GameStatus = GameStatus.PLAYING
    mode: GameMode = GameMode.NORMAL

    # —— 变异模式专用状态 ——
    decay_counter: List[List[int]] = field(default_factory=list)   # 每个格子的未合并步数
    bomb_positions: List[Tuple[int, int]] = field(default_factory=list)  # 炸弹位置
    zombie_timers: dict = field(default_factory=dict)  # {(r,c): remaining_steps}
    obstacle_grid: List[List[bool]] = field(default_factory=list)  # 障碍物标记

    def __post_init__(self):
        if not self.grid:
            self.grid = [[0] * self.size for _ in range(self.size)]
        if not self.decay_counter:
            self.decay_counter = [[0] * self.size for _ in range(self.size)]
        if not self.obstacle_grid:
            self.obstacle_grid = [[False] * self.size for _ in range(self.size)]

    # ── 工厂方法 ──────────────────────────────

    @classmethod
    def new_game(cls, mode: GameMode = GameMode.NORMAL) -> "Board":
        """创建新游戏"""
        board = cls(mode=mode)
        # 步数上限：仅腐烂模式 2000（防止无限降级），其余无限制
        board.max_moves = 2000 if mode == GameMode.DECAY else 0
        board._spawn(2)
        return board

    # ── 方块生成 ──────────────────────────────

    def _spawn(self, count: int = 1):
        """在空格随机生成方块"""
        empty = [(r, c) for r in range(self.size) for c in range(self.size)
                 if self.grid[r][c] == 0 and not self.obstacle_grid[r][c]]
        for _ in range(count):
            if not empty:
                break
            r, c = random.choice(empty)
            self.grid[r][c] = 2 if random.random() < 0.9 else 4
            self.decay_counter[r][c] = 0
            empty.remove((r, c))

    def _spawn_bomb(self):
        """暗黑模式: 在非空格上放置炸弹"""
        non_empty = [(r, c) for r in range(self.size) for c in range(self.size)
                     if self.grid[r][c] > 0 and (r, c) not in self.bomb_positions]
        if non_empty:
            r, c = random.choice(non_empty)
            self.bomb_positions.append((r, c))

    def _spawn_zombie(self):
        """僵尸模式: 放置带倒计时的方块"""
        empty = [(r, c) for r in range(self.size) for c in range(self.size)
                 if self.grid[r][c] == 0 and not self.obstacle_grid[r][c]]
        if empty:
            r, c = random.choice(empty)
            self.grid[r][c] = random.choice([2, 4])
            self.zombie_timers[(r, c)] = random.randint(8, 15)

    # ── 核心移动逻辑 ──────────────────────────

    @staticmethod
    def _slide_row(row: List[int]) -> Tuple[List[int], int]:
        """对一行执行滑动+合并，返回 (新行, 得分)"""
        # 去掉零
        tiles = [v for v in row if v != 0]
        merged = []
        score = 0
        i = 0
        while i < len(tiles):
            if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
                merged.append(tiles[i] * 2)
                score += tiles[i] * 2
                i += 2
            else:
                merged.append(tiles[i])
                i += 1
        merged += [0] * (len(row) - len(merged))
        return merged, score

    def move(self, direction: Direction) -> bool:
        """执行移动。返回 True 表示棋盘发生了变化"""
        old_grid = [row[:] for row in self.grid]
        total_score = 0

        for i in range(self.size):
            if direction == Direction.LEFT:
                row = self.grid[i]
                new_row, sc = self._slide_row(row)
                self.grid[i] = new_row

            elif direction == Direction.RIGHT:
                row = list(reversed(self.grid[i]))
                new_row, sc = self._slide_row(row)
                self.grid[i] = list(reversed(new_row))

            elif direction == Direction.UP:
                col = [self.grid[r][i] for r in range(self.size)]
                new_col, sc = self._slide_row(col)
                for r in range(self.size):
                    self.grid[r][i] = new_col[r]

            elif direction == Direction.DOWN:
                col = [self.grid[self.size - 1 - r][i] for r in range(self.size)]
                new_col, sc = self._slide_row(col)
                for r in range(self.size):
                    self.grid[self.size - 1 - r][i] = new_col[r]

            total_score += sc

        moved = (self.grid != old_grid)

        if moved:
            self.score += total_score
            self.moves += 1
            self.max_tile = max(self.max_tile, max(max(r) for r in self.grid))

            # 检查步数上限
            if self.max_moves > 0 and self.moves >= self.max_moves:
                self.status = GameStatus.LOST

            # —— 变异模式处理 ——
            if self.mode == GameMode.DARK:
                self._process_dark_mode()
            elif self.mode == GameMode.DECAY:
                self._process_decay_mode(old_grid)
            elif self.mode == GameMode.ZOMBIE:
                self._process_zombie_mode()

            self._spawn()

            # —— 变异模式额外生成 ——
            if self.mode == GameMode.DARK and self.moves % random.randint(8, 15) == 0:
                self._spawn_bomb()
            if self.mode == GameMode.ZOMBIE and self.moves % random.randint(20, 30) == 0:
                self._spawn_zombie()

        # 更新游戏状态
        if self.max_tile >= 2048:
            self.status = GameStatus.WON
        elif self._no_moves_left():
            self.status = GameStatus.LOST

        return moved

    def _no_moves_left(self) -> bool:
        """判断是否无路可走"""
        for r in range(self.size):
            for c in range(self.size):
                if self.grid[r][c] == 0:
                    return False
                if c + 1 < self.size and self.grid[r][c] == self.grid[r][c + 1]:
                    return False
                if r + 1 < self.size and self.grid[r][c] == self.grid[r + 1][c]:
                    return False
        # 检查障碍物 — 如果还有空格被障碍物占据，仍可能无解
        empty_or_obstacle = sum(
            1 for r in range(self.size) for c in range(self.size)
            if self.grid[r][c] == 0
        )
        return empty_or_obstacle == 0

    # ── 变异模式处理器 ────────────────────────

    def _process_dark_mode(self):
        """暗黑模式: 检测炸弹方块是否被合并，触发爆炸"""
        to_explode = []
        for br, bc in self.bomb_positions:
            # 炸弹方块被合并（值改变了说明参与合并）
            # 简化处理: 每次移动后，炸弹有概率"被触发"
            if random.random() < 0.15:  # 15% 概率爆炸
                to_explode.append((br, bc))

        for br, bc in to_explode:
            # 十字形爆炸范围
            for dr, dc in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = br + dr, bc + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    self.grid[nr][nc] = max(0, self.grid[nr][nc] // 4)
            self.bomb_positions.remove((br, bc))

    def _process_decay_mode(self, old_grid: List[List[int]]):
        """腐烂模式: 未参与合并的方块累计腐烂步数，步数越多腐烂越快"""
        # 随步数加速：后期腐烂更快
        decay_threshold = max(2, 8 - self.moves // 150)  # 150步后加速
        for r in range(self.size):
            for c in range(self.size):
                if self.grid[r][c] > 0 and self.grid[r][c] == old_grid[r][c]:
                    self.decay_counter[r][c] += 1
                else:
                    self.decay_counter[r][c] = 0

                if self.decay_counter[r][c] >= decay_threshold and self.grid[r][c] > 2:
                    self.grid[r][c] //= 2
                    if self.grid[r][c] < 2:
                        self.grid[r][c] = 0
                    self.decay_counter[r][c] = 0

    def _process_zombie_mode(self):
        """僵尸模式: 计时方块倒计时，到期变障碍物"""
        to_convert = []
        new_timers = {}
        for (r, c), remaining in self.zombie_timers.items():
            remaining -= 1
            if remaining <= 0:
                to_convert.append((r, c))
            else:
                new_timers[(r, c)] = remaining
        self.zombie_timers = new_timers

        for r, c in to_convert:
            self.obstacle_grid[r][c] = True
            self.grid[r][c] = -1  # 标记为障碍物

    # ── 快照/回滚 (策略模拟专用) ──────────────

    def clone(self) -> "Board":
        """深拷贝棋盘，用于策略模拟的多分支探索"""
        b = Board.__new__(Board)
        b.size = self.size
        b.grid = [row[:] for row in self.grid]
        b.score = self.score
        b.moves = self.moves
        b.max_tile = self.max_tile
        b.max_moves = self.max_moves
        b.status = self.status
        b.mode = self.mode
        b.decay_counter = [row[:] for row in self.decay_counter]
        b.bomb_positions = list(self.bomb_positions)
        b.zombie_timers = dict(self.zombie_timers)
        b.obstacle_grid = [row[:] for row in self.obstacle_grid]
        return b

    def get_available_moves(self) -> List[Direction]:
        """返回所有能改变棋盘的移动方向"""
        result = []
        for d in Direction:
            clone = self.clone()
            if clone.move(d):
                result.append(d)
        return result

    # ── 序列化 (用于 API 传输) ────────────────

    def to_dict(self) -> dict:
        """转为 JSON 可序列化的字典"""
        return {
            "grid": [row[:] for row in self.grid],
            "score": self.score,
            "moves": self.moves,
            "max_tile": self.max_tile,
            "status": self.status.value,
            "mode": self.mode.value,
            "bomb_positions": self.bomb_positions,
            "zombie_timers": {f"{r},{c}": v for (r, c), v in self.zombie_timers.items()},
            "obstacle_grid": [row[:] for row in self.obstacle_grid],
        }

    def print_board(self):
        """打印棋盘（调试用）"""
        bar = "-" * (self.size * 6 + 1)
        print(f"\n{bar}")
        for r in range(self.size):
            cells = []
            for c in range(self.size):
                if self.obstacle_grid[r][c]:
                    cells.append("  X  ")
                elif (r, c) in self.bomb_positions:
                    cells.append("  B  ")
                elif self.grid[r][c] == 0:
                    cells.append("  .  ")
                else:
                    cells.append(f"{self.grid[r][c]:^5d}")
            print("|" + "|".join(cells) + "|")
            print(bar)
        print(f"Score: {self.score} | Moves: {self.moves} | "
              f"Max: {self.max_tile} | Status: {self.status.value}")


# ═══════════════════════════════════════════════
# 游戏会话管理 (用于 WebSocket 实时对局)
# ═══════════════════════════════════════════════

@dataclass
class GameSession:
    """一局游戏的完整会话"""
    board: Board
    history: List[dict] = field(default_factory=list)  # 每步的棋盘快照
    hint_enabled: bool = False

    def apply_move(self, direction: Direction) -> dict:
        """执行一步并记录快照"""
        snapshot = self.board.to_dict()
        moved = self.board.move(direction)
        if moved:
            self.history.append(snapshot)
        return {"moved": moved, "state": self.board.to_dict()}

    def undo(self) -> Optional[dict]:
        """撤销上一步 — 从历史快照中恢复棋盘"""
        if not self.history:
            return None
        prev = self.history.pop()
        # 真正恢复棋盘状态
        self.board.grid = [row[:] for row in prev["grid"]]
        self.board.score = prev["score"]
        self.board.moves = prev["moves"]
        self.board.max_tile = prev["max_tile"]
        self.board.status = GameStatus(prev["status"])
        self.board.bomb_positions = [tuple(p) for p in prev.get("bomb_positions", [])]
        zt = prev.get("zombie_timers", {})
        self.board.zombie_timers = {tuple(map(int, k.split(","))): v for k, v in zt.items()}
        self.board.obstacle_grid = [row[:] for row in prev.get("obstacle_grid", [[False]*4]*4)]
        return prev


# ═══════════════════════════════════════════════
# 快速测试
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    print("=== 标准模式测试 ===")
    board = Board.new_game(GameMode.NORMAL)
    board.print_board()

    directions = list(Direction)
    while board.status == GameStatus.PLAYING:
        d = random.choice(directions)
        board.move(d)

    board.print_board()
    print(f"最终状态: {board.status.value}")
    print(f"总步数: {board.moves} | 最终得分: {board.score}")

    print("\n=== 暗黑模式测试 ===")
    board2 = Board.new_game(GameMode.DARK)
    for _ in range(20):
        d = random.choice(directions)
        board2.move(d)
    board2.print_board()
