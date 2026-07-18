"""
🏟️ 策略竞技场 + 统计引擎
=========================
- 批量对战框架
- 锦标赛淘汰赛
- 消融实验
- 策略排行榜
- 人类 vs AI 对照实验
- 赛后数据持久化
"""

import json
import time
import random
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Callable
from collections import defaultdict
from pathlib import Path

from engine import Board, Direction, GameMode, GameStatus
from strategies import (
    Strategy, ALL_STRATEGIES, get_strategy,
    CornerStrategy, SnakeStrategy, GreedyStrategy, MaxEmptyStrategy,
    EvalFunctionStrategy, ExpectimaxStrategy, MCTSStrategy, AdaptiveStrategy
)
from genetic import Individual

# ═══════════════════════════════════════════════
# 对战结果
# ═══════════════════════════════════════════════

@dataclass
class GameResult:
    """单局游戏结果"""
    strategy_name: str
    score: int
    max_tile: int
    moves: int
    reached_2048: bool
    status: str
    mode: str = "normal"
    duration_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy_name,
            "score": self.score,
            "max_tile": self.max_tile,
            "moves": self.moves,
            "reached_2048": self.reached_2048,
            "status": self.status,
            "mode": self.mode,
            "duration_ms": round(self.duration_ms, 1),
        }


@dataclass
class StrategyStats:
    """策略统计数据"""
    strategy_name: str
    total_games: int = 0
    wins: int = 0  # 达到 2048
    total_score: int = 0
    total_moves: int = 0
    max_tile_ever: int = 0
    best_score: int = 0
    results: List[GameResult] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        return self.wins / self.total_games if self.total_games > 0 else 0.0

    @property
    def avg_score(self) -> float:
        return self.total_score / self.total_games if self.total_games > 0 else 0.0

    @property
    def avg_moves(self) -> float:
        return self.total_moves / self.total_games if self.total_games > 0 else 0.0

    @property
    def avg_max_tile(self) -> float:
        return sum(r.max_tile for r in self.results) / len(self.results) if self.results else 0.0

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy_name,
            "total_games": self.total_games,
            "win_rate": round(self.win_rate * 100, 1),
            "avg_score": round(self.avg_score, 1),
            "avg_moves": round(self.avg_moves, 1),
            "avg_max_tile": round(self.avg_max_tile, 1),
            "max_tile_ever": self.max_tile_ever,
            "best_score": self.best_score,
            "tile_distribution": self._tile_distribution(),
        }

    def _tile_distribution(self) -> dict:
        """最大数字分布"""
        dist = defaultdict(int)
        for r in self.results:
            # 分组: <256, 256-511, 512-1023, 1024-2047, >=2048
            t = r.max_tile
            if t >= 2048: dist["2048+"] += 1
            elif t >= 1024: dist["1024-2047"] += 1
            elif t >= 512: dist["512-1023"] += 1
            elif t >= 256: dist["256-511"] += 1
            else: dist["<256"] += 1
        return dict(dist)


# ═══════════════════════════════════════════════
# 批量对战
# ═══════════════════════════════════════════════

def run_batch(strategy: Strategy, n_games: int = 100,
              mode: GameMode = GameMode.NORMAL,
              progress_callback: Callable = None) -> StrategyStats:
    """对单个策略进行 N 局批量对战"""
    stats = StrategyStats(strategy_name=strategy.name)

    for i in range(n_games):
        t0 = time.time()
        board = Board.new_game(mode)

        while board.status in (GameStatus.PLAYING, GameStatus.WON):
            move = strategy.get_move(board)
            if move is None:
                break
            board.move(move)

        elapsed = (time.time() - t0) * 1000

        result = GameResult(
            strategy_name=strategy.name,
            score=board.score,
            max_tile=board.max_tile,
            moves=board.moves,
            reached_2048=board.max_tile >= 2048,
            status=board.status.value,
            mode=mode.value,
            duration_ms=elapsed,
        )

        stats.total_games += 1
        stats.total_score += result.score
        stats.total_moves += result.moves
        stats.max_tile_ever = max(stats.max_tile_ever, result.max_tile)
        stats.best_score = max(stats.best_score, result.score)
        if result.reached_2048:
            stats.wins += 1
        stats.results.append(result)

        if progress_callback:
            progress_callback(i + 1, n_games, stats)

    return stats


def run_multi_batch(strategies: List[Strategy], n_games: int = 100,
                    mode: GameMode = GameMode.NORMAL) -> Dict[str, StrategyStats]:
    """多个策略批量对战"""
    results = {}
    for i, strategy in enumerate(strategies):
        print(f"  [{i+1}/{len(strategies)}] {strategy.name} ({n_games} games)...")
        t0 = time.time()
        stats = run_batch(strategy, n_games, mode)
        elapsed = time.time() - t0
        print(f"    Win: {stats.win_rate*100:.1f}% | "
              f"Avg Score: {stats.avg_score:.0f} | "
              f"Time: {elapsed:.1f}s")
        results[strategy.name] = stats
    return results


# ═══════════════════════════════════════════════
# 锦标赛淘汰赛
# ═══════════════════════════════════════════════

@dataclass
class TournamentMatch:
    """一场淘汰赛对决"""
    strategy_a: str
    strategy_b: str
    score_a: int
    score_b: int
    winner: str
    games_played: int


class Tournament:
    """策略锦标赛（淘汰制）"""

    def __init__(self, strategies: List[Strategy], games_per_match: int = 5,
                 mode: GameMode = GameMode.NORMAL):
        self.strategies = {s.name: s for s in strategies}
        self.games_per_match = games_per_match
        self.mode = mode
        self.matches: List[TournamentMatch] = []
        self.rounds: List[List[str]] = []  # 每轮的幸存者

    def run(self) -> Tuple[str, List[TournamentMatch]]:
        """运行锦标赛，返回 (冠军, 所有对局)"""
        # 从所有策略开始
        remaining = list(self.strategies.keys())
        random.shuffle(remaining)
        self.rounds.append(list(remaining))

        round_num = 1
        while len(remaining) > 1:
            print(f"\n  --- Round {round_num}: {len(remaining)} contenders ---")
            next_round = []

            # 两两配对
            for i in range(0, len(remaining), 2):
                if i + 1 >= len(remaining):
                    # 奇数个：轮空晋级
                    next_round.append(remaining[i])
                    print(f"    {remaining[i]} -> BYE")
                    continue

                name_a, name_b = remaining[i], remaining[i + 1]
                winner, match = self._play_match(name_a, name_b)
                self.matches.append(match)
                next_round.append(winner)

                print(f"    {name_a} vs {name_b}: {winner} wins "
                      f"({match.score_a}-{match.score_b})")

            remaining = next_round
            self.rounds.append(list(remaining))
            round_num += 1

        champion = remaining[0] if remaining else "None"
        print(f"\n  [Champion] Champion: {champion}")
        return champion, self.matches

    def _play_match(self, name_a: str, name_b: str) -> Tuple[str, TournamentMatch]:
        """一场对决：N 局中对战，总分高者胜"""
        strategy_a = self.strategies[name_a]
        strategy_b = self.strategies[name_b]

        total_a, total_b = 0, 0
        for _ in range(self.games_per_match):
            # 使用相同初始棋盘种子进行公平对比
            board = Board.new_game(self.mode)

            # Strategy A plays on clone
            board_a = board.clone()
            while board_a.status == GameStatus.PLAYING:
                move = strategy_a.get_move(board_a)
                if move is None: break
                board_a.move(move)
            total_a += board_a.score

            # Strategy B plays on same starting board
            board_b = board.clone()
            while board_b.status == GameStatus.PLAYING:
                move = strategy_b.get_move(board_b)
                if move is None: break
                board_b.move(move)
            total_b += board_b.score

        winner = name_a if total_a >= total_b else name_b
        match = TournamentMatch(
            strategy_a=name_a, strategy_b=name_b,
            score_a=total_a, score_b=total_b,
            winner=winner, games_played=self.games_per_match,
        )
        return winner, match

    def to_dict(self) -> dict:
        return {
            "champion": self.rounds[-1][0] if self.rounds and self.rounds[-1] else None,
            "rounds": self.rounds,
            "matches": [{
                "a": m.strategy_a, "b": m.strategy_b,
                "score_a": m.score_a, "score_b": m.score_b,
                "winner": m.winner, "games": m.games_played,
            } for m in self.matches],
        }


# ═══════════════════════════════════════════════
# 消融实验
# ═══════════════════════════════════════════════

def run_ablation_study(base_strategy: EvalFunctionStrategy = None,
                       n_games: int = 100) -> List[dict]:
    """
    消融实验：逐个移除评估维度，量化每个维度的贡献。

    返回每个维度的贡献度百分比。
    """
    if base_strategy is None:
        base_strategy = EvalFunctionStrategy()

    base_weights = dict(base_strategy.weights)
    dims = list(base_weights.keys())

    # 基准性能
    print(f"  基准评估 ({n_games} games)...")
    base_stats = run_batch(base_strategy, n_games)
    base_score = base_stats.avg_score

    results = []
    for dim in dims:
        # 移除该维度（设权重为 0）
        ablated_weights = dict(base_weights)
        ablated_weights[dim] = 0.0
        ablated = EvalFunctionStrategy(weights=ablated_weights)

        print(f"  移除 {dim} ({n_games} games)...")
        ablated_stats = run_batch(ablated, n_games)
        ablated_score = ablated_stats.avg_score

        # 贡献度 = (基准 - 移除后) / 基准
        contribution = (base_score - ablated_score) / max(base_score, 1) * 100
        results.append({
            "dimension": dim,
            "base_avg_score": round(base_score, 1),
            "ablated_avg_score": round(ablated_score, 1),
            "contribution_pct": round(contribution, 1),
            "ablated_win_rate": round(ablated_stats.win_rate * 100, 1),
        })

    # 按贡献度排序
    results.sort(key=lambda r: r["contribution_pct"], reverse=True)
    return results


# ═══════════════════════════════════════════════
# 人类 vs AI 对照实验
# ═══════════════════════════════════════════════

@dataclass
class HumanExperiment:
    """人类对照实验数据"""
    player_name: str
    no_assist_results: List[GameResult] = field(default_factory=list)
    with_assist_results: List[GameResult] = field(default_factory=list)

    def add_result(self, result: GameResult, had_assist: bool):
        if had_assist:
            self.with_assist_results.append(result)
        else:
            self.no_assist_results.append(result)

    def compare(self) -> dict:
        """生成 A/B 对比报告"""
        def _stats(results: List[GameResult]) -> dict:
            if not results:
                return {"count": 0, "avg_score": 0, "avg_max": 0, "win_rate": 0}
            return {
                "count": len(results),
                "avg_score": round(sum(r.score for r in results) / len(results), 1),
                "avg_max": round(sum(r.max_tile for r in results) / len(results), 1),
                "win_rate": round(sum(1 for r in results if r.reached_2048) / len(results) * 100, 1),
            }

        no_ast = _stats(self.no_assist_results)
        with_ast = _stats(self.with_assist_results)

        improvement = {}
        if no_ast["count"] > 0 and with_ast["count"] > 0:
            improvement["score_pct"] = round(
                (with_ast["avg_score"] - no_ast["avg_score"]) / max(no_ast["avg_score"], 1) * 100, 1)
            improvement["max_tile_pct"] = round(
                (with_ast["avg_max"] - no_ast["avg_max"]) / max(no_ast["avg_max"], 1) * 100, 1)

        return {
            "player": self.player_name,
            "no_assist": no_ast,
            "with_assist": with_ast,
            "improvement": improvement,
        }


# ═══════════════════════════════════════════════
# 持久化
# ═══════════════════════════════════════════════

RESULTS_DIR = Path(__file__).parent.parent / "data"

def save_results(data: dict, filename: str):
    """保存结果到 JSON"""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / filename
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"Results saved to {path}")


def load_results(filename: str) -> dict:
    """加载结果"""
    path = RESULTS_DIR / filename
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    return {}


# ═══════════════════════════════════════════════
# 快速测试
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 50)
    print("策略批量对战测试 (每种 30 局)")
    print("=" * 50)

    strategies = ALL_STRATEGIES[:4]  # Level 1 only for quick test
    results = run_multi_batch(strategies, n_games=30)

    print("\n--- 排行榜 ---")
    ranked = sorted(results.values(), key=lambda s: s.avg_score, reverse=True)
    for i, stats in enumerate(ranked):
        print(f"  {i+1}. {stats.strategy_name:15s} | "
              f"Win: {stats.win_rate*100:5.1f}% | "
              f"Avg: {stats.avg_score:8.0f} | "
              f"Max: {stats.avg_max_tile:6.0f}")

    # 消融实验
    print("\n--- 消融实验 (EvalFunction, 30 games/dim) ---")
    ablation = run_ablation_study(n_games=30)
    for r in ablation:
        print(f"  {r['dimension']:20s} | "
              f"Contribution: {r['contribution_pct']:5.1f}% | "
              f"Ablated Score: {r['ablated_avg_score']:7.0f}")
