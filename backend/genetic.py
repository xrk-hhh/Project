"""
[GA] 遗传算法进化引擎
===================
让策略权重通过自然选择自动进化！
- 种群管理 (Population)
- 锦标赛选择 (Tournament Selection)
- 单点交叉 (Single-Point Crossover)
- 高斯变异 (Gaussian Mutation)
- 混合适应度评估 (标准 + 暗黑 + 腐烂 + 僵尸)
- 多进程并行对战加速
- 进化历史追踪

用法:
    engine = GeneticEngine(population_size=80)
    champion = engine.evolve(generations=20, games_per_eval=500)
    print(champion.weights)  # 最优权重基因
"""

import random
import math
import time
import json
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from multiprocessing import Pool, cpu_count
from collections import defaultdict

from engine import Board, Direction, GameMode, GameStatus
from strategies import EvalFunctionStrategy


# ═══════════════════════════════════════════════
# 个体 (Individual) — 染色体 = 权重向量
# ═══════════════════════════════════════════════

# 基因维度定义 (v2.0: 6 → 10 维)
GENE_DIMS = [
    'smoothness', 'monotonicity', 'empty', 'max_corner',
    'merge_potential', 'clustering',
    'corner_preference',   # 0.0~3.0: 优先哪个角落
    'snake_pattern',       # 0.0~3.0: 选择哪种蛇形
    'depth_weight',        # -1.0~1.0: 搜索深度偏好
    'risk_tolerance',      # -0.5~0.5: 危险环境激进程度
]

# 默认基因范围
DEFAULT_GENE_RANGE = {
    'smoothness':        (-0.30, 0.0),
    'monotonicity':      (0.0, 0.50),
    'empty':             (0.0, 0.50),
    'max_corner':        (0.0, 0.40),
    'merge_potential':   (0.0, 0.30),
    'clustering':        (0.0, 0.20),
    'corner_preference': (0.0, 3.0),
    'snake_pattern':     (0.0, 3.0),
    'depth_weight':      (-1.0, 1.0),
    'risk_tolerance':    (-0.5, 0.5),
}


@dataclass
class Individual:
    """遗传算法个体 — 基因组 = EvalFunctionStrategy 的 10 个权重"""
    weights: Dict[str, float]
    fitness: float = 0.0
    generation: int = 0
    id: int = 0

    # 分解的适应度 (用于分析)
    fitness_breakdown: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def random(cls, gene_range: dict = None) -> "Individual":
        """随机生成个体"""
        gene_range = gene_range or DEFAULT_GENE_RANGE
        weights = {}
        for dim, (lo, hi) in gene_range.items():
            weights[dim] = lo + random.random() * (hi - lo)
        return cls(weights=weights)

    def clone(self) -> "Individual":
        return Individual(
            weights=dict(self.weights),
            fitness=self.fitness,
            generation=self.generation,
            id=self.id,
            fitness_breakdown=dict(self.fitness_breakdown),
        )

    def to_strategy(self) -> EvalFunctionStrategy:
        """转为可对战的策略实例"""
        return EvalFunctionStrategy(weights=dict(self.weights))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "weights": self.weights,
            "fitness": round(self.fitness, 1),
            "generation": self.generation,
            "fitness_breakdown": {k: round(v, 1) for k, v in self.fitness_breakdown.items()},
        }


# ═══════════════════════════════════════════════
# 遗传算子
# ═══════════════════════════════════════════════

def tournament_select(population: List[Individual], k: int = 3) -> Individual:
    """锦标赛选择: 随机选 k 个，返回适应度最高的"""
    contenders = random.sample(population, min(k, len(population)))
    return max(contenders, key=lambda ind: ind.fitness)


def crossover(parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
    """交叉: 基因 < 8 用单点交叉，>= 8 用双点交叉"""
    keys = list(GENE_DIMS)
    n = len(keys)
    child1_w = {}
    child2_w = {}

    if n < 8:
        # 单点交叉
        cp = random.randint(1, n - 1)
        for i, key in enumerate(keys):
            if i < cp:
                child1_w[key] = parent1.weights[key]
                child2_w[key] = parent2.weights[key]
            else:
                child1_w[key] = parent2.weights[key]
                child2_w[key] = parent1.weights[key]
    else:
        # 双点交叉
        cp1, cp2 = sorted(random.sample(range(1, n), 2))
        for i, key in enumerate(keys):
            if i < cp1 or i >= cp2:
                child1_w[key] = parent1.weights[key]
                child2_w[key] = parent2.weights[key]
            else:
                child1_w[key] = parent2.weights[key]
                child2_w[key] = parent1.weights[key]

    return Individual(weights=child1_w), Individual(weights=child2_w)


def mutate(individual: Individual, mutation_rate: float = 0.2,
           mutation_strength: float = 0.1,
           generation: int = 0, max_generations: int = 20) -> Individual:
    """自适应高斯变异: 变异率和强度随代数衰减

    mutation_rate(g)  = 0.3 × (1 - g/G)^0.5
    mutation_strength(g) = 0.15 × (1 - g/G)
    """
    if max_generations > 0:
        decay = (1 - generation / max_generations)
        mutation_rate = 0.3 * (decay ** 0.5)
        mutation_strength = 0.15 * decay

    gene_range = DEFAULT_GENE_RANGE
    new_weights = {}
    for key in GENE_DIMS:
        if random.random() < mutation_rate:
            delta = random.gauss(0, mutation_strength)
            new_val = individual.weights[key] + delta
            lo, hi = gene_range[key]
            new_weights[key] = max(lo, min(hi, new_val))
        else:
            new_weights[key] = individual.weights[key]
    return Individual(weights=new_weights)


# ═══════════════════════════════════════════════
# 适应度评估
# ═══════════════════════════════════════════════

def _evaluate_one_game(weights: Dict[str, float], mode: GameMode) -> dict:
    """用给定权重玩一局游戏，返回结果"""
    strategy = EvalFunctionStrategy(weights=weights)
    board = Board.new_game(mode)

    while board.status == GameStatus.PLAYING:
        move = strategy.get_move(board)
        if move is None:
            break
        board.move(move)

    return {
        "score": board.score,
        "max_tile": board.max_tile,
        "moves": board.moves,
        "won": board.status == GameStatus.WON,
        "mode": mode.value,
    }


def _evaluate_batch(args) -> List[dict]:
    """评估一批游戏 (用于多进程)"""
    weights, mode, n_games = args
    results = []
    for _ in range(n_games):
        results.append(_evaluate_one_game(weights, mode))
    return results


def _compute_tile_fitness(max_tile: int) -> float:
    """平滑方块适应度 — log2(tile)^3 × 50 产生连续梯度

    tile    log2  log2^3  fitness
    64       6     216     10,800
    128      7     343     17,150
    256      8     512     25,600
    512      9     729     36,450
    1024    10    1000     50,000
    2048    11    1331     66,550
    4096    12    1728     86,400

    梯度从 256→512 (+42%) 到 1024→2048 (+33%)，持续引导进化。
    比里程碑奖励更平滑，即使没达到 2048 也有方向性信号。
    """
    if max_tile <= 2:
        return 0
    return (math.log2(max_tile) ** 3) * 50


def evaluate_fitness(individual: Individual, games_per_eval: int = 500,
                     mixed: bool = True, n_workers: int = None) -> float:
    """
    评估个体适应度 (v4.0: 平滑 Tile 梯度 + 分数)

    公式: fitness = avg_score + avg_tile_fitness

    平滑 log^3 梯度确保即使没有个体达到 2048，GA 也能感知方向。
    512→1024 的适应度差 (~13,500) 远大于分数波动，主导选择压力。
    """
    n_workers = n_workers or max(1, cpu_count() - 2)

    if mixed:
        allocations = [
            (GameMode.NORMAL, int(games_per_eval * 0.7)),
            (GameMode.DARK,   int(games_per_eval * 0.1)),
            (GameMode.DECAY,  int(games_per_eval * 0.1)),
            (GameMode.ZOMBIE, int(games_per_eval * 0.1)),
        ]
    else:
        allocations = [(GameMode.NORMAL, games_per_eval)]

    all_results = []
    tasks = [(individual.weights, mode, ng) for mode, ng in allocations if ng > 0]

    # Windows 兼容：优先尝试多进程，失败则回退到单进程
    try:
        if n_workers > 1:
            with Pool(n_workers) as pool:
                for results in pool.map(_evaluate_batch, tasks):
                    all_results.extend(results)
        else:
            for task in tasks:
                all_results.extend(_evaluate_batch(task))
    except (OSError, RuntimeError, AttributeError):
        # 多进程失败时回退到顺序执行（Windows spawn 常见）
        for task in tasks:
            all_results.extend(_evaluate_batch(task))

    # 计算综合适应度
    if not all_results:
        return 0.0

    # 按模式分组统计
    by_mode = defaultdict(list)
    for r in all_results:
        by_mode[r['mode']].append(r)

    breakdown = {}
    total_fitness = 0.0

    mode_weights = {
        'normal': 0.7,
        'dark': 0.1,
        'decay': 0.1,
        'zombie': 0.1,
    }

    for mode_val, results in by_mode.items():
        if not results:
            continue
        avg_score = sum(r['score'] for r in results) / len(results)
        avg_max = sum(r['max_tile'] for r in results) / len(results)

        # 新适应度 v4.0: avg_score + avg(tile_fitness)
        # 平滑 log^3 梯度，不需要里程碑
        tile_fitnesses = sum(_compute_tile_fitness(r['max_tile']) for r in results)
        avg_tile_fitness = tile_fitnesses / len(results)
        mode_fitness = avg_score + avg_tile_fitness
        breakdown[mode_val] = mode_fitness
        total_fitness += mode_fitness * mode_weights.get(mode_val, 0.25)

    individual.fitness = total_fitness
    individual.fitness_breakdown = breakdown
    return total_fitness


# ═══════════════════════════════════════════════
# 遗传算法引擎
# ═══════════════════════════════════════════════

@dataclass
class GenerationStats:
    """一代的统计信息"""
    gen: int
    best_fitness: float
    avg_fitness: float
    worst_fitness: float
    best_weights: Dict[str, float]
    diversity: float  # 种群多样性 (平均两两个体欧氏距离)
    fitness_breakdown: Dict[str, float]


class GeneticEngine:
    """遗传算法进化引擎"""

    def __init__(self, population_size: int = 60, mutation_rate: float = 0.25,
                 crossover_rate: float = 0.85, elitism_count: int = 6,
                 tournament_k: int = 4):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism_count = elitism_count
        self.tournament_k = tournament_k

        self.population: List[Individual] = []
        self.history: List[GenerationStats] = []
        self.best_ever: Optional[Individual] = None
        self.generation = 0

    def initialize(self) -> List[Individual]:
        """初始化随机种群"""
        self.population = [Individual.random() for _ in range(self.population_size)]
        for i, ind in enumerate(self.population):
            ind.id = i
        self.generation = 0
        self.best_ever = None
        self.history = []
        self._elite_pool: List[Individual] = []  # 历史 top 精英（对抗训练用）
        return self.population

    def _compute_diversity(self, population: List[Individual]) -> float:
        """计算种群多样性 (个体间平均欧氏距离)"""
        if len(population) <= 1:
            return 0.0
        dists = []
        for i in range(min(len(population), 20)):  # 采样计算节省时间
            for j in range(i + 1, min(len(population), 20)):
                d = math.sqrt(
                    sum((population[i].weights[k] - population[j].weights[k]) ** 2
                        for k in GENE_DIMS)
                )
                dists.append(d)
        return sum(dists) / len(dists) if dists else 0.0

    def step(self, games_per_eval: int = 500, mixed: bool = True,
             n_workers: int = None) -> GenerationStats:
        """执行一代进化"""
        start_time = time.time()

        # 1. 评估适应度
        print(f"  [Gen {self.generation}] Evaluating {len(self.population)} individuals "
              f"({games_per_eval} games each)...")
        for i, ind in enumerate(self.population):
            evaluate_fitness(ind, games_per_eval, mixed, n_workers)
            if (i + 1) % 10 == 0:
                print(f"    ... {i + 1}/{len(self.population)} evaluated")

        # 排序
        self.population.sort(key=lambda ind: ind.fitness, reverse=True)

        # 多样性保护：惩罚与精英过于相似的个体（克隆惩罚）
        if len(self.population) >= 10:
            elites = self.population[:self.elitism_count]
            for j in range(self.elitism_count, len(self.population)):
                ind = self.population[j]
                max_sim = max(
                    1.0 - math.sqrt(sum((ind.weights[k] - e.weights[k])**2 for k in GENE_DIMS))
                    for e in elites
                )
                if max_sim > 0.95:  # 相似度 > 95% = 几乎克隆
                    ind.fitness *= 0.95  # 5% 惩罚

        # 重新排序（惩罚可能改变顺序）
        self.population.sort(key=lambda ind: ind.fitness, reverse=True)

        # 记录统计
        best = self.population[0]
        avg_fit = sum(ind.fitness for ind in self.population) / len(self.population)
        worst = self.population[-1]
        diversity = self._compute_diversity(self.population)

        stats = GenerationStats(
            gen=self.generation,
            best_fitness=best.fitness,
            avg_fitness=avg_fit,
            worst_fitness=worst.fitness,
            best_weights=dict(best.weights),
            diversity=diversity,
            fitness_breakdown=dict(best.fitness_breakdown),
        )
        self.history.append(stats)

        # 更新历史最佳 + 精英池
        if self.best_ever is None or best.fitness > self.best_ever.fitness:
            self.best_ever = best.clone()
            self.best_ever.generation = self.generation

        # 维护 top 5 历史精英池
        self._elite_pool.append(best.clone())
        self._elite_pool.sort(key=lambda ind: ind.fitness, reverse=True)
        if len(self._elite_pool) > 5:
            self._elite_pool = self._elite_pool[:5]

        # 2. 精英保留
        new_population = [self.population[i].clone()
                          for i in range(self.elitism_count)]

        # 3. 生成新种群
        while len(new_population) < self.population_size:
            parent1 = tournament_select(self.population, self.tournament_k)
            parent2 = tournament_select(self.population, self.tournament_k)

            if random.random() < self.crossover_rate:
                child1, child2 = crossover(parent1, parent2)
            else:
                child1, child2 = parent1.clone(), parent2.clone()

            # 自适应变异率/强度衰减
            child1 = mutate(child1, self.mutation_rate, 0.1,
                           self.generation, self.generation + 1)
            child2 = mutate(child2, self.mutation_rate, 0.1,
                           self.generation, self.generation + 1)

            child1.generation = self.generation + 1
            child2.generation = self.generation + 1

            new_population.append(child1)
            if len(new_population) < self.population_size:
                new_population.append(child2)

        # 截断到种群大小
        self.population = new_population[:self.population_size]
        self.generation += 1

        elapsed = time.time() - start_time
        print(f"  [Gen {self.generation - 1}] Best: {stats.best_fitness:.1f} | "
              f"Avg: {stats.avg_fitness:.1f} | Diversity: {stats.diversity:.4f} | "
              f"Time: {elapsed:.1f}s")

        return stats

    def evolve(self, generations: int = 15, games_per_eval: int = 80,
               mixed: bool = False, n_workers: int = None) -> Individual:
        """完整进化循环"""
        if not self.population:
            self.initialize()

        print(f"\n{'='*60}")
        print(f"[GA] 遗传算法进化开始")
        print(f"   种群: {self.population_size} | 代数: {generations} | "
              f"评估局数/个体: {games_per_eval}")
        print(f"   混合评估: {'是' if mixed else '否'} | "
              f"并行: {n_workers or max(1, cpu_count()-2)} 进程")
        print(f"{'='*60}\n")

        total_start = time.time()

        for gen in range(generations):
            self.step(games_per_eval, mixed, n_workers)

        total_elapsed = time.time() - total_start
        print(f"\n{'='*60}")
        print(f"[Champion] 进化完成！总用时: {total_elapsed:.0f}s "
              f"({total_elapsed / 60:.1f}min)")
        print(f"   最优个体 (Gen {self.best_ever.generation}): "
              f"适应度 = {self.best_ever.fitness:.1f}")
        print(f"   权重: {self.best_ever.weights}")
        print(f"{'='*60}")

        return self.best_ever

    def get_history_json(self) -> str:
        """导出进化历史为 JSON"""
        return json.dumps([{
            "gen": s.gen,
            "best": round(s.best_fitness, 1),
            "avg": round(s.avg_fitness, 1),
            "worst": round(s.worst_fitness, 1),
            "diversity": round(s.diversity, 4),
            "best_weights": s.best_weights,
            "fitness_breakdown": s.fitness_breakdown,
        } for s in self.history], indent=2)

    def get_population_snapshot(self) -> List[dict]:
        """获取当前种群的快照 (用于 PCA 可视化)"""
        return [ind.to_dict() for ind in self.population]


# ═══════════════════════════════════════════════
# 便捷函数: 快速运行进化
# ═══════════════════════════════════════════════

def evolve_default_strategy(pop_size: int = 60, generations: int = 15,
                            games_per_eval: int = 80) -> Individual:
    """使用默认参数运行进化"""
    engine = GeneticEngine(population_size=pop_size)
    return engine.evolve(generations=generations, games_per_eval=games_per_eval, mixed=False)


def load_champion_strategy(data_dir: str = None) -> "EvalFunctionStrategy":
    """从 data/champion_genes.json 加载冠军策略"""
    import json
    from pathlib import Path

    if data_dir is None:
        data_dir = Path(__file__).parent.parent / "data"
    else:
        data_dir = Path(data_dir)

    path = data_dir / "champion_genes.json"
    if path.exists():
        data = json.loads(path.read_text(encoding='utf-8'))
        weights = data.get('weights', {})
        # Use a subclass to set name/level (name is a property)
        class GeneticEval(EvalFunctionStrategy):
            name = "Genetic"
            level = 5
        return GeneticEval(weights=weights)
    return None


# ═══════════════════════════════════════════════
# 小规模测试
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()

    # Windows 快速测试用单进程，避免 spawn 问题
    import sys
    n_procs = 1 if sys.platform == 'win32' else None

    print("遗传算法小规模测试 (种群 10, 3 代, 50 局/个体)\n")

    engine = GeneticEngine(population_size=10)
    champion = engine.evolve(generations=3, games_per_eval=50, mixed=True, n_workers=n_procs)

    print("\n--- 进化历史 ---")
    for s in engine.history:
        print(f"  Gen {s.gen}: Best={s.best_fitness:.1f}  "
              f"Avg={s.avg_fitness:.1f}  Div={s.diversity:.4f}")

    print(f"\n[Champion] 冠军权重: {champion.weights}")
    print(f"[Champion] 冠军适应度: {champion.fitness:.1f}")

    # 与默认手工权重对比
    print("\n--- 与手工权重对比 (各 100 局) ---")
    default = EvalFunctionStrategy()
    evolved = champion.to_strategy()

    for label, strategy in [("手工权重", default), ("进化权重", evolved)]:
        results = []
        for _ in range(100):
            b = Board.new_game()
            while b.status == GameStatus.PLAYING:
                m = strategy.get_move(b)
                if m is None: break
                b.move(m)
            results.append((b.score, b.max_tile))
        avg_score = sum(r[0] for r in results) / len(results)
        avg_max = sum(r[1] for r in results) / len(results)
        wins = sum(1 for r in results if r[1] >= 2048)
        print(f"  {label}: Avg Score={avg_score:.0f}, "
              f"Avg Max={avg_max:.0f}, 2048 Rate={wins}/{len(results)}")
