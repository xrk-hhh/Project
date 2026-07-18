"""
核心模块单元测试
================
覆盖 engine.py, strategies.py, genetic.py, n_tuple.py
"""

import sys, math, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from engine import Board, Direction, GameMode, GameStatus
from strategies import (
    ALL_STRATEGIES, CornerStrategy, SnakeStrategy, GreedyStrategy,
    MaxEmptyStrategy, EvalFunctionStrategy, ExpectimaxStrategy,
    MCTSStrategy, AdaptiveStrategy, get_strategy,
)
from genetic import (
    GeneticEngine, Individual, GENE_DIMS, DEFAULT_GENE_RANGE,
    crossover, mutate, tournament_select,
)


class TestEngine(unittest.TestCase):
    """游戏引擎测试"""

    def test_new_game(self):
        b = Board.new_game()
        self.assertEqual(b.status, GameStatus.PLAYING)
        self.assertEqual(b.moves, 0)
        # 应该有 2 个初始方块
        filled = sum(1 for r in range(4) for c in range(4) if b.grid[r][c] > 0)
        self.assertEqual(filled, 2)

    def test_move_changes_board(self):
        b = Board.new_game()
        old = [row[:] for row in b.grid]
        moved = b.move(Direction.LEFT)
        new = [row[:] for row in b.grid]
        # 移动可能改变或不改变棋盘（取决于初始布局）
        if moved:
            self.assertNotEqual(old, new)

    def test_clone_independent(self):
        b = Board.new_game()
        c = b.clone()
        c.move(Direction.LEFT)
        # 克隆不影响原始
        self.assertEqual(b.moves, 0)

    def test_available_moves(self):
        b = Board.new_game()
        moves = b.get_available_moves()
        self.assertTrue(len(moves) >= 1)
        for d in moves:
            self.assertIsInstance(d, Direction)

    def test_game_modes(self):
        for mode in [GameMode.NORMAL, GameMode.DARK, GameMode.DECAY, GameMode.ZOMBIE]:
            b = Board.new_game(mode)
            self.assertEqual(b.mode, mode)

    def test_max_moves_limit(self):
        b = Board.new_game()
        b.max_moves = 5
        for _ in range(5):
            d = b.get_available_moves()
            if d:
                b.move(d[0])
        self.assertTrue(b.moves >= 5)


class TestStrategies(unittest.TestCase):
    """策略测试"""

    def setUp(self):
        self.board = Board.new_game()

    def test_all_strategies_return_valid_direction(self):
        for s in ALL_STRATEGIES:
            with self.subTest(strategy=s.name):
                d = s.get_move(self.board)
                self.assertIsNotNone(d, f"{s.name} returned None")
                self.assertIn(d, Direction, f"{s.name} returned invalid direction")

    def test_get_strategy_by_name(self):
        for s in ALL_STRATEGIES:
            found = get_strategy(s.name.lower())
            self.assertIsNotNone(found, f"'{s.name}' not found")
            self.assertEqual(found.name, s.name)

    def test_eval_function_all_dims(self):
        e = EvalFunctionStrategy()
        score = e.evaluate(self.board)
        self.assertIsInstance(score, float)
        self.assertTrue(math.isfinite(score))

    def test_eval_function_10_dims(self):
        # 验证 10 维权重
        w = EvalFunctionStrategy().weights
        self.assertEqual(len(w), 10)
        for dim in GENE_DIMS:
            self.assertIn(dim, w)

    def test_eval_function_corner_smooth(self):
        # 邻近的 corner_preference 值应产生相近分数
        e = EvalFunctionStrategy()
        scores = []
        for cp in [1.0, 1.1, 1.2, 1.5, 2.0]:
            e.weights['corner_preference'] = cp
            scores.append(e._corner_pref_score(self.board))
        # 检查无剧烈跳变（最大相邻差 < 50）
        diffs = [abs(scores[i+1]-scores[i]) for i in range(len(scores)-1)]
        self.assertLess(max(diffs), 50, f"corner_pref not smooth: {diffs}")

    def test_mcts_progressive_sims(self):
        s = MCTSStrategy()
        b = Board.new_game()
        sims = s._adaptive_simulations(b)
        self.assertEqual(sims, 300)  # 空格=14，开局

        # 5 empty cells → midgame → 600 sims
        b.grid = [[2,4,8,16],[32,0,0,256],[512,0,0,256],[128,0,32,16]]
        sims = s._adaptive_simulations(b)
        self.assertEqual(sims, 600)

    def test_expectimax_adaptive_depth(self):
        e = ExpectimaxStrategy()
        b = Board.new_game()
        d = e._adaptive_depth(b)
        self.assertEqual(d, 2)  # 空格=14，浅搜索

        b.grid = [[2,4,8,16],[32,64,128,256],[512,1024,512,256],[128,64,32,0]]
        d = e._adaptive_depth(b)
        self.assertGreaterEqual(d, 6)  # 空格=1，深搜索

    def test_adaptive_strategy(self):
        a = AdaptiveStrategy()
        d = a.get_move(self.board)
        self.assertIsNotNone(d)
        # 危险检测应在有效范围
        self.assertGreaterEqual(a.danger_level, 0.0)
        self.assertLessEqual(a.danger_level, 1.0)


class TestGenetic(unittest.TestCase):
    """遗传算法测试"""

    def test_gene_dims_count(self):
        self.assertEqual(len(GENE_DIMS), 10)

    def test_individual_random(self):
        ind = Individual.random()
        self.assertEqual(len(ind.weights), 10)
        for dim in GENE_DIMS:
            self.assertIn(dim, ind.weights)
            lo, hi = DEFAULT_GENE_RANGE[dim]
            self.assertGreaterEqual(ind.weights[dim], lo)
            self.assertLessEqual(ind.weights[dim], hi)

    def test_individual_to_strategy(self):
        ind = Individual.random()
        s = ind.to_strategy()
        d = s.get_move(Board.new_game())
        self.assertIsNotNone(d)

    def test_crossover_produces_10_dims(self):
        p1, p2 = Individual.random(), Individual.random()
        c1, c2 = crossover(p1, p2)
        self.assertEqual(len(c1.weights), 10)
        self.assertEqual(len(c2.weights), 10)

    def test_mutate_stays_in_range(self):
        ind = Individual.random()
        m = mutate(ind, generation=0, max_generations=20)
        for dim in GENE_DIMS:
            lo, hi = DEFAULT_GENE_RANGE[dim]
            self.assertGreaterEqual(m.weights[dim], lo - 0.01)
            self.assertLessEqual(m.weights[dim], hi + 0.01)

    def test_tournament_select(self):
        pop = [Individual.random() for _ in range(10)]
        for ind in pop:
            ind.fitness = sum(abs(v) for v in ind.weights.values())
        winner = tournament_select(pop, k=3)
        self.assertIsNotNone(winner)
        self.assertIn(winner, pop)

    def test_engine_mini_evolution(self):
        import multiprocessing
        multiprocessing.freeze_support()
        engine = GeneticEngine(population_size=4)
        champ = engine.evolve(generations=2, games_per_eval=10, mixed=False, n_workers=1)
        self.assertIsNotNone(champ)
        self.assertEqual(len(champ.weights), 10)
        self.assertEqual(len(engine.history), 2)


class TestNTuple(unittest.TestCase):
    """N-Tuple 测试"""

    def test_lut_groups(self):
        from n_tuple import TUPLE_GROUPS
        self.assertEqual(len(TUPLE_GROUPS), 8)
        for group in TUPLE_GROUPS:
            self.assertGreaterEqual(len(group), 4)

    def test_tile_to_index(self):
        from n_tuple import tile_to_index
        self.assertEqual(tile_to_index(0), 0)
        self.assertEqual(tile_to_index(2), 1)
        self.assertEqual(tile_to_index(4), 2)
        self.assertEqual(tile_to_index(8), 3)
        self.assertEqual(tile_to_index(2048), 11)

    def test_lut_set_get(self):
        from n_tuple import NTupleLUT, TUPLE_GROUPS
        lut = NTupleLUT(TUPLE_GROUPS[0])
        grid = [[2,4,8,16],[0,0,0,0],[0,0,0,0],[0,0,0,0]]
        lut.set(grid, 100.0)
        val = lut.get(grid)
        self.assertAlmostEqual(val, 100.0, places=1)

    def test_evaluator_training(self):
        from n_tuple import train_n_tuple, NTupleEvaluator
        evaluator = train_n_tuple(n_games=20, lr=0.01)
        self.assertGreater(evaluator.stats()['total_entries'], 0)

    def test_save_load(self):
        from n_tuple import train_n_tuple, NTupleEvaluator
        import tempfile, os
        evaluator = train_n_tuple(n_games=10, lr=0.01)
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            path = f.name
        try:
            evaluator.save(path)
            e2 = NTupleEvaluator()
            self.assertTrue(e2.load(path))
        finally:
            os.unlink(path)


class TestMore(unittest.TestCase):
    """补充测试 — 边界和集成"""

    def test_game_session_undo_empty(self):
        from engine import GameSession, Board
        s = GameSession(board=Board.new_game())
        self.assertIsNone(s.undo())

    def test_mcts_node_ucb1_inf(self):
        from strategies import MCTSNode
        from engine import Direction
        n = MCTSNode(untried_moves=[Direction.LEFT])
        self.assertEqual(n.ucb1(10), float('inf'))

    def test_expectimax_pruning_negative(self):
        from strategies import ExpectimaxStrategy
        from engine import Board
        e = ExpectimaxStrategy(depth=2)
        b = Board.new_game()
        b.grid = [[2,4,8,16],[32,64,128,256],[512,1024,512,256],[128,64,32,16]]
        d = e.get_move(b)
        self.assertIsNotNone(d)

    def test_strategy_weighted_hint(self):
        from engine import Board, Direction
        from strategies import ALL_STRATEGIES
        hint_weights = {'Genetic': 10, 'Greedy': 5, 'Corner': 1}
        b = Board.new_game()
        vote_count = {d.value: 0.0 for d in Direction}
        for s in ALL_STRATEGIES:
            if s.name in hint_weights:
                m = s.get_move(b)
                if m: vote_count[m.value] += hint_weights[s.name]
        self.assertGreater(sum(vote_count.values()), 0)

    def test_genetic_champion_loadable(self):
        from genetic import load_champion_strategy
        s = load_champion_strategy()
        self.assertIsNotNone(s)
        self.assertEqual(s.name, 'Genetic')
        self.assertEqual(s.level, 5)

    def test_all_strategies_no_crash_on_full_board(self):
        from engine import Board
        full_grid = [[2,4,8,16],[32,64,128,256],[512,1024,512,256],[128,64,32,16]]
        for s_cls in [CornerStrategy, SnakeStrategy, GreedyStrategy, MaxEmptyStrategy,
                       EvalFunctionStrategy, ExpectimaxStrategy, MCTSStrategy, AdaptiveStrategy]:
            b = Board.new_game()
            b.grid = [r[:] for r in full_grid]
            d = s_cls().get_move(b)
            self.assertIsNotNone(d, f'{s_cls.__name__} returned None on tight board')


if __name__ == '__main__':
    unittest.main(verbosity=2)
