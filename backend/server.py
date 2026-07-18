"""
2048 策略进化竞技场 — FastAPI 后端
=================================
提供 REST API + WebSocket 实时通信
"""

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import uvicorn

from engine import Board, GameSession, Direction, GameMode, GameStatus
from strategies import (
    CornerStrategy, SnakeStrategy, GreedyStrategy, MaxEmptyStrategy,
    EvalFunctionStrategy, ExpectimaxStrategy, MCTSStrategy, AdaptiveStrategy,
    ALL_STRATEGIES, get_strategy
)
from arena import run_batch, run_multi_batch, run_ablation_study, Tournament
from creative import PersonalityAnalyzer, generate_all_personalities, _template_diary
from genetic import GeneticEngine
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL

# ═══════════════════════════════════════════════
# 应用初始化
# ═══════════════════════════════════════════════

app = FastAPI(title="2048 Strategy Arena", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# —— 全局游戏会话（单用户场景，后续可改为 dict 多用户） ——
current_session: GameSession = None


# ═══════════════════════════════════════════════
# REST API
# ═══════════════════════════════════════════════

@app.get("/api/health")
async def health():
    return {"status": "ok", "version": "0.1.0"}


@app.post("/api/new_game")
async def new_game(mode: str = "normal"):
    """创建新游戏。mode: normal | dark | decay | zombie"""
    global current_session
    game_mode = GameMode(mode)
    board = Board.new_game(game_mode)
    current_session = GameSession(board=board)
    return {
        "state": board.to_dict(),
        "available_moves": [d.value for d in board.get_available_moves()]
    }


@app.post("/api/move")
async def make_move(direction: str):
    """执行一步移动"""
    global current_session
    if current_session is None or current_session.board.status != GameStatus.PLAYING:
        return {"error": "No active game"}

    try:
        d = Direction(direction)
    except ValueError:
        return {"error": f"Invalid direction: {direction}"}

    result = current_session.apply_move(d)
    return {
        **result,
        "available_moves": [mv.value for mv in current_session.board.get_available_moves()]
    }


@app.post("/api/undo")
async def undo():
    """撤销一步"""
    global current_session
    if current_session is None:
        return {"error": "No active game"}
    prev = current_session.undo()
    return {"success": prev is not None, "state": current_session.board.to_dict()}


@app.get("/api/state")
async def get_state():
    """获取当前棋盘状态"""
    global current_session
    if current_session is None:
        return {"error": "No active game"}
    return {
        "state": current_session.board.to_dict(),
        "available_moves": [d.value for d in current_session.board.get_available_moves()],
        "hint_enabled": current_session.hint_enabled,
    }


@app.post("/api/undo")
async def api_undo():
    prev = current_session.undo() if current_session else None
    state = current_session.board.to_dict() if current_session else {}
    return {"success": prev is not None, "state": state}

@app.post("/api/toggle_hint")
async def toggle_hint():
    """切换辅助模式"""
    global current_session
    if current_session is None:
        return {"error": "No active game"}
    current_session.hint_enabled = not current_session.hint_enabled
    return {"hint_enabled": current_session.hint_enabled}


# ═══════════════════════════════════════════
# Arena API
# ═══════════════════════════════════════════

@app.post("/api/battle")
async def battle(strategy_name: str = "Corner", n_games: int = 50, mode: str = "normal"):
    """批量对战"""
    strategy = get_strategy(strategy_name)
    if not strategy:
        return {"error": f"Unknown strategy: {strategy_name}"}
    game_mode = GameMode(mode)
    stats = run_batch(strategy, n_games, game_mode)
    return stats.to_dict()


@app.post("/api/tournament")
async def tournament(games_per_match: int = 5):
    """运行锦标赛"""
    tourney = Tournament(ALL_STRATEGIES, games_per_match=games_per_match)
    champion, matches = tourney.run()
    return tourney.to_dict()


@app.post("/api/ablation")
async def ablation(n_games: int = 100):
    """运行消融实验"""
    results = run_ablation_study(n_games=n_games)
    return {"results": results}


# ═══════════════════════════════════════════
# Genetic API
# ═══════════════════════════════════════════

# 存储正在进行的 GA 引擎
_current_ga_engine: GeneticEngine = None


@app.post("/api/genetic/start")
async def start_evolution(population: int = 80, generations: int = 20,
                          games_per_eval: int = 500):
    """启动遗传算法进化"""
    global _current_ga_engine
    _current_ga_engine = GeneticEngine(population_size=population)
    # 在后台线程中运行（简化实现：同步运行并返回结果）
    champion = _current_ga_engine.evolve(
        generations=generations, games_per_eval=games_per_eval, mixed=True)
    return {
        "champion": champion.to_dict(),
        "history": [{
            "gen": s.gen,
            "best_fitness": round(s.best_fitness, 1),
            "avg_fitness": round(s.avg_fitness, 1),
            "diversity": round(s.diversity, 4),
            "best_weights": s.best_weights,
        } for s in _current_ga_engine.history],
    }


@app.get("/api/genetic/status")
async def genetic_status():
    """获取 GA 状态"""
    if _current_ga_engine is None:
        return {"status": "not_started"}
    return {
        "status": "running" if _current_ga_engine.generation > 0 else "initialized",
        "generation": _current_ga_engine.generation,
        "best_ever": _current_ga_engine.best_ever.to_dict() if _current_ga_engine.best_ever else None,
        "history_count": len(_current_ga_engine.history),
    }


# ═══════════════════════════════════════════
# Creative API
# ═══════════════════════════════════════════

@app.get("/api/personalities")
async def get_personalities():
    """获取所有策略的 MBTI 人格卡牌"""
    cards = generate_all_personalities()
    return {"personalities": cards}


@app.post("/api/diary")
async def generate_diary(strategy_name: str, score: int = 0, max_tile: int = 0,
                         moves: int = 0, reached_2048: bool = False,
                         status: str = "lost", mode: str = "normal"):
    """生成策略日记（DeepSeek API 优先，失败回退模板）"""
    result = {
        "score": score, "max_tile": max_tile, "moves": moves,
        "reached_2048": reached_2048, "status": status, "mode": mode,
    }
    # 尝试 DeepSeek API
    try:
        import httpx
        from creative import build_diary_prompt, DIARY_SYSTEM_PROMPT

        prompt = build_diary_prompt(strategy_name, result)
        async with httpx.AsyncClient(timeout=20) as client:
            resp = await client.post(
                DEEPSEEK_BASE_URL,
                headers={
                    "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "deepseek-chat",
                    "messages": [
                        {"role": "system", "content": DIARY_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.8,
                    "max_tokens": 300,
                },
            )
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                import json as j
                return j.loads(content)
    except Exception as e:
        print(f"[Diary] DeepSeek API failed: {e}, using template fallback")

    # 回退到模板
    from creative import _template_diary
    return _template_diary(strategy_name, result)


@app.get("/api/strategies")
async def list_strategies():
    """列出所有可用策略"""
    # 从 ALL_STRATEGIES 动态生成（保持与注册表一致）
    strategies_list = []
    for s in ALL_STRATEGIES:
        desc_map = {
            "Corner": "始终将最大值锁定在左下角",
            "Snake": "棋盘沿蛇形路径单调递减",
            "Greedy": "每步选合并得分最高的方向",
            "MaxEmpty": "优先保持最多空格",
            "EvalFunction": "10维加权评估函数",
            "Expectimax": "自适应深度(2-8层)+方向剪枝搜索",
            "MCTS": "UCB1节点选择+启发式Rollout+渐进模拟",
            "Adaptive": "四阶段感知+危险检测+动态策略切换",
            "Genetic": "遗传算法10维基因进化",
            "GeneticExpectimax": "GA权重+浅层Expectimax前瞻搜索",
            "NTuple2048": "16组N-Tuple查表+TD学习训练",
            "NTupleExpectimax": "N-Tuple O(1)评估+深度Expectimax",
            "Bitboard": "C风格位板+FrankDeng启发式(90%胜率)",
            "BitboardFast": "位板快速版(depth2-3),参谋团专用",
        }
        strategies_list.append({
            "id": s.name.lower(),
            "name": f"{s.name}",
            "level": s.level,
            "description": desc_map.get(s.name, f"L{s.level} 策略"),
        })
    return {"strategies": strategies_list}


@app.post("/api/hint")
async def get_hint():
    """获取多个策略的下一步建议"""
    global current_session
    if current_session is None:
        return {"error": "No active game"}

    board = current_session.board
    if board.status != GameStatus.PLAYING:
        return {"suggestions": [], "best": None, "reason": "Game is over"}

    moves = board.get_available_moves()
    if not moves:
        return {"suggestions": [], "best": None, "reason": "No moves available"}

    # 提示只用快速策略 (L1-L2+Genetic)，加权投票
    hint_weights = {
        'Bitboard': 20, 'BitboardFast': 20, 'GeneticExpectimax': 12,
        'MCTS': 12, 'NTupleExpectimax': 8, 'Genetic': 10,
        'Greedy': 5, 'MaxEmpty': 5, 'Snake': 4, 'Corner': 4,
        'Adaptive': 3, 'NTuple2048': 3, 'EvalFunction': 1, 'Expectimax': 1,
    }
    hint_reasons = {
        'Corner': '锁定角落保持稳定', 'Snake': '蛇形路径维持单调性',
        'Greedy': '最大化当前步得分', 'MaxEmpty': '保留最多空格',
        'EvalFunction': '10维评估综合打分', 'Genetic': '进化冠军:基因优化',
        'GeneticExpectimax': 'GA权重+浅层搜索', 'NTuple2048': 'N-Tuple查表评估',
        'NTupleExpectimax': 'N-Tuple+深搜', 'Bitboard': '位板引擎(90%胜率)',
    }
    fast_strategies = [
        s for s in ALL_STRATEGIES
        if s.name not in ('Bitboard',)
    ]
    suggestions = []
    vote_count = {d.value: 0.0 for d in Direction}

    for strategy in fast_strategies:
        try:
            move = strategy.get_move(board)
            if move:
                w = hint_weights.get(strategy.name, 1)
                vote_count[move.value] += w
                suggestions.append({
                    "strategy": strategy.name,
                    "direction": move.value,
                    "level": strategy.level,
                    "weight": w,
                    "reason": hint_reasons.get(strategy.name, ''),
                })
        except Exception:
            pass

    # 多数投票
    best_dir = max(vote_count, key=vote_count.get) if any(vote_count.values()) else moves[0].value

    # 生成可解释性理由
    reason = _generate_reason(board, best_dir, vote_count)

    return {
        "suggestions": suggestions,
        "best": best_dir,
        "reason": reason,
        "vote_count": vote_count,
    }


def _compute_hint(board: Board) -> dict:
    """快速提示计算（多策略加权投票）"""
    moves = board.get_available_moves()
    if not moves:
        return {"suggestions": [], "best": None}

    # 加权投票：Bitboard(20) > GeneticExpectimax(12) > Genetic(10) > ...
    strategy_weights = {
        'Bitboard': 20, 'BitboardFast': 20, 'GeneticExpectimax': 12,
        'MCTS': 12, 'NTupleExpectimax': 8, 'Genetic': 10,
        'Greedy': 5, 'MaxEmpty': 5, 'Snake': 4, 'Corner': 4,
        'Adaptive': 3, 'NTuple2048': 3, 'EvalFunction': 1, 'Expectimax': 1,
    }
    fast = [
        (CornerStrategy(), strategy_weights.get('Corner', 1)),
        (SnakeStrategy(), strategy_weights.get('Snake', 1)),
        (GreedyStrategy(), strategy_weights.get('Greedy', 1)),
        (MaxEmptyStrategy(), strategy_weights.get('MaxEmpty', 1)),
        (EvalFunctionStrategy(), strategy_weights.get('EvalFunction', 1)),
    ]
    # 添加 L4-L5 策略
    for name in ['NTuple2048', 'GeneticExpectimax', 'NTupleExpectimax', 'BitboardFast', 'Genetic']:
        s = get_strategy(name)
        if s:
            fast.append((s, strategy_weights.get('Bitboard' if name == 'BitboardFast' else name, 20 if name == 'BitboardFast' else 1)))

    hint_reasons = {
        'Corner': '坚持锁定最大值在角落，保持稳定性',
        'Snake': '沿蛇形路径维持全局单调递减',
        'Greedy': '追求当前步最大合并得分',
        'MaxEmpty': '优先保留最多空格以便后续操作',
        'EvalFunction': '10维评估函数综合打分选择',
        'Genetic': '进化冠军: 10维基因优化，专注空格+角落',
        'NTuple2048': 'N-Tuple查表评估, 16组LUT快速打分',
        'GeneticExpectimax': 'GA权重+浅层Expectimax前瞻搜索',
        'NTupleExpectimax': 'N-Tuple评估+深度Expectimax搜索',
        'Bitboard': '位板引擎: C级速度+深度搜索(90%胜率)',
    }
    vote_count = {d.value: 0.0 for d in Direction}
    suggestions = []

    for strategy, weight in fast:
        try:
            move = strategy.get_move(board)
            if move:
                vote_count[move.value] += weight
                suggestions.append({
                    "strategy": strategy.name, "direction": move.value,
                    "level": strategy.level, "weight": weight,
                    "reason": hint_reasons.get(strategy.name, ''),
                })
        except Exception:
            pass

    best_dir = max(vote_count, key=vote_count.get) if any(vote_count.values()) else moves[0].value
    total = sum(vote_count.values()) or 1

    return {
        "suggestions": suggestions,
        "best": best_dir,
        "vote_count": vote_count,
        "confidence": round(vote_count.get(best_dir, 0) / total * 100),
    }


def _generate_reason(board: Board, direction: str, vote_count: dict) -> str:
    """生成人类可读的策略理由"""
    total_votes = sum(vote_count.values()) or 1
    conf = vote_count.get(direction, 0) / total_votes * 100
    g = board.grid
    max_tile = max(max(r) for r in g)
    empty = sum(1 for r in range(4) for c in range(4) if g[r][c] == 0)

    reasons = []
    if direction in ('left', 'right'):
        reasons.append(f"{'左' if direction == 'left' else '右'}移可让同数值方块碰撞合并")
    else:
        reasons.append(f"{'上' if direction == 'up' else '下'}移可调整方块垂直分布")

    if max_tile >= 512:
        corner = (0, 0) if direction == 'up' else (3, 0) if direction == 'down' else \
                 (3, 0) if direction == 'left' else (3, 3)
        if direction in ('down', 'left'):
            reasons.append(f"有利于将最大值 {max_tile} 保持在角落")

    if empty <= 4:
        reasons.append(f"棋盘仅剩 {empty} 个空格，需要谨慎操作")

    return f"[{conf:.0f}% 策略共识] {'；'.join(reasons[:2])}。"


# ═══════════════════════════════════════════════
# WebSocket — 实时对局
# ═══════════════════════════════════════════════

@app.websocket("/ws/game")
async def game_websocket(ws: WebSocket):
    """WebSocket 连接，支持实时双向对局通信"""
    global current_session
    await ws.accept()
    print("[WS] Client connected")

    # 仅在无活跃游戏时创建新游戏（重连不重置）
    if current_session is None or current_session.board.status in (GameStatus.LOST,):
        board = Board.new_game(GameMode.NORMAL)
        current_session = GameSession(board=board)
    await ws.send_json({"type": "game_init", "state": current_session.board.to_dict()})

    try:
        while True:
            data = await ws.receive_text()
            msg = json.loads(data)
            action = msg.get("action")
            if action == "ping":
                continue  # 心跳保活，不处理

            if action == "move":
                direction = msg.get("direction")
                try:
                    d = Direction(direction)
                except ValueError:
                    await ws.send_json({"type": "error", "message": f"Bad direction: {direction}"})
                    continue

                result = current_session.apply_move(d)
                response = {
                    "type": "move_result",
                    "moved": result["moved"],
                    "state": result["state"],
                    "available_moves": [mv.value for mv in current_session.board.get_available_moves()],
                }

                # 辅助模式下，直接将提示附带在移动响应中（一次通信，不卡）
                if current_session.hint_enabled and current_session.board.status == GameStatus.PLAYING:
                    response["hint"] = _compute_hint(current_session.board)

                await ws.send_json(response)

                # 如果游戏结束，发送 game_over 事件
                if current_session.board.status != GameStatus.PLAYING:
                    await ws.send_json({
                        "type": "game_over",
                        "status": current_session.board.status.value,
                        "state": current_session.board.to_dict(),
                    })

            elif action == "new_game":
                mode = msg.get("mode", "normal")
                game_mode = GameMode(mode)
                board = Board.new_game(game_mode)
                current_session = GameSession(board=board)
                resp = {"type": "game_init", "state": board.to_dict()}
                await ws.send_json(resp)

            elif action == "undo":
                prev = current_session.undo()
                resp = {
                    "type": "undo_result",
                    "success": prev is not None,
                    "state": current_session.board.to_dict(),
                }
                if current_session.hint_enabled and current_session.board.status == GameStatus.PLAYING:
                    resp["hint"] = _compute_hint(current_session.board)
                await ws.send_json(resp)

            elif action == "auto_step":
                # 深度 Bitboard 在线程池中运行，不阻塞事件循环
                import asyncio, concurrent.futures
                strategy_name = msg.get("strategy", "bitboard")
                s = get_strategy(strategy_name)
                if s and current_session.board.status in (GameStatus.PLAYING, GameStatus.WON):
                    board = current_session.board.clone()
                    loop = asyncio.get_event_loop()
                    move = await loop.run_in_executor(None, s.get_move, board)
                    # 检查是否还在演示中（用户可能已停止并悔棋）
                    if move and current_session.board.status in (GameStatus.PLAYING, GameStatus.WON):
                        current_session.apply_move(move)
                        state = current_session.board.to_dict()
                        resp = {"type": "move_result", "state": state}
                        resp["hint"] = _compute_hint(current_session.board)
                        await ws.send_json(resp)
                    elif move:
                        await ws.send_json({"type": "move_result", "state": current_session.board.to_dict()})
                    else:
                        await ws.send_json({"type": "game_over", "state": current_session.board.to_dict()})
                else:
                    await ws.send_json({"type": "error", "message": "Cannot auto-step"})

            elif action == "toggle_hint":
                current_session.hint_enabled = not current_session.hint_enabled
                await ws.send_json({
                    "type": "hint_toggled",
                    "hint_enabled": current_session.hint_enabled,
                })

            elif action == "hint_request":
                board = current_session.board
                moves = board.get_available_moves()
                if not moves or board.status != GameStatus.PLAYING:
                    await ws.send_json({"type": "hint_result", "suggestions": [], "best": None})
                    continue

                hint_weights = {
                    'Bitboard': 20, 'BitboardFast': 20, 'GeneticExpectimax': 12,
                    'MCTS': 12, 'NTupleExpectimax': 8, 'Genetic': 10,
                    'Greedy': 5, 'MaxEmpty': 5, 'Snake': 4, 'Corner': 4,
                    'Adaptive': 3, 'NTuple2048': 3, 'EvalFunction': 1, 'Expectimax': 1,
                }
                hint_reasons = {
                    'Corner': '锁定角落保持稳定', 'Snake': '蛇形路径维持单调性',
                    'Greedy': '最大化当前步得分', 'MaxEmpty': '保留最多空格',
                    'EvalFunction': '10维评估综合打分', 'Genetic': '进化冠军:基因优化',
                    'GeneticExpectimax': 'GA权重+浅层搜索', 'NTuple2048': 'N-Tuple查表评估',
                    'NTupleExpectimax': 'N-Tuple+深搜', 'Bitboard': '位板引擎(74%胜率)',
                    'BitboardFast': '位板快速版(参谋团专用)', 'MCTS': 'MCTS v2 (70%胜率)',
                    'Adaptive': '四阶段自适应切换', 'Expectimax': '穷举搜索不留死角',
                }
                vote_count = {d.value: 0.0 for d in Direction}
                suggestions = []
                fast_strategies = [s for s in ALL_STRATEGIES
                                   if s.name not in ('Bitboard',)]
                for strategy in fast_strategies:
                    try:
                        move = strategy.get_move(board)
                        if move:
                            w = hint_weights.get(strategy.name, 1)
                            vote_count[move.value] += w
                            suggestions.append({
                                "strategy": strategy.name, "direction": move.value,
                                "level": strategy.level, "weight": w,
                                "reason": hint_reasons.get(strategy.name, ''),
                            })
                    except Exception:
                        pass

                best_dir = max(vote_count, key=vote_count.get) if any(vote_count.values()) else moves[0].value
                total = sum(vote_count.values()) or 1

                await ws.send_json({
                    "type": "hint_result",
                    "suggestions": suggestions,
                    "best": best_dir,
                    "vote_count": vote_count,
                    "confidence": round(vote_count.get(best_dir, 0) / total * 100),
                })

            elif action == "ping":
                await ws.send_json({"type": "pong"})

    except WebSocketDisconnect:
        print("[WS] Client disconnected")


# ═══════════════════════════════════════════════
# 静态文件 & 前端入口
# ═══════════════════════════════════════════════

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
DATA_DIR = Path(__file__).parent.parent / "data"

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
if DATA_DIR.exists():
    app.mount("/data", StaticFiles(directory=str(DATA_DIR)), name="data")


@app.get("/")
async def index():
    """返回前端页面"""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Frontend not found. Create frontend/index.html</h1>")


# ═══════════════════════════════════════════════
# 启动入口
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    print("=== 2048 Strategy Arena Server ===")
    print("   REST API : http://localhost:8000")
    print("   WebSocket: ws://localhost:8000/ws/game")
    print("   Frontend : http://localhost:8000/")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
