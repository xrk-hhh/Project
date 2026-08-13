# 2048 策略进化竞技场

> 14 种 AI 策略 | Bitboard 引擎 74% 胜率 | Boss 战斗动画 | 多策略参谋团

## 快速启动

```bash
cd backend
pip install -r requirements.txt
python server.py
# 浏览器打开 http://localhost:8000/
```

> ⚠️ 如需使用 AI 头像生成和策略日记功能，请在 `backend/` 下创建 `config.py`：
> ```python
> DASHSCOPE_API_KEY = "你的通义万相API密钥"
> DEEPSEEK_API_KEY = "你的DeepSeek API密钥"
> ```
> 不配置也可运行，日记功能自动回退到内置模板。

## 项目结构

```
backend/     — Python 后端（引擎、14策略、位板、遗传算法、竞技场）
frontend/    — 单页 HTML 前端（5 Tab + Boss 战斗 + ECharts 图表）
data/        — 策略统计、进化历史、MBTI 人格卡牌、角色头像
```

## 功能

- **🎮 游戏模块**：标准 2048 + 三种变异模式（暗黑/腐烂/僵尸），方向键操作，Boss 战斗动画
- **🤖 策略参谋团**：10 策略多选投票，实时推荐方向 + 置信度，按战绩加权
- **🏟️ 竞技场**：策略排行榜、能力雷达图、锦标赛淘汰赛、对战详情
- **🧬 进化引擎**：12 代遗传算法训练，适应度曲线、权重雷达、进化树
- **📊 数据报告**：全策略对比表、消融实验、得分分布图
- **🎭 策略图鉴**：14 张 MBTI 人格卡牌、3D 翻转、弹窗详情

## 策略体系

| 策略 | 评级 | 2048率 | 核心技术 |
|------|:--:|:--:|------|
| **Bitboard** | S | 74% | 位板 + Expectimax + frank-deng 启发式 |
| MCTS v2 | S | 70% | UCB1 + 纯随机 rollout（50次搜索） |
| BitboardFast | S | 35% | 位板快速版（深度 1-3） |
| GeneticExpectimax | S | 10% | GA 权重 + 浅层 Expectimax |
| Adaptive | A | 0% | 四阶段自适应切换 |
| Genetic | A | 0% | 遗传算法 10 维基因进化 |
| Snake / Greedy / MaxEmpty / Corner | B | 0% | 经典启发式 |
| Expectimax / EvalFunction / NTuple | C | 0% | 搜索 / 评估 / 查表 |

## 关键算法

**Bitboard 位板引擎**：64-bit 棋盘表示，预计算 65536 项移动表，Expectimax 深度自适应搜索（4-7 层），置换表缓存 50 万条目。

**frank-deng 启发式公式**：
```
行分数 = 200000 + 270×空格 + 700×合并 - 47×min(单调性) - 11×∑(rank³·⁵)
总分 = 4行之和 + 4列之和
```
零训练、纯手工参数，效果远超 GA 训练的 10 维评估函数。

**MCTS v2**：参考 [poomstas/2048_MCTS](https://github.com/poomstas/2048_MCTS)，50 次搜索 + 纯随机 rollout 深度 5 + UCB1 探索常数 100。

## 实测数据

| 指标 | 值 |
|------|-----|
| Bitboard 50 局 2048 率 | 74%（37/50） |
| Bitboard 平均分 | 39,802 |
| Bitboard 最高分 | 123,244 |
| Bitboard 最高方块 | 8192 |
| 可达 2048 的策略数 | 4 个（Bitboard/MCTS/BitboardFast/GeneticExpectimax） |

详见 `data/strategy_stats.json`。

## 技术栈

- **后端**：Python 3 + FastAPI + WebSocket
- **前端**：HTML5 Canvas + ECharts 5 + 原生 JavaScript
- **AI 生图**：阿里云百炼通义万相 2.6
- **AI 日记**：DeepSeek Chat API

## 参考

- [frank-deng/2048-ai](https://github.com/frank-deng/2048-ai) — 位板引擎 + Expectimax + frank-deng 启发式
- [poomstas/2048_MCTS](https://github.com/poomstas/2048_MCTS) — MCTS 简洁实现
- [nneonneo/2048-ai](https://github.com/nneonneo/2048-ai) — 经典 C 位板 AI
- [moporgic/TDL2048](https://github.com/moporgic/TDL2048) — N-Tuple TD 学习 SOTA
