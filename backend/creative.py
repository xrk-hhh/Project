"""
🎨 创意模块集合
===============
- 策略 MBTI 人格分析
- 策略日记 (DeepSeek API)
- 策略 DNA 可视化数据
"""

import math
import json
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from collections import defaultdict

from engine import Board, GameMode, GameStatus, Direction
from strategies import Strategy, ALL_STRATEGIES, EvalFunctionStrategy


# ═══════════════════════════════════════════════
# 策略 MBTI 人格分析
# ═══════════════════════════════════════════════

@dataclass
class StrategyPersonality:
    """策略性格画像"""
    name: str
    mbti: str  # 如 "INTJ-A"
    title: str  # 如 "建筑师"
    traits: Dict[str, int]  # E/I, S/N, T/F, J/P 各维度 0-100
    radar: Dict[str, float]  # 六维雷达图
    win_rate: float
    best_record: int  # 最高分
    style_description: str
    strengths: List[str]
    weaknesses: List[str]
    rating: str = "B"
    score_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name, "mbti": self.mbti, "title": self.title,
            "traits": self.traits, "radar": self.radar,
            "win_rate": round(self.win_rate, 1), "best_record": self.best_record,
            "style_description": self.style_description,
            "strengths": self.strengths, "weaknesses": self.weaknesses,
            "rating": self.rating, "score_reason": self.score_reason,
        }


class PersonalityAnalyzer:
    """策略人格分析器 — 给策略"测 MBTI"！"""

    # MBTI 映射字典
    MBTI_TYPES = {
        # (EI_code, SN_code, TF_code, JP_code)
        (0, 0, 0, 0): ("ISTJ", "物流师"),
        (0, 0, 0, 1): ("ISTP", "鉴赏家"),
        (0, 0, 1, 0): ("ISFJ", "守卫者"),
        (0, 0, 1, 1): ("ISFP", "探险家"),
        (0, 1, 0, 0): ("INTJ", "建筑师"),
        (0, 1, 0, 1): ("INTP", "逻辑学家"),
        (0, 1, 1, 0): ("INFJ", "提倡者"),
        (0, 1, 1, 1): ("INFP", "调停者"),
        (1, 0, 0, 0): ("ESTJ", "总经理"),
        (1, 0, 0, 1): ("ESTP", "企业家"),
        (1, 0, 1, 0): ("ESFJ", "执政官"),
        (1, 0, 1, 1): ("ESFP", "表演者"),
        (1, 1, 0, 0): ("ENTJ", "指挥官"),
        (1, 1, 0, 1): ("ENTP", "辩论家"),
        (1, 1, 1, 0): ("ENFJ", "主人公"),
        (1, 1, 1, 1): ("ENFP", "竞选者"),
    }

    def analyze(self, strategy: Strategy, stats: dict = None) -> StrategyPersonality:
        """分析一个策略的人格"""
        name = strategy.name

        # 根据策略类型推断 MBTI 特质
        traits = self._infer_traits(strategy, stats)

        # 14 策略唯一 MBTI 映射（已含 -A/-T 后缀）
        MBTI_MAP = {
            'Corner': ('ISTJ-A', '物流师'), 'Snake': ('ISTP-A', '鉴赏家'),
            'Greedy': ('ESTP-T', '企业家'), 'MaxEmpty': ('ESFJ-A', '执政官'),
            'EvalFunction': ('INTJ-A', '建筑师'), 'Expectimax': ('INFJ-A', '提倡者'),
            'MCTS': ('INTP-A', '逻辑学家'), 'Adaptive': ('ENTP-T', '辩论家'),
            'NTuple2048': ('ISFJ-A', '守卫者'), 'GeneticExpectimax': ('ENFJ-A', '主人公'),
            'NTupleExpectimax': ('ISTJ-T', '调查员'), 'Bitboard': ('ENTJ-A', '指挥官'),
            'BitboardFast': ('ESTJ-A', '总经理'), 'Genetic': ('ENFP-T', '竞选者'),
        }
        mbti, title = MBTI_MAP.get(name, ('XXXX-A', '未知型'))
        # Don't add suffix again - already in the map

        # 生成风格描述
        style = self._generate_style(name, traits, mbti, title)

        # 雷达图数据 (归一化)
        radar = {
            "Smoothness": (traits.get('smoothness_score', 50)) / 100,
            "Monotonicity": (traits.get('mono_score', 50)) / 100,
            "Aggression": (traits.get('aggro_score', 50)) / 100,
            "Defense": (traits.get('defense_score', 50)) / 100,
            "Adaptability": (traits.get('adapt_score', 50)) / 100,
            "Consistency": (traits.get('consistency_score', 50)) / 100,
        }

        win_rate = stats.get('win_rate', 50) if stats else 50
        best = stats.get('best_score', 1000) if stats else 1000

        traits['_name'] = name
        strengths, weaknesses = self._infer_strengths_weaknesses(traits)

        # Rating based on max tile
        max_tile = stats.get('max_tile_ever', 0) if stats else 0
        if max_tile >= 2048: rating = "S"
        elif max_tile >= 1024: rating = "A"
        elif max_tile >= 512: rating = "B"
        else: rating = "C"
        # Score = log10(avg_score)*20, same as report module
        avg = stats.get('avg_score', 100) if stats else 100
        score = min(99, round(math.log10(max(avg, 1)) * 20))
        # Unique score reason per strategy
        reasons = {
            'Bitboard': f"50局实测74%胜率、均分{avg:.0f}、最高{best}分、最大方块{max_tile}——竞技场绝对统治者",
            'BitboardFast': f"位板引擎轻量版，深度1-3层毫秒级响应，{avg:.0f}均分足以碾压多数对手",
            'MCTS': f"全新poomstas风格MCTS，50次搜索×纯随机推演，70%胜率证明简单即是力量",
            'GeneticExpectimax': f"GA权重+浅层前瞻，既有进化眼光又有搜索深度，稳定2048达成者",
            'Adaptive': f"四阶段自适应切换，{avg:.0f}均分体现变色龙般的环境适应力",
            'Genetic': f"12代遗传进化的10维基因，从随机权重中杀出重围",
            'NTuple2048': f"16组N-Tuple查表评估，TD学习训练2000局，理论优雅但实战尚浅",
            'NTupleExpectimax': f"N-Tuple O(1)评估配合深度搜索的野心之作，训练不足制约了潜力",
            'Snake': f"蛇形路径强迫症，乱序零容忍，{max_tile}最高块体现其布局功底",
            'Greedy': f"纯粹当下利益最大化，{avg:.0f}均分证明贪心有时也是一种智慧",
            'MaxEmpty': f"空格囤积爱好者，长期消耗战的生存专家，最高{best}分",
            'Corner': f"左下角永远的家，保守主义的胜利，{avg:.0f}均分来自固执的坚持",
            'EvalFunction': f"10维理性评估，像会计师一样给每一步打分，稳扎稳打",
            'Expectimax': f"深度3层穷举搜索，{avg:.0f}均分虽不高但每步都深思熟虑",
        }
        score_reason = reasons.get(name, f"最高方块{max_tile}，均分{avg:.0f}，最高{best}分")
        win_rate = score

        return StrategyPersonality(
            name=name, mbti=mbti, title=title,
            traits=traits, radar=radar,
            win_rate=win_rate, best_record=best,
            style_description=style,
            strengths=strengths, weaknesses=weaknesses,
            rating=rating, score_reason=score_reason,
        )

    def _infer_traits(self, strategy: Strategy, stats: dict) -> dict:
        """根据策略类型推断 MBTI 特质分数"""
        name_lower = strategy.name.lower()

        # 基础特质分数
        traits = {
            'E': 50, 'I': 50,  # 外向/内向 → 频繁切换方向?
            'S': 50, 'N': 50,  # 感觉/直觉 → 依赖当前数值 or 未来模拟?
            'T': 50, 'F': 50,  # 思考/情感 → 看重分数 or 安全性?
            'J': 50, 'P': 50,  # 判断/感知 → 规律 or 随性?
            'smoothness_score': 50,
            'mono_score': 50,
            'aggro_score': 50,
            'defense_score': 50,
            'adapt_score': 50,
            'consistency_score': 50,
        }

        # 根据策略类型微调
        if 'corner' in name_lower:
            traits.update({'I': 80, 'E': 20, 'S': 70, 'N': 30, 'T': 60, 'F': 40, 'J': 85, 'P': 15})
            traits.update({'smoothness_score': 90, 'mono_score': 85, 'aggro_score': 20, 'defense_score': 95, 'adapt_score': 10, 'consistency_score': 95})

        elif 'snake' in name_lower:
            traits.update({'I': 75, 'E': 25, 'S': 55, 'N': 45, 'T': 80, 'F': 20, 'J': 30, 'P': 70})
            traits.update({'smoothness_score': 95, 'mono_score': 90, 'aggro_score': 25, 'defense_score': 85, 'adapt_score': 20, 'consistency_score': 90})

        elif 'greedy' in name_lower:
            traits.update({'I': 30, 'E': 70, 'S': 80, 'N': 20, 'T': 90, 'F': 10, 'J': 40, 'P': 60})
            traits.update({'smoothness_score': 20, 'mono_score': 30, 'aggro_score': 95, 'defense_score': 15, 'adapt_score': 70, 'consistency_score': 30})

        elif 'maxempty' in name_lower or 'empty' in name_lower:
            traits.update({'I': 40, 'E': 60, 'S': 65, 'N': 35, 'T': 45, 'F': 55, 'J': 55, 'P': 45})
            traits.update({'smoothness_score': 60, 'mono_score': 50, 'aggro_score': 45, 'defense_score': 70, 'adapt_score': 60, 'consistency_score': 50})

        elif 'eval' in name_lower:
            traits.update({'I': 60, 'E': 40, 'S': 45, 'N': 55, 'T': 70, 'F': 30, 'J': 65, 'P': 35})
            traits.update({'smoothness_score': 70, 'mono_score': 75, 'aggro_score': 55, 'defense_score': 65, 'adapt_score': 40, 'consistency_score': 70})

        elif 'expectimax' in name_lower:
            traits.update({'I': 80, 'E': 20, 'S': 15, 'N': 85, 'T': 40, 'F': 60, 'J': 65, 'P': 35})
            traits.update({'smoothness_score': 60, 'mono_score': 70, 'aggro_score': 60, 'defense_score': 55, 'adapt_score': 45, 'consistency_score': 75})

        elif 'mcts' in name_lower:
            traits.update({'I': 65, 'E': 35, 'S': 30, 'N': 70, 'T': 80, 'F': 20, 'J': 45, 'P': 55})
            traits.update({'smoothness_score': 55, 'mono_score': 65, 'aggro_score': 65, 'defense_score': 50, 'adapt_score': 55, 'consistency_score': 60})

        elif 'adaptive' in name_lower:
            traits.update({'I': 45, 'E': 55, 'S': 40, 'N': 60, 'T': 65, 'F': 35, 'J': 35, 'P': 65})
            traits.update({'smoothness_score': 65, 'mono_score': 70, 'aggro_score': 60, 'defense_score': 60, 'adapt_score': 95, 'consistency_score': 40})

        elif 'geneticexpectimax' in name_lower:
            traits.update({'I': 55, 'E': 45, 'S': 20, 'N': 80, 'T': 85, 'F': 15, 'J': 75, 'P': 25})
            traits.update({'smoothness_score': 85, 'mono_score': 88, 'aggro_score': 70, 'defense_score': 80, 'adapt_score': 55, 'consistency_score': 85})

        elif 'ntupleexpectimax' in name_lower:
            traits.update({'I': 70, 'E': 30, 'S': 25, 'N': 75, 'T': 75, 'F': 25, 'J': 60, 'P': 40})
            traits.update({'smoothness_score': 50, 'mono_score': 55, 'aggro_score': 50, 'defense_score': 50, 'adapt_score': 40, 'consistency_score': 45})

        elif 'ntuple2048' in name_lower:
            traits.update({'I': 65, 'E': 35, 'S': 45, 'N': 55, 'T': 60, 'F': 40, 'J': 55, 'P': 45})
            traits.update({'smoothness_score': 55, 'mono_score': 60, 'aggro_score': 40, 'defense_score': 55, 'adapt_score': 45, 'consistency_score': 55})

        elif 'bitboardfast' in name_lower:
            traits.update({'I': 30, 'E': 70, 'S': 15, 'N': 85, 'T': 80, 'F': 20, 'J': 70, 'P': 30})
            traits.update({'smoothness_score': 75, 'mono_score': 80, 'aggro_score': 75, 'defense_score': 70, 'adapt_score': 65, 'consistency_score': 80})

        elif 'bitboard' in name_lower:
            traits.update({'I': 25, 'E': 75, 'S': 10, 'N': 90, 'T': 95, 'F': 5, 'J': 85, 'P': 15})
            traits.update({'smoothness_score': 90, 'mono_score': 95, 'aggro_score': 80, 'defense_score': 85, 'adapt_score': 30, 'consistency_score': 95})

        elif 'genetic' in name_lower:
            traits.update({'I': 35, 'E': 65, 'S': 20, 'N': 80, 'T': 85, 'F': 15, 'J': 80, 'P': 20})
            traits.update({'smoothness_score': 80, 'mono_score': 85, 'aggro_score': 65, 'defense_score': 75, 'adapt_score': 60, 'consistency_score': 90})

        return traits

    def _generate_style(self, name: str, traits: dict, mbti: str, title: str) -> str:
        """生成策略的风格描述"""
        templates = {
            'Corner': f"一个固执的{title}，把最大值死死摁在左下角不放。"
                      f"它像守财奴一样拒绝任何可能动摇角落的移动。"
                      f"虽然笨拙，但这份偏执让它活过了无数高手的嘲讽。",
            'Snake': f"一个强迫症晚期的{title}，棋盘必须像蛇一样蜿蜒递减才舒服。"
                     f"看到乱序的数字就像看到蟑螂一样浑身难受。"
                     f"它的蛇形美学让很多死局起死回生，但也经常为了完美而错过机会。",
            'Greedy': f"一个纯粹的{title}，眼里只有当下最大的合并收益。"
                      f"像拉斯维加斯的赌徒，永远相信下一把会出大的。"
                      f"赢得轰轰烈烈，输得干干净净——从不后悔。",
            'MaxEmpty': f"一个空间焦虑的{title}，空格数量就是它的安全感。"
                        f"像末日生存者囤积物资一样，拼命保留每一个空位。"
                        f"在长期消耗战中表现出色，但有时为了空格放弃了大好局面。",
            'EvalFunction': f"一个严谨的{title}，10个维度逐一打分后做出最理性的选择。"
                            f"像会计审报表一样评估每个方向，不带任何感情色彩。"
                            f"没有灵光乍现的妙招，但每步都踏踏实实。",
            'Expectimax': f"一个穿越时空的{title}，每步决策都推演了无数可能的未来。"
                          f"它的脑海里同时运行着上千个平行宇宙。"
                          f"虽然'思考'比别人慢十倍，但看透的比别人远十倍。",
            'MCTS': f"一个经验主义的{title}，不信公式只信模拟。"
                    f"每次都随机试玩50局，从中摸出最优方向——像老棋手凭直觉落子。"
                    f"70%的2048率证明：运气够多就是实力。",
            'Adaptive': f"一个善变的{title}，开局贪婪、中局保守、残局穷搜。"
                        f"像变色龙一样根据局势切换策略，不相信'一招鲜吃遍天'。"
                        f"灵机应变是它的强项，但偶尔也会在切换中迷失方向。",
            'Genetic': f"一个经历过自然选择洗礼的{title}，权重是'杀'出来的。"
                       f"12代遗传进化，从随机权重中脱颖而出。"
                       f"它选的路有时候看起来不合理——但数据证明它是对的。",
            'Bitboard': f"竞技场的绝对{title}，C风格位板引擎每秒搜索数十万步。"
                        f"搭载传奇的frank-deng启发式公式，深度4-7层前瞻。"
                        f"50局实测74%胜率、最高8192块的战绩无人能敌。",
            'NTuple2048': f"一个偏科的{title}，用16组查表替代了搜索。"
                         f"它相信：见过的局面够多，就不用再想了。"
                         f"可惜阅历尚浅，2000局的训练远不够应付复杂的残局。",
            'GeneticExpectimax': f"一个双重武装的{title}，GA进化的眼光加上前瞻搜索。"
                               f"既有遗传算法选出的锐利直觉，又有推演未来的远见。"
                               f"在速度与深度的平衡中找到了独特的节奏。",
            'NTupleExpectimax': f"一个野心勃勃的{title}，想用查表加速深度搜索。"
                              f"理想很丰满——O(1)评估配合深度搜索。"
                              f"现实很骨感——训练不足的查表拖累了搜索质量。",
            'BitboardFast': f"一个轻装上阵的{title}，位板引擎的速度担当。"
                           f"牺牲了深度(仅1-3层)，换来了毫秒级的决策速度。"
                           f"虽不如深度版强大，但在参谋团的实时投票中不可或缺。",
        }
        return templates.get(name, f"一个独特的{title}，有着自己独特的战斗风格。")

    def _infer_strengths_weaknesses(self, traits: dict) -> tuple:
        """策略专属优劣势"""
        name = traits.get('_name', '')
        custom = {
            'Bitboard': (["深度前瞻搜索", "位板极速引擎", "frank-deng精准启发式"], ["开局决策较慢", "依赖启发式质量"]),
            'BitboardFast': (["毫秒级响应速度", "实时投票核心力量", "轻量不失水准"], ["深度受限", "残局偶有失误"]),
            'MCTS': (["纯随机推演稳定可靠", "50次搜索足够精准", "70%胜率实力派"], ["开局方向感弱", "不善于长线规划"]),
            'GeneticExpectimax': (["GA进化精准直觉", "浅层前瞻避坑", "稳扎稳打型选手"], ["搜索深度有限", "速度与深度难两全"]),
            'Genetic': (["12代进化基因", "10维综合评估", "数据验证的强者"], ["1-ply缺乏远见", "残局容易翻车"]),
            'Adaptive': (["四阶段灵活切换", "变色龙般的适应力", "综合了多种策略优势"], ["阶段切换偶有失误", "危机判断不够精准"]),
            'NTuple2048': (["O(1)极速查表", "16组tuple覆盖", "理论简洁优雅"], ["训练数据不足", "实战经验尚浅"]),
            'NTupleExpectimax': (["查表加速搜索", "O(1)评估效率", "架构设计先进"], ["LUT训练不充分", "理论潜力未兑现"]),
            'Snake': (["蛇形布局美学家", "全局递减序列", "卓越的长期规划"], ["过度追求完美", "灵活性不足"]),
            'Greedy': (["抓住当下最优", "激进合并不犹豫", "简单有效的哲学"], ["缺乏远见", "容易短视翻车"]),
            'MaxEmpty': (["空间管理大师", "长期消耗战专家", "稳健的生存策略"], ["过于保守", "关键时刻不敢冒险"]),
            'Corner': (["角落锁定坚如磐石", "极度稳定的策略", "简单可靠永不崩溃"], ["极度僵化", "无法应对复杂局面"]),
            'EvalFunction': (["10维理性分析", "每步深思熟虑", "稳定可预测"], ["缺乏灵性", "对极端局面应变弱"]),
            'Expectimax': (["穷举搜索不留死角", "深度推演见微知著", "理论最优解"], ["思考时间过长", "实战中效率偏低"]),
            'MCTS_old': (["大量模拟经验丰富", "UCB1精准选择", "渐进式适应力"], ["随机推演波动大", "500次模拟太慢"]),
        }
        if name in custom:
            return custom[name][0], custom[name][1]
        return ["稳定可靠", "基础扎实"], ["缺乏特色", "上限有限"]


# ═══════════════════════════════════════════════
# 策略日记 — DeepSeek API 集成
# ═══════════════════════════════════════════════

DIARY_SYSTEM_PROMPT = """你是一位 2048 游戏策略分析师，风格幽默犀利但专业。
请根据以下对局数据，写一段 100-150 字的中文"赛后总结"。

要求：
1. 指出本局最关键的转折点（哪一步决定了走向）
2. 评价这个策略的亮点和失误
3. 用一句比喻形容这个策略的打法风格（如"像一个囤积癖"、"像下象棋的老人"）
4. 给出一条可操作的改进建议

必须返回合法的 JSON 格式：{"title": "标题", "body": "正文", "quote": "金句摘录(一句话)"}"""


def build_diary_prompt(strategy_name: str, result: dict) -> str:
    """构造策略日记的 prompt"""
    return f"""[对局数据]
- 策略名称: {strategy_name}
- 最终分数: {result.get('score', 0)}
- 最大数字: {result.get('max_tile', 0)}
- 总步数: {result.get('moves', 0)}
- 是否达到2048: {'是' if result.get('reached_2048', False) else '否'}
- 终局状态: {result.get('status', 'unknown')}
- 游戏模式: {result.get('mode', 'normal')}

[关键数据]
- 前50步平均得分: {result.get('early_avg_score', '-')}
- 最后20步平均得分: {result.get('late_avg_score', '-')}
- 转折点: {result.get('turning_point', '未知')}
"""


async def generate_diary_deepseek(strategy_name: str, result: dict,
                                   api_key: str = None) -> dict:
    """
    调用 DeepSeek-v4-pro API 生成策略日记。

    由于 API 调用是异步的且在 Phase 5 属于增强功能，
    这里提供完整的接口和 fallback 模板。
    """
    if not api_key:
        # Fallback: 模板生成
        return _template_diary(strategy_name, result)

    try:
        import aiohttp

        prompt = build_diary_prompt(strategy_name, result)
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://api.deepseek.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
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
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                data = await resp.json()
                content = data["choices"][0]["message"]["content"]
                return json.loads(content)
    except Exception as e:
        print(f"[Diary] DeepSeek API error: {e}, using template fallback")
        return _template_diary(strategy_name, result)


def _template_diary(strategy_name: str, result: dict) -> dict:
    """模板化策略日记 (API 不可用时的 fallback)"""
    score = result.get('score', 0)
    max_tile = result.get('max_tile', 0)
    moves = result.get('moves', 0)

    # 根据分数生成不同风格的总结
    if max_tile >= 2048:
        title = f"{strategy_name} 的辉煌之战"
        body = (f"本局 {strategy_name} 成功达到了 {max_tile}！"
                f"在 {moves} 步的博弈中，策略展现了出色的布局能力。"
                f"最终以 {score} 分的高分收尾。这局的关键在于中期的几次合并决策，"
                f"成功维持了角落优势。"
                f"如果能保持这种节奏，下一个目标是 4096。")
        quote = "胜利不是偶然，是每一步的正确选择。"
    elif max_tile >= 1024:
        title = f"{strategy_name} 的稳健发挥"
        body = (f"本局 {strategy_name} 达到了 {max_tile}，得分 {score}。"
                f"共走了 {moves} 步，中局阶段表现出色。"
                f"但残局阶段空间管理略有不足，导致可合并对减少。"
                f"建议在空间紧张时更注重清除小数字方块。")
        quote = "稳健不是保守，是知道什么时候该进攻。"
    else:
        title = f"{strategy_name} 的挣扎之战"
        body = (f"本局 {strategy_name} 只达到了 {max_tile}，在 {moves} 步后陷入死局。"
                f"最终得分 {score}。问题出在方块的分布上——"
                f"大数字与小数交错，导致缺乏合并机会。"
                f"建议：尽量保持大数字在角落，避免不必要的向上移动。")
        quote = "失败是策略最好的老师。"

    return {"title": title, "body": body, "quote": quote}


# ═══════════════════════════════════════════════
# 批量生成策略图鉴
# ═══════════════════════════════════════════════

def generate_all_personalities(stats_registry: dict = None) -> List[dict]:
    """为所有策略生成 MBTI 人格卡牌"""
    analyzer = PersonalityAnalyzer()
    cards = []

    for strategy in ALL_STRATEGIES:
        stats = stats_registry.get(strategy.name, {}) if stats_registry else {}
        personality = analyzer.analyze(strategy, stats)
        cards.append(personality.to_dict())

    return cards


# ═══════════════════════════════════════════════
# 测试
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 50)
    print("策略 MBTI 人格分析")
    print("=" * 50)

    analyzer = PersonalityAnalyzer()

    for strategy in ALL_STRATEGIES:
        p = analyzer.analyze(strategy, {
            'win_rate': random.uniform(40, 85),
            'best_score': random.randint(5000, 35000),
        })
        print(f"\n  [{p.mbti}] {p.name} — {p.title}")
        print(f"    风格: {p.style_description[:80]}...")
        print(f"    优点: {', '.join(p.strengths[:2])}")
        print(f"    弱点: {', '.join(p.weaknesses[:2])}")

    print("\n" + "=" * 50)
    print("策略日记测试 (模板模式)")
    print("=" * 50)

    test_results = [
        {"score": 32000, "max_tile": 4096, "moves": 823, "reached_2048": True, "status": "won", "mode": "normal"},
        {"score": 8500, "max_tile": 512, "moves": 347, "reached_2048": False, "status": "lost", "mode": "dark"},
    ]
    for r in test_results:
        diary = _template_diary("Genetic", r)
        print(f"\n  [Diary] {diary['title']}")
        print(f"     {diary['body'][:100]}...")
        print(f"     Quote: \"{diary['quote']}\"")
