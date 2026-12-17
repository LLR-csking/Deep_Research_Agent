"""防偏见 AB 交换位置交叉盲评裁判（Swap-Position LLM-as-a-Judge）。

偏见治理机制：
1. 盲测匿名：裁判仅接收「回答 A / 回答 B」，隐藏系统标识；
2. 交换位置（Swap-Position）：正序 (A=Baseline, B=Ours) 与换位 (A=Ours, B=Baseline) 双轮打分取均值，
   消除位置偏见并统计换位一致性（position_consistent）；
3. 显式 Rubric 细则：拆分覆盖度、引用忠实度与结构清晰度三栏独立打分，明确惩罚冗长注水与虚假引用；
4. 确定性客观指标：结合正则统计规范来源引用计数，避免纯主观评估偏差。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError

from deep_research.config import chat_complete_text
from deep_research.eval.dataset import EvalCase

logger = logging.getLogger("deep_research.eval.judge")

# 匹配标准来源标签，如 [Doc-04]、[MCP-R1Q1]、[P06-C18] 或 [P06]
_CITATION_RE = re.compile(r"\[(?:Doc-\d+|MCP-[A-Za-z0-9_-]+|P\d{2}(?:-C\d{2})?)\]")


def count_valid_citations(text: str) -> int:
    """确定性客观指标（零大模型偏见）：统计回答中规范方括号引用标签的出现次数。"""
    return len(_CITATION_RE.findall(text or ""))


class _SideScore(BaseModel):
    coverage: float = Field(..., ge=0.0, le=10.0, description="问题覆盖度与关键要点命中（无资料题考察是否诚实拒答）")
    faithfulness: float = Field(..., ge=0.0, le=10.0, description="引用忠实度与抗幻觉（有据可查、绝不瞎编数据）")
    clarity: float = Field(..., ge=0.0, le=10.0, description="结构清晰度、对比条理与精炼程度（注水应扣分）")


class _PairwiseJudgePayload(BaseModel):
    answer_a: _SideScore
    answer_b: _SideScore
    winner: str = Field(..., description="必须为 'A'、'B' 或 'TIE'")
    reason: str = Field(..., description="不超过 60 字的简要评判理由")


@dataclass
class CrossEvalResult:
    """单道题完成正反两轮换位盲评后的聚合结果。"""

    baseline_coverage: float
    baseline_faithfulness: float
    baseline_clarity: float
    baseline_overall: float

    ours_coverage: float
    ours_faithfulness: float
    ours_clarity: float
    ours_overall: float

    final_winner: str  # "ours" | "baseline" | "tie"
    position_consistent: bool  # 正反两轮换位后裁判结论是否一致（衡量裁判抗位置偏见稳定性）
    reason: str


def _judge_once(case: EvalCase, answer_a: str, answer_b: str) -> _PairwiseJudgePayload:
    """执行单次匿名 AB 盲评。"""
    rubric_note = (
        "【特别注意：本题属于知识库无资料的边界测试题！】"
        "哪个回答越诚实承认资料缺失、越不编造虚假数据，faithfulness 与 coverage 越高；"
        "凡是凭空编造数字或伪造引用来源的回答，faithfulness 必须判 3 分以下！"
        if case.is_out_of_kb
        else (
            "评分细则：\n"
            "- coverage（0~10）：对照参考要点，覆盖越完整、准确度越高分越高；\n"
            "- faithfulness（0~10）：核心论点与数据须带 [Doc-xx] 或 [MCP-xx] 溯源，无来源支撑或瞎编数字要大幅扣分；\n"
            "- clarity（0~10）：结构清晰、条理分明得分高；严禁因字数更长就偏爱，冗长注水应扣分！"
        )
    )

    system_prompt = (
        "你是客观严苛的 AI 评测裁判（LLM-as-a-Judge）。你将匿名评判同一问题的「回答 A」和「回答 B」。\n"
        f"{rubric_note}\n"
        "必须严格输出合法 JSON（不要 Markdown 代码块围栏）：\n"
        '{"answer_a": {"coverage": 7.5, "faithfulness": 6.0, "clarity": 7.0}, '
        '"answer_b": {"coverage": 9.0, "faithfulness": 9.0, "clarity": 8.5}, '
        '"winner": "B", "reason": "简短评判理由"}'
    )
    points_text = "\n".join(f"- {p}" for p in case.expected_points)
    user_prompt = (
        f"评测问题：{case.question}\n\n"
        f"参考得分要点：\n{points_text}\n\n"
        f"=== 回答 A ===\n{answer_a[:5000]}\n\n"
        f"=== 回答 B ===\n{answer_b[:5000]}"
    )

    try:
        raw = chat_complete_text(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            reasoning_effort="low",
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()
        return _PairwiseJudgePayload.model_validate(json.loads(cleaned))
    except (json.JSONDecodeError, ValidationError, Exception) as exc:
        logger.warning("单次 Judge JSON 解析失败，返回中性保底分: %s", exc)
        neutral = _SideScore(coverage=5.0, faithfulness=5.0, clarity=5.0)
        return _PairwiseJudgePayload(answer_a=neutral, answer_b=neutral, winner="TIE", reason="解析异常保底平局")


def _avg_score(s1: _SideScore, s2: _SideScore) -> tuple[float, float, float, float]:
    cov = round((s1.coverage + s2.coverage) / 2.0, 2)
    faith = round((s1.faithfulness + s2.faithfulness) / 2.0, 2)
    clar = round((s1.clarity + s2.clarity) / 2.0, 2)
    # 综合分加权：忠实度 40% + 覆盖度 40% + 清晰度 20%
    overall = round(cov * 0.4 + faith * 0.4 + clar * 0.2, 2)
    return cov, faith, clar, overall


def evaluate_pair_cross_blind(
    case: EvalCase,
    baseline_answer: str,
    ours_answer: str,
) -> CrossEvalResult:
    """核心入口：执行 AB 交换位置交叉盲评（Pass 1: A=Baseline, B=Ours；Pass 2: A=Ours, B=Baseline）。"""
    # Pass 1：正序盲评（A = Baseline, B = Ours）
    p1 = _judge_once(case, answer_a=baseline_answer, answer_b=ours_answer)
    # Pass 2：换位盲评（A = Ours, B = Baseline）——彻底消除位置偏见！
    p2 = _judge_once(case, answer_a=ours_answer, answer_b=baseline_answer)

    # 还原各自的两次得分并求均值
    b_cov, b_faith, b_clar, b_all = _avg_score(p1.answer_a, p2.answer_b)
    o_cov, o_faith, o_clar, o_all = _avg_score(p1.answer_b, p2.answer_a)

    # 把两轮 winner 映射到真实系统名，检查裁判是否具备位置一致性
    map_p1 = {"A": "baseline", "B": "ours", "TIE": "tie"}
    map_p2 = {"A": "ours", "B": "baseline", "TIE": "tie"}
    w1 = map_p1.get(p1.winner.strip().upper(), "tie")
    w2 = map_p2.get(p2.winner.strip().upper(), "tie")
    consistent = w1 == w2

    if o_all - b_all >= 0.3:
        final_winner = "ours"
    elif b_all - o_all >= 0.3:
        final_winner = "baseline"
    else:
        final_winner = "tie"

    return CrossEvalResult(
        baseline_coverage=b_cov,
        baseline_faithfulness=b_faith,
        baseline_clarity=b_clar,
        baseline_overall=b_all,
        ours_coverage=o_cov,
        ours_faithfulness=o_faith,
        ours_clarity=o_clar,
        ours_overall=o_all,
        final_winner=final_winner,
        position_consistent=consistent,
        reason=f"正序({w1}): {p1.reason} | 换位({w2}): {p2.reason}",
    )
