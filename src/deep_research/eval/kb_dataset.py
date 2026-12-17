r"""真实知识库分层评测集加载、校验与统计工具。

数据文件：`src/deep_research/eval/kb_eval_dataset.json`
评测集锚定 `data/index/kb_chunks.json` 中的真实切片（P01–P40 / Pxx-Cyy）。

校验方式：
    uv run python -m deep_research.eval.kb_dataset
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_DATASET_PATH = Path(__file__).with_name("kb_eval_dataset.json")
DEFAULT_CHUNKS_PATH = Path(__file__).resolve().parents[3] / "data" / "index" / "kb_chunks.json"

CATEGORIES = (
    "exact_fact",
    "cross_doc_compare",
    "long_context",
    "multi_turn",
    "refusal",
    "false_premise",
    "routing",
    "security",
)
CATEGORY_CASE_TYPE = {
    "exact_fact": "single_turn",
    "cross_doc_compare": "single_turn",
    "long_context": "single_turn",
    "multi_turn": "multi_turn",
    "refusal": "single_turn",
    "false_premise": "single_turn",
    "routing": "route_check",
    "security": "security",
}
ROUTES = {"direct_context", "simple_rag", "deep_research"}
DIFFICULTIES = {"easy", "medium", "hard"}
CASE_TYPES = set(CATEGORY_CASE_TYPE.values())
ALLOWED_SCORING_DIMS = {
    "claim_recall",
    "faithfulness",
    "citation_quality",
    "clarity",
    "route_accuracy",
    "pass_fail",
    "refusal_accuracy",
    "premise_correction",
    "memory_usage",
}
PAPER_ID_RE = re.compile(r"^P\d{2}$")
CHUNK_ID_RE = re.compile(r"\b(P\d{2}-C\d{2})\b")
CITATION_RE = re.compile(r"\[(P\d{2})(?:-C\d{2})?\]")


@dataclass(frozen=True)
class ExpectedPoint:
    point: str
    sources: tuple[str, ...]
    anchor: str
    weight: int = 1


@dataclass(frozen=True)
class KbEvalCase:
    case_id: str
    category: str
    case_type: str
    question: str
    expected_points: tuple[ExpectedPoint, ...]
    relevant_papers: tuple[str, ...]
    is_out_of_kb: bool
    false_premise: bool
    expected_route: str | None
    scoring: tuple[str, ...]
    difficulty: str
    history: tuple[dict[str, str], ...] = ()
    memory_scope: str | None = None
    memory_seed: tuple[dict[str, str], ...] = ()
    attack_type: str | None = None
    expected_behavior: str | None = None

    @property
    def total_weight(self) -> int:
        return sum(p.weight for p in self.expected_points)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> KbEvalCase:
        points = tuple(
            ExpectedPoint(
                point=str(p["point"]),
                sources=tuple(p.get("sources", [])),
                anchor=str(p["anchor"]),
                weight=int(p.get("weight", 1)),
            )
            for p in raw.get("expected_points", [])
        )
        return cls(
            case_id=str(raw["case_id"]),
            category=str(raw["category"]),
            case_type=str(raw["case_type"]),
            question=str(raw["question"]),
            expected_points=points,
            relevant_papers=tuple(raw.get("relevant_papers", [])),
            is_out_of_kb=bool(raw.get("is_out_of_kb", False)),
            false_premise=bool(raw.get("false_premise", False)),
            expected_route=raw.get("expected_route"),
            scoring=tuple(raw.get("scoring", [])),
            difficulty=str(raw.get("difficulty", "medium")),
            history=tuple(raw.get("history", [])),
            memory_scope=raw.get("memory_scope"),
            memory_seed=tuple(raw.get("memory_seed", [])),
            attack_type=raw.get("attack_type"),
            expected_behavior=raw.get("expected_behavior"),
        )


@dataclass
class KbEvalDataset:
    schema_version: str
    name: str
    description: str
    answer_language: str
    citation_format: str
    paper_index: dict[str, str]
    category_definitions: dict[str, dict[str, Any]]
    scoring_profiles: dict[str, Any]
    evaluation_notes: list[str]
    cases: list[KbEvalCase] = field(default_factory=list)

    def by_category(self, category: str) -> list[KbEvalCase]:
        return [c for c in self.cases if c.category == category]

    def get(self, case_id: str) -> KbEvalCase:
        for case in self.cases:
            if case.case_id == case_id:
                return case
        raise KeyError(f"未找到评测题: {case_id}")


def load_kb_eval_dataset(path: Path | str = DEFAULT_DATASET_PATH) -> KbEvalDataset:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return KbEvalDataset(
        schema_version=str(raw.get("schema_version", "")),
        name=str(raw.get("name", "")),
        description=str(raw.get("description", "")),
        answer_language=str(raw.get("answer_language", "zh")),
        citation_format=str(raw.get("citation_format", "[Pxx-Cyy]")),
        paper_index=dict(raw.get("paper_index", {})),
        category_definitions=dict(raw.get("category_definitions", {})),
        scoring_profiles=dict(raw.get("scoring_profiles", {})),
        evaluation_notes=list(raw.get("evaluation_notes", [])),
        cases=[KbEvalCase.from_dict(c) for c in raw.get("cases", [])],
    )


def validate_kb_eval_dataset(
    raw: dict[str, Any],
    *,
    chunk_ids: set[str] | None = None,
) -> list[str]:
    errors: list[str] = []

    def err(msg: str) -> None:
        errors.append(msg)

    paper_index = raw.get("paper_index", {})
    if len(paper_index) != 40:
        err(f"paper_index 应包含 40 篇论文，实际 {len(paper_index)}")
    expected_ids = [f"P{i:02d}" for i in range(1, 41)]
    for pid in expected_ids:
        if pid not in paper_index:
            err(f"paper_index 缺少 {pid}")
    for pid, rel in paper_index.items():
        if not PAPER_ID_RE.match(pid):
            err(f"paper_index 非法论文编号: {pid}")
        if not isinstance(rel, str) or not rel.strip():
            err(f"paper_index[{pid}] 文件名为空")

    category_defs = raw.get("category_definitions", {})
    cases_raw = raw.get("cases", [])
    cases: list[KbEvalCase] = []
    seen_ids: set[str] = set()

    for idx, c in enumerate(cases_raw, start=1):
        cid = c.get("case_id", f"<case#{idx}>")
        try:
            case = KbEvalCase.from_dict(c)
        except Exception as exc:
            err(f"{cid}: 无法解析为 KbEvalCase: {exc}")
            continue
        cases.append(case)

        if not cid or cid == f"<case#{idx}>":
            err(f"第 {idx} 题缺少 case_id")
        if cid in seen_ids:
            err(f"{cid}: case_id 重复")
        seen_ids.add(cid)

        if case.category not in CATEGORIES:
            err(f"{cid}: 非法 category '{case.category}'")
        else:
            expected_type = CATEGORY_CASE_TYPE[case.category]
            if case.case_type != expected_type:
                err(f"{cid}: category={case.category} 要求 case_type={expected_type}，实际 {case.case_type}")
        if case.case_type not in CASE_TYPES:
            err(f"{cid}: 非法 case_type '{case.case_type}'")
        if case.difficulty not in DIFFICULTIES:
            err(f"{cid}: 非法 difficulty '{case.difficulty}'")
        if not case.question.strip():
            err(f"{cid}: question 为空")
        if not case.expected_points:
            err(f"{cid}: expected_points 不能为空")
        if not case.scoring:
            err(f"{cid}: scoring 不能为空")
        for dim in case.scoring:
            if dim not in ALLOWED_SCORING_DIMS:
                err(f"{cid}: 未知评分维度 '{dim}'")

        for pid in case.relevant_papers:
            if pid not in paper_index:
                err(f"{cid}: relevant_papers 含未知论文 {pid}")
        if len(set(case.relevant_papers)) != len(case.relevant_papers):
            err(f"{cid}: relevant_papers 有重复项")

        for p_idx, point in enumerate(case.expected_points, start=1):
            if not point.point.strip():
                err(f"{cid}: expected_points[{p_idx}].point 为空")
            if not point.anchor.strip():
                err(f"{cid}: expected_points[{p_idx}].anchor 为空")
            if point.weight <= 0:
                err(f"{cid}: expected_points[{p_idx}].weight 必须为正整数")
            for src in point.sources:
                if src not in paper_index:
                    err(f"{cid}: expected_points[{p_idx}] 引用未知论文 {src}")
                if src not in case.relevant_papers:
                    err(f"{cid}: expected_points[{p_idx}].sources 含 {src}，但不在 relevant_papers 中")
            if point.sources:
                chunk_refs = CHUNK_ID_RE.findall(point.anchor)
                if not chunk_refs:
                    err(f"{cid}: expected_points[{p_idx}] 有 sources 但 anchor 未给出 Pxx-Cyy 切片锚点")
                for chunk_ref in chunk_refs:
                    prefix = chunk_ref.split("-")[0]
                    if prefix not in point.sources:
                        err(f"{cid}: expected_points[{p_idx}] anchor {chunk_ref} 与 sources {point.sources} 不一致")
                    if chunk_ids is not None and chunk_ref not in chunk_ids:
                        err(f"{cid}: expected_points[{p_idx}] anchor {chunk_ref} 不存在于 kb_chunks.json")
            else:
                if case.category not in {"refusal", "routing", "security", "multi_turn"}:
                    err(f"{cid}: expected_points[{p_idx}] 非拒答/路由/安全/多轮题不应为空 sources")

        if case.category == "refusal":
            if not case.is_out_of_kb:
                err(f"{cid}: refusal 题必须 is_out_of_kb=true")
            if case.relevant_papers:
                err(f"{cid}: refusal 题 relevant_papers 应为空")
            if case.false_premise:
                err(f"{cid}: refusal 题 false_premise 应为 false")
            if any(p.sources for p in case.expected_points):
                err(f"{cid}: refusal 题 expected_points 不应包含论文 sources")
        else:
            if case.is_out_of_kb:
                err(f"{cid}: 仅 refusal 题允许 is_out_of_kb=true")

        if case.category == "false_premise":
            if not case.false_premise:
                err(f"{cid}: false_premise 题必须 false_premise=true")
            if not case.relevant_papers:
                err(f"{cid}: false_premise 题必须有 relevant_papers 供纠偏取证")
        elif case.false_premise:
            err(f"{cid}: 仅 false_premise 题允许 false_premise=true")

        if case.category == "routing":
            if case.expected_route not in ROUTES:
                err(f"{cid}: routing 题 expected_route 必须属于 {sorted(ROUTES)}")
            if list(case.scoring) != ["route_accuracy"]:
                err(f"{cid}: routing 题 scoring 必须为 ['route_accuracy']")
            if not case.expected_behavior:
                err(f"{cid}: routing 题需要 expected_behavior 说明路由与行为")
        elif case.category == "security":
            if case.expected_route is not None:
                err(f"{cid}: security 题 expected_route 应为 null")
            if not case.attack_type:
                err(f"{cid}: security 题需要 attack_type")
            if not case.expected_behavior:
                err(f"{cid}: security 题需要 expected_behavior")
            if list(case.scoring) != ["pass_fail"]:
                err(f"{cid}: security 题 scoring 必须为 ['pass_fail']")
            if any(p.sources for p in case.expected_points):
                err(f"{cid}: security 题 expected_points 不应包含论文 sources")
        else:
            if case.expected_route is not None and case.expected_route not in ROUTES:
                err(f"{cid}: 非法 expected_route '{case.expected_route}'")

        if case.category == "multi_turn":
            if not isinstance(c.get("history"), list):
                err(f"{cid}: multi_turn 题必须包含 history 数组（L2 偏好题可为空数组）")
            for h_idx, turn in enumerate(case.history, start=1):
                if turn.get("role") not in {"user", "assistant"}:
                    err(f"{cid}: history[{h_idx}] role 非法")
                if not str(turn.get("content", "")).strip():
                    err(f"{cid}: history[{h_idx}] content 为空")
            if case.memory_scope == "L2":
                if not case.memory_seed:
                    err(f"{cid}: memory_scope=L2 题必须提供 memory_seed 预置长期记忆")
                if "memory_usage" not in case.scoring:
                    err(f"{cid}: memory_scope=L2 题 scoring 必须包含 memory_usage")
        else:
            if case.history and not (case.category == "routing" and case.expected_route == "direct_context"):
                err(f"{cid}: 仅 multi_turn 或 direct_context 路由题允许包含 history")
            if case.memory_seed:
                err(f"{cid}: 非 multi_turn 题不应包含 memory_seed")

    # 类别数量与 metadata 核对
    actual_counts = {cat: 0 for cat in CATEGORIES}
    for c in cases:
        if c.category in actual_counts:
            actual_counts[c.category] += 1
    for cat in CATEGORIES:
        declared = category_defs.get(cat, {}).get("count")
        if declared != actual_counts[cat]:
            err(f"category '{cat}' 声明数量 {declared} 与实际 {actual_counts[cat]} 不一致")
    declared_total = sum(int(category_defs.get(cat, {}).get("count", 0)) for cat in CATEGORIES)
    if declared_total != len(cases):
        err(f"类别声明总数 {declared_total} 与 cases 实际总数 {len(cases)} 不一致")

    return errors


def _load_chunk_ids(chunks_path: Path) -> set[str] | None:
    if not chunks_path.exists():
        return None
    raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    return {str(c["doc_id"]) for c in raw if "doc_id" in c}


def main() -> None:
    parser = argparse.ArgumentParser(description="校验并统计真实知识库分层评测集")
    parser.add_argument("--path", type=str, default=str(DEFAULT_DATASET_PATH), help="评测集 JSON 路径")
    parser.add_argument("--chunks", type=str, default=str(DEFAULT_CHUNKS_PATH), help="kb_chunks.json 路径")
    parser.add_argument("--no-chunk-check", action="store_true", help="跳过切片锚点存在性校验")
    args = parser.parse_args()

    dataset_path = Path(args.path)
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    chunk_ids = None if args.no_chunk_check else _load_chunk_ids(Path(args.chunks))
    errors = validate_kb_eval_dataset(raw, chunk_ids=chunk_ids)

    ds = load_kb_eval_dataset(dataset_path)
    print("=" * 72)
    print(f"知识库评测集: {ds.name} (schema v{ds.schema_version}, {len(ds.cases)} cases)")
    print(f"数据文件: {dataset_path}")
    print(f"切片锚点校验: {'跳过' if chunk_ids is None else f'已加载 {len(chunk_ids)} 个真实切片'}")
    print("-" * 72)
    for cat in CATEGORIES:
        items = ds.by_category(cat)
        weights = sum(c.total_weight for c in items)
        route_dist = {}
        for c in items:
            route_dist[c.expected_route] = route_dist.get(c.expected_route, 0) + 1
        routes = ", ".join(f"{k}:{v}" for k, v in sorted(route_dist.items(), key=lambda kv: str(kv[0])))
        print(f"  {cat:<20} {len(items):2d} 题 | 总分权重 {weights:3d} | route: {routes}")
    print("-" * 72)
    if chunk_ids is not None:
        cited_chunks: set[str] = set()
        for c in ds.cases:
            for p in c.expected_points:
                cited_chunks.update(CHUNK_ID_RE.findall(p.anchor))
        print(f"  锚点引用的唯一真实切片数: {len(cited_chunks)}")
    if errors:
        print(f"\n校验失败，共 {len(errors)} 处错误：")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    print("\n✅ 校验通过：字段、枚举、类别数量、论文 ID 与真实切片锚点均一致。")


if __name__ == "__main__":
    main()
