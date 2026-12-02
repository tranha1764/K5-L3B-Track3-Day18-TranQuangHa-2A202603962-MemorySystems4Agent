from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    """Chuẩn hóa Unicode NFC và casefold để so khớp tiếng Việt không bị lệch dấu tổ hợp."""

    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc danh sách conversation JSON từ đĩa bằng UTF-8."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Chấm điểm recall theo hợp đồng: 1.0 (đủ), 0.5 (một phần), 0.0 (không khớp/rỗng)."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic đánh giá chất lượng câu trả lời offline trong thang [0.0, 5.0].

    Công thức:
    - 0.0 nếu câu trả lời rỗng.
    - Coverage (0..3.5): tỷ lệ chuỗi kỳ vọng xuất hiện trong câu trả lời * 3.5 (hoặc 1.5 nếu expected rỗng).
    - Informativeness (0..1.0): +1.0 nếu trả lời trực tiếp có nội dung (>=15 ký tự hoặc >=4 từ),
      +0.5 nếu ngắn/né tránh ("chưa có thông tin", "không biết").
    - Conciseness (0..0.5): +0.5 nếu độ dài <= 400 ký tự, +0.25 nếu dài hơn.
    """

    stripped = (answer or "").strip()
    if not stripped:
        return 0.0

    norm_answer = _norm(stripped)
    if expected:
        hits = sum(1 for item in expected if _norm(item) in norm_answer)
        coverage = 3.5 * (hits / len(expected))
    else:
        coverage = 1.5

    evasive = any(phrase in norm_answer for phrase in ("chưa có thông tin", "không biết"))
    if not evasive and (len(stripped) >= 15 or len(stripped.split()) >= 4):
        substance = 1.0
    else:
        substance = 0.5

    conciseness = 0.5 if len(stripped) <= 400 else 0.25
    score = min(5.0, max(0.0, coverage + substance + conciseness))
    return round(score, 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy benchmark theo giao thức chuẩn: train từng conversation rồi recall ở thread mới riêng."""

    _ = config
    unique_users: list[str] = []
    for conv in conversations:
        uid = str(conv["user_id"])
        if uid not in unique_users:
            unique_users.append(uid)

    initial_sizes = {uid: agent.memory_file_size(uid) for uid in unique_users}
    all_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv["id"])

        # Mỗi conversation dùng một training thread riêng.
        train_thread = f"{agent_name}:{conv_idx}:{conv_id}:train"
        all_threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, str(turn))

        # Ngay sau conversation, hỏi từng câu recall trên một thread mới hoàn toàn.
        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{agent_name}:{conv_idx}:{conv_id}:recall:{q_idx}"
            all_threads.append(recall_thread)

            result = agent.reply(user_id, recall_thread, str(item["question"]))
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in all_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in all_threads)
    compactions = sum(agent.compaction_count(tid) for tid in all_threads)
    memory_growth_bytes = sum(agent.memory_file_size(uid) - initial_sizes[uid] for uid in unique_users)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Định dạng danh sách `BenchmarkRow` thành bảng Markdown đủ 6 chỉ số."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(suite_title: str, conversations: list[dict[str, Any]], base_config) -> str:
    """Chạy Baseline và Advanced trên cùng dataset với state tạm sạch riêng cho từng agent."""

    rows: list[BenchmarkRow] = []
    for agent_name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory() as tmp_dir:
            isolated_cfg = replace(base_config, state_dir=Path(tmp_dir))
            agent = agent_cls(isolated_cfg, force_offline=True)
            rows.append(run_agent_benchmark(agent_name, agent, conversations, isolated_cfg))

    return f"=== {suite_title} ===\n{format_rows(rows)}"


def main() -> None:
    """Chạy cả hai benchmark suites (Standard & Long-Context Stress) ở chế độ offline."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_suite("Standard Benchmark (conversations.json)", standard, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark (advanced_long_context.json)", stress, config))


if __name__ == "__main__":
    main()
