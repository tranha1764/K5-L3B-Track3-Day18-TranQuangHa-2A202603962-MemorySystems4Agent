from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Tạo cấu hình cô lập trong `tmp_path` với ngưỡng compact nhỏ để test nhanh."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Kiểm tra CRUD cho `User.md`, edit đúng 1 lần và tách biệt giữa 2 user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    written_path = store.write_text("alice", "Sống ở Quy Nhơn và Quy Nhơn.")
    store.write_text("bob", "Sống ở Vinh.")

    assert written_path == store.path_for("alice")
    assert written_path.is_relative_to((tmp_path / "profiles").resolve())
    assert store.edit_text("alice", "Quy Nhơn", "Đà Lạt") is True
    assert store.read_text("alice") == "Sống ở Đà Lạt và Quy Nhơn."
    assert store.edit_text("alice", "không tồn tại", "Huế") is False
    assert store.read_text("bob") == "Sống ở Vinh."
    assert store.file_size("alice") == len("Sống ở Đà Lạt và Quy Nhơn.".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Kiểm tra compact kích hoạt khi vượt ngưỡng, giữ recent và bảo toàn fact cũ qua nhiều lần nén."""

    _ = tmp_path
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("thread-1", "user", "Mình tên là Minh Anh.")
    for idx in range(12):
        manager.append(
            "thread-1",
            "user",
            ("Nhật ký thử nghiệm bối cảnh dài cho compact memory. " * 8) + f"#{idx}",
        )

    ctx = manager.context("thread-1")
    assert manager.compaction_count("thread-1") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread-1")
    assert len(ctx["messages"]) == 2
    assert ctx["messages"][-1]["content"].endswith("#11")
    assert "minh anh" in _norm(str(ctx["summary"]))

    manager.append("thread-2", "user", "Phiên riêng biệt")
    assert manager.compaction_count("thread-2") == 0
    assert len(manager.context("thread-2")["messages"]) == 1


def test_cross_session_recall(tmp_path: Path) -> None:
    """Kiểm tra Baseline quên qua thread mới còn Advanced nhớ qua instance mới và cập nhật đính chính."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    turns = [
        "Mình tên là Hải Đăng. Mình đang sống ở Cần Thơ.",
        "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Quy Nhơn.",
        "Đà Lạt chỉ là nơi đi họp, mình không sống ở đó.",
    ]
    for msg in turns:
        baseline.reply("haidang", "session-1", msg)
        advanced.reply("haidang", "session-1", msg)

    same_thread = _norm(baseline.reply("haidang", "session-1", "Mình tên gì?")["response"])
    assert "hải đăng" in same_thread

    base_fresh = _norm(baseline.reply("haidang", "session-2", "Mình tên gì và hiện ở đâu?")["response"])
    assert "hải đăng" not in base_fresh and "quy nhơn" not in base_fresh
    assert baseline.memory_file_size("haidang") == 0

    restarted_adv = AdvancedAgent(cfg, force_offline=True)
    adv_fresh = _norm(restarted_adv.reply("haidang", "session-2", "Mình tên gì và hiện ở đâu?")["response"])
    assert "hải đăng" in adv_fresh and "quy nhơn" in adv_fresh
    assert "cần thơ" not in adv_fresh and "đà lạt" not in adv_fresh


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """So sánh prompt tokens processed giữa Baseline và Advanced trên hội thoại dài."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        payload = ("Phân tích kiến trúc memory cho agent trong hội thoại dài. " * 9) + str(idx)
        baseline.reply("reader", "long-thread", payload)
        advanced.reply("reader", "long-thread", payload)

    assert advanced.compaction_count("long-thread") > 0
    assert baseline.compaction_count("long-thread") == 0
    assert 0 < advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")
    assert estimate_tokens("abc") > 0


def test_outside_dataset_user_isolation_and_path_safety(tmp_path: Path) -> None:
    """Ca ngoài dataset: hai user dùng chung tên thread không lẫn hồ sơ, và chặn path traversal."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.reply("user_1", "shared", "Mình tên là Thu Hà. Mình ở Hải Phòng.")
    agent.reply("user_2", "shared", "Mình tên là Quốc Bảo. Mình ở Vinh.")

    ans = _norm(agent.reply("user_1", "recall", "Mình tên gì và ở đâu?")["response"])
    assert "thu hà" in ans and "hải phòng" in ans
    assert "quốc bảo" not in ans and "vinh" not in ans

    with pytest.raises(ValueError):
        agent.profile_store.path_for("../../etc/passwd")
