from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model
from vi_text import normalize_text

# Các trường có tính bổ sung thay vì thay thế hoàn toàn khi người dùng nhắc thêm chi tiết.
_ADDITIVE_FIELDS = {"response_style", "interests"}
_PROFILE_LINE_RE = re.compile(r"^- ([a-z_]+):\s*(.+)$")


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


def _parse_profile_markdown(content: str) -> dict[str, str]:
    """Đọc các cặp field `- key: value` từ nội dung `User.md`."""

    fields: dict[str, str] = {}
    for line in (content or "").splitlines():
        match = _PROFILE_LINE_RE.match(line.strip())
        if match:
            key, value = match.group(1), match.group(2).strip()
            if value:
                fields[key] = value
    return fields


def _render_profile_markdown(user_id: str, fields: dict[str, str]) -> str:
    """Kết xuất hồ sơ user thành Markdown gọn, dễ đọc."""

    lines = [f"# User Profile: {user_id}", ""]
    for key, value in fields.items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines).rstrip() + "\n"


def _merge_additive_value(existing: str, new_value: str) -> str:
    """Gộp thêm chi tiết mới cho `response_style` / `interests` mà không làm mất ý cũ quan trọng."""

    if not existing:
        return new_value
    existing_norm = normalize_text(existing).casefold()
    new_norm = normalize_text(new_value).casefold()
    if new_norm in existing_norm:
        return existing
    if existing_norm in new_norm:
        return new_value
    # Giữ tối đa 3 đoạn gần nhất để không mất từ khóa style cốt lõi khi người dùng bổ sung ý.
    parts = [p.strip() for p in existing.split(" | ") if p.strip()]
    parts.append(new_value)
    return " | ".join(parts[-3:])


class AdvancedAgent:
    """Agent B: kết hợp short-term recent messages, persistent `User.md` và compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # Ánh xạ từ thread_id bên ngoài -> các khóa nội bộ đã tách theo user_id.
        self._thread_scopes: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) chỉ bật live mode khi không ép offline và config cho phép.
        self.langchain_agent = None

    def _scope_thread(self, user_id: str, thread_id: str) -> str:
        """Tạo khóa thread tách biệt theo user để hai người dùng không bao giờ dùng chung context."""

        scoped = f"{user_id}::{thread_id}"
        scopes = self._thread_scopes.setdefault(thread_id, [])
        if scoped not in scopes:
            scopes.append(scoped)
        return scoped

    def _persist_profile_updates(self, user_id: str, updates: dict[str, str]) -> None:
        """Ghi hoặc chỉnh sửa `User.md` trên đĩa theo các fact mới/đính chính."""

        if not updates:
            return

        current_text = self.profile_store.read_text(user_id)
        fields = _parse_profile_markdown(current_text)

        changed = False
        edited_in_place = bool(current_text) and all(
            line.strip() == "" or line.startswith("#") or _PROFILE_LINE_RE.match(line.strip())
            for line in current_text.splitlines()
        )

        for key, new_val in updates.items():
            old_val = fields.get(key)
            final_val = _merge_additive_value(old_val, new_val) if (key in _ADDITIVE_FIELDS and old_val) else new_val
            if old_val == final_val:
                continue

            if edited_in_place and old_val is not None:
                # Dùng edit_text thay thế đúng dòng fact cũ (xóa hoàn toàn thông tin cũ bị đính chính).
                replaced = self.profile_store.edit_text(
                    user_id, f"- {key}: {old_val}", f"- {key}: {final_val}"
                )
                if replaced:
                    fields[key] = final_val
                    continue

            fields[key] = final_val
            changed = True

        if changed:
            self.profile_store.write_text(user_id, _render_profile_markdown(user_id, fields))

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Điều hướng giữa chế độ offline xác định và live mode (bonus)."""

        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode is an optional bonus extension.")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Tổng số token user + assistant của `thread_id` (0 nếu thread chưa dùng)."""

        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        """Tổng số token prompt ngữ cảnh đã xử lý ở mọi lượt của `thread_id`."""

        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        """Kích thước file `User.md` của user tính theo byte."""

        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        """Tổng số lần compact đã xảy ra ở các phiên gắn với `thread_id`."""

        scopes = self._thread_scopes.get(thread_id)
        if not scopes:
            return 0
        return sum(self.compact_memory.compaction_count(scoped) for scoped in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Thực thi luồng offline 3 lớp memory với đầy đủ bước theo hợp đồng CP3."""

        # 1-2. Trích fact ổn định và lưu/cập nhật ngay vào User.md trên đĩa.
        updates = extract_profile_updates(message)
        self._persist_profile_updates(user_id, updates)

        # 3. Đưa tin nhắn user vào compact memory theo scope riêng của user + thread.
        scoped_thread = self._scope_thread(user_id, thread_id)
        self.compact_memory.append(scoped_thread, "user", message)

        # 4. Đo prompt context thực sự mang vào lượt này (profile + summary + recent).
        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        if self.compact_memory.keep_messages <= 0:
            turn_prompt_tokens += estimate_tokens(message)

        # 5. Sinh câu trả lời xác định từ persistent memory & context hiện tại.
        answer = self._offline_response(user_id, thread_id, message)

        # 6. Lưu phản hồi assistant vào compact memory và cộng các bộ đếm token.
        self.compact_memory.append(scoped_thread, "assistant", answer)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(answer)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        return {
            "response": answer,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Ước lượng lượng token ngữ cảnh một lượt: `User.md` + `summary` + `recent messages`."""

        profile_text = self.profile_store.read_text(user_id)
        scoped_thread = f"{user_id}::{thread_id}"
        ctx = self.compact_memory.context(scoped_thread)
        summary = str(ctx.get("summary", ""))
        recent_messages = ctx.get("messages", [])
        assert isinstance(recent_messages, list)

        recent_tokens = sum(estimate_tokens(str(msg.get("content", ""))) for msg in recent_messages)
        return estimate_tokens(profile_text) + estimate_tokens(summary) + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Sinh phản hồi dựa vào hồ sơ `User.md` trên đĩa (ưu tiên fact mới nhất)."""

        profile_text = self.profile_store.read_text(user_id)
        facts = _parse_profile_markdown(profile_text)

        # Dự phòng nếu User.md được ghi bằng văn bản tự do bên ngoài agent.
        if not facts and profile_text.strip():
            facts = extract_profile_updates(profile_text)

        # Kết hợp bổ sung fact từ context trong cùng thread nếu chưa có trong User.md.
        ctx = self.compact_memory.context(f"{user_id}::{thread_id}")
        for msg in ctx.get("messages", []):
            if isinstance(msg, dict) and msg.get("role") == "user":
                for k, v in extract_profile_updates(str(msg.get("content", ""))).items():
                    facts.setdefault(k, v)

        q = normalize_text(message).casefold()
        parts: list[str] = []

        if any(k in q for k in ("tên", "là ai", "tóm tắt")) and "name" in facts:
            parts.append(f"Tên của bạn là {facts['name']}.")
        if any(k in q for k in ("ở đâu", "nơi ở", "sống ở", "đang ở", "còn ở", "đang sống", "nơi mình")) and "location" in facts:
            parts.append(f"Hiện tại bạn đang ở {facts['location']}.")
        if any(k in q for k in ("nghề", "làm gì", "tóm tắt", "công việc")) and "profession" in facts:
            parts.append(f"Nghề nghiệp hiện tại của bạn là {facts['profession']}.")
        if any(k in q for k in ("đồ uống", "uống")) and "favorite_drink" in facts:
            parts.append(f"Đồ uống yêu thích của bạn là {facts['favorite_drink']}.")
        if any(k in q for k in ("món ăn", "ăn")) and "favorite_food" in facts:
            parts.append(f"Món ăn yêu thích của bạn là {facts['favorite_food']}.")
        if any(k in q for k in ("nuôi", "thú cưng", "con gì")) and "pet" in facts:
            parts.append(f"Bạn đang nuôi {facts['pet']}.")
        if any(k in q for k in ("style", "kiểu trả lời", "cách trả lời")) and "response_style" in facts:
            parts.append(f"Style trả lời bạn thích: {facts['response_style']}")
        if any(k in q for k in ("quan tâm", "tóm tắt", "sở thích")) and "interests" in facts:
            parts.append(f"Mối quan tâm kỹ thuật của bạn: {facts['interests']}")

        if parts:
            return " ".join(parts)

        if "?" in message or any(k in q for k in ("gì", "đâu", "nào", "nhắc lại", "tóm tắt", "biết")):
            if profile_text.strip() and not facts:
                return f"Dựa trên hồ sơ đã lưu: {normalize_text(profile_text)[:200]}"
            return "Mình chưa có thông tin đó trong hồ sơ hiện tại."

        return "Đã ghi nhận và cập nhật hồ sơ của bạn."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""

        raise NotImplementedError
