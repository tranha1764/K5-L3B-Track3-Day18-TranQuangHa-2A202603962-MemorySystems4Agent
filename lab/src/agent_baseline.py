from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _collect_thread_facts(messages: list[dict[str, str]]) -> dict[str, str]:
    """Tổng hợp fact tạm thời CHỈ từ các tin nhắn trong một thread duy nhất."""

    facts: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") == "user":
            updates = extract_profile_updates(msg.get("content", ""))
            if updates:
                facts.update(updates)
    return facts


def _answer_from_thread(question: str, facts: dict[str, str]) -> str:
    """Sinh câu trả lời offline xác định dựa trên bộ nhớ tạm của thread hiện tại."""

    q = normalize_text(question).casefold()
    parts: list[str] = []

    if any(k in q for k in ("tên", "là ai")) and "name" in facts:
        parts.append(f"Tên bạn là {facts['name']}.")
    if any(k in q for k in ("ở đâu", "nơi ở", "sống ở", "đang ở")) and "location" in facts:
        parts.append(f"Hiện tại bạn đang ở {facts['location']}.")
    if any(k in q for k in ("nghề", "làm gì")) and "profession" in facts:
        parts.append(f"Nghề nghiệp hiện tại của bạn là {facts['profession']}.")
    if any(k in q for k in ("đồ uống", "uống")) and "favorite_drink" in facts:
        parts.append(f"Đồ uống yêu thích của bạn là {facts['favorite_drink']}.")
    if any(k in q for k in ("món ăn", "ăn")) and "favorite_food" in facts:
        parts.append(f"Món ăn yêu thích của bạn là {facts['favorite_food']}.")
    if any(k in q for k in ("nuôi", "thú cưng", "con gì")) and "pet" in facts:
        parts.append(f"Bạn đang nuôi {facts['pet']}.")
    if any(k in q for k in ("style", "kiểu trả lời")) and "response_style" in facts:
        parts.append(f"Style bạn thích: {facts['response_style']}")
    if any(k in q for k in ("quan tâm", "tóm tắt")) and "interests" in facts:
        parts.append(f"Mối quan tâm kỹ thuật: {facts['interests']}")

    if parts:
        return " ".join(parts)

    if "?" in question or any(k in q for k in ("gì", "đâu", "nào", "nhắc lại", "tóm tắt", "biết")):
        return "Mình chưa có thông tin đó trong cuộc trò chuyện hiện tại."

    return "Đã ghi nhận thông tin trong phiên trò chuyện hiện tại."


class BaselineAgent:
    """Agent A (Đối chứng): chỉ nhớ trong phạm vi một thread, không lưu hồ sơ bền vững."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) chỉ bật live mode khi không ép offline và config cho phép.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Xử lý một lượt hội thoại và trả về dict chứa ít nhất khóa `response`."""

        # user_id không được dùng để nối lịch sử sang thread mới ở BaselineAgent.
        _ = user_id
        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode is an optional bonus extension.")
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Tổng số token user + assistant đã trao đổi trong `thread_id`."""

        state = self.sessions.get(thread_id)
        return state.token_usage if state else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        """Tổng số token ngữ cảnh (lịch sử + lượt hiện tại) đã phải nạp ở mọi lượt của thread."""

        state = self.sessions.get(thread_id)
        return state.prompt_tokens_processed if state else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline không có compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline không có file hồ sơ bền vững nên tăng trưởng bộ nhớ luôn bằng 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Chế độ offline xác định: chỉ dùng lịch sử của đúng `thread_id`."""

        state = self.sessions.setdefault(thread_id, SessionState())
        state.messages.append({"role": "user", "content": message})

        # Đếm toàn bộ lịch sử hiện có trong thread (đã bao gồm tin nhắn user vừa thêm).
        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in state.messages)
        state.prompt_tokens_processed += turn_prompt_tokens

        thread_facts = _collect_thread_facts(state.messages)
        answer = _answer_from_thread(message, thread_facts)

        state.messages.append({"role": "assistant", "content": answer})
        state.token_usage += estimate_tokens(message) + estimate_tokens(answer)

        return {
            "response": answer,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""

        raise NotImplementedError
