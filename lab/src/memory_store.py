from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import KNOWN_LOCATIONS, find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Các cụm từ chỉ báo câu hỏi hoặc mệnh đề giả định/nhiễu không được ghi thành fact thật.
_QUESTION_PREFIXES = (
    "bạn có ",
    "bạn biết ",
    "bạn thử nhớ ",
    "hiện tại mình ",
    "mình tên gì",
    "mình đang ở đâu",
    "mình làm nghề gì",
    "đâu mới là",
    "tóm tắt ngắn",
    "tóm tắt về",
)
_NOISE_MARKERS = (
    "câu đùa",
    "đùa với",
    "nơi đi họp",
    "đi họp",
    "bay ra họp",
    "không sống ở",
    "không phải nơi ở",
    "không phải nghề",
    "ví dụ cũ",
    "đừng lấy",
    "đừng nói",
    "thông tin cũ",
    "nếu sau này",
    "nếu ai đó",
)
_NEGATION_CLAUSE_MARKERS = (
    "không còn ở ",
    "không còn làm ",
    "không còn là ",
    "không phải là ",
)

# Regex tên người dùng: tránh bắt nhầm tên thú cưng (như "corgi tên Bơ").
_NAME_PATTERN = re.compile(
    r"(?:mình\s+tên(?:\s+là)?|tên(?:\s+mình|\s+của\s+mình)?\s+là|(?:^|[:,])\s*tên)\s+"
    r"([A-ZÀ-ỸĐ][^\s,.;!?]*(?:\s+[A-ZÀ-ỸĐ][^\s,.;!?]*){0,3})"
)
_LOC_TRANSITION_PATTERN = re.compile(
    r"(?:từ|bỏ)\s+(" + "|".join(re.escape(x) for x in sorted(KNOWN_LOCATIONS, key=len, reverse=True)) + r")"
    r"\s+(?:sang|qua|tới|đến)\s+(" + "|".join(re.escape(x) for x in sorted(KNOWN_LOCATIONS, key=len, reverse=True)) + r")",
    re.IGNORECASE,
)
_LOC_POSITIVE_PREFIX = re.compile(
    r"(?:chuyển\s+sang\s+(?:sống\s+ở|ở)|chuyển\s+(?:đến|tới)|đang\s+sống\s+ở|đang\s+làm\s+việc\s+ở|"
    r"đang\s+ở|sống\s+ở|hiện\s+ở|nơi\s+ở\s+hiện\s+tại(?:\s+là)?|(?:^|\s)mình\s+ở)\s+",
    re.IGNORECASE,
)
# Regex nghề nghiệp: không khớp chữ "nghiệp" trong cụm "nghề nghiệp hiện tại".
_PROF_PATTERN = re.compile(
    r"(?:chuyển\s+sang(?:\s+làm)?|đổi\s+sang|đang\s+làm|làm\s+nghề|"
    r"nghề\s+nghiệp\s+hiện\s+tại(?:\s+vẫn)?\s+là|"
    r"nghề(?:\s+của\s+mình)?(?:\s+vẫn)?\s+là|"
    r"(?:^|\s)mình\s+làm|(?:^|[:,]\s*)nghề(?!\s+nghiệp))\s+"
    r"([A-Za-z0-9À-ỹĐđ][A-Za-z0-9À-ỹĐđ\s/+_-]{1,50}?)"
    r"(?=\s+(?:cho\s+startup|cho\s+một|nữa|chứ|với|để|nhé|nhưng|nếu)\b|[,.;!?]|$)",
    re.IGNORECASE,
)
_DRINK_PATTERN = re.compile(
    r"(?:đồ\s+uống\s+yêu\s+thích(?:\s+của\s+mình)?\s+là|mình\s+vẫn\s+uống|thích\s+uống)\s+"
    r"([^.,;\n!?]+?)(?=\s+(?:như\s+cũ|nhưng|mỗi\s+ngày)\b|[,.;!?]|$)",
    re.IGNORECASE,
)
_FOOD_PATTERN = re.compile(
    r"(?:món\s+ăn\s+yêu\s+thích(?:\s+của\s+mình)?\s+là|thích\s+ăn)\s+"
    r"([^.,;\n!?]+?)(?=\s+(?:và\s+thấy|đúng\s+là)\b|[,.;!?]|$)",
    re.IGNORECASE,
)
_PET_PATTERN = re.compile(
    r"(?:mình\s+)?nuôi(?:\s+một)?(?:\s+bé|\s+con)?\s+"
    r"([^.,;\n!?]+?)(?=\s+(?:vì|nên|rất)\b|[,.;!?]|$)",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Ước lượng số token ổn định dùng chung cho cả Baseline, Advanced và Benchmark.

    Quy ước:
    - Chuỗi rỗng hoặc chỉ chứa khoảng trắng -> 0 token.
    - Chuỗi có nội dung -> làm tròn lên theo tỷ lệ ~4 ký tự / token (>= 1).
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


@dataclass
class UserProfileStore:
    """Kho lưu trữ bền vững cho hồ sơ `User.md` tách biệt theo từng user."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Ánh xạ `user_id` tới `<root_dir>/<safe_user>/User.md`, chặn path traversal."""

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")
        raw = user_id.strip()

        # Từ chối trực tiếp các ký tự điều hướng hoặc phân tách đường dẫn nguy hiểm.
        if "\x00" in raw or "/" in raw or "\\" in raw or ":" in raw or ".." in raw or raw.startswith("."):
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if re.fullmatch(r"[A-Za-z0-9_-]+", raw):
            folder_name = raw
        else:
            # Với ID có ký tự Unicode/khoảng trắng hợp lệ: chuẩn hóa và gắn hash ngắn tránh trùng tên.
            normalized = unicodedata.normalize("NFKC", raw)
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", normalized).strip("_") or "user"
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8]
            folder_name = f"{slug}_{digest}"

        root_resolved = self.root_dir.resolve()
        candidate = (root_resolved / folder_name / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"Resolved profile path escapes root_dir: {candidate}")
        return candidate

    def read_text(self, user_id: str) -> str:
        """Đọc toàn bộ nội dung `User.md`; trả chuỗi rỗng nếu user chưa có hồ sơ."""

        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Ghi đè nội dung `User.md` (tự tạo thư mục cha) và trả về đường dẫn file."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Dùng newline="\n" để đếm byte nhất quán trên Windows và Linux.
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Thay thế đúng lần xuất hiện đầu tiên của `search_text` trong `User.md`."""

        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        updated = content.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        """Trả về kích thước hiện tại của `User.md` tính theo byte."""

        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size


def _is_question_sentence(sentence: str) -> bool:
    """Kiểm tra câu có phải là câu hỏi hoặc yêu cầu nhắc lại thông tin hay không."""

    lowered = sentence.casefold().strip()
    if not lowered or sentence.rstrip().endswith("?"):
        return True
    if any(lowered.startswith(prefix) for prefix in _QUESTION_PREFIXES):
        return True
    if any(req in lowered for req in ("nhắc lại giúp", "nhắc lại style", "nhắc lại tên", "bạn thử nhớ")):
        return True
    if re.search(r"\b(?:phải không|là gì|tên gì|ở đâu|con gì|nghề gì|như thế nào|đâu mới là)\b", lowered):
        return True
    return False


def _canonical_location(raw_name: str) -> str:
    """Chuẩn hóa tên địa danh theo danh sách `KNOWN_LOCATIONS` nếu khớp."""

    matches = find_known_locations(raw_name)
    return matches[0][0] if matches else raw_name.strip()


def _extract_location_from_clause(clause: str) -> str | None:
    """Trích địa danh nơi ở hiện tại từ một mệnh đề khẳng định, bỏ qua phủ định/nhiễu."""

    lowered = clause.casefold()
    if any(marker in lowered for marker in _NOISE_MARKERS):
        return None

    # Trường hợp đính chính rõ dạng "từ X sang Y": lấy địa danh đích Y.
    trans = _LOC_TRANSITION_PATTERN.search(clause)
    if trans:
        return _canonical_location(trans.group(2))

    # Nếu có cụm "X chứ không còn ...": chỉ xét phần khẳng định trước "chứ không còn".
    positive_part = re.split(r"\bchứ\s+không\s+(?:còn|phải)\b", clause, maxsplit=1, flags=re.IGNORECASE)[0]
    pos_lower = positive_part.casefold()
    if any(marker in pos_lower for marker in _NEGATION_CLAUSE_MARKERS):
        return None

    # Tìm mẫu khẳng định nơi ở đi kèm địa danh nằm trong KNOWN_LOCATIONS.
    for match in _LOC_POSITIVE_PREFIX.finditer(positive_part):
        tail = positive_part[match.end() :]
        locs = find_known_locations(tail)
        # Chỉ nhận nếu địa danh xuất hiện ngay sau động từ cư trú (trong phạm vi đầu đoạn tail).
        if locs and locs[0][1] <= 12:
            return locs[0][0]
    return None


def _extract_profession_from_clause(clause: str) -> str | None:
    """Trích nghề nghiệp hiện tại từ mệnh đề khẳng định, bỏ qua câu đùa và thông tin cũ."""

    lowered = clause.casefold()
    if any(marker in lowered for marker in _NOISE_MARKERS):
        return None

    positive_part = re.split(r"\bchứ\s+không\s+(?:còn|phải)\b", clause, maxsplit=1, flags=re.IGNORECASE)[0]
    pos_lower = positive_part.casefold()
    if any(marker in pos_lower for marker in _NEGATION_CLAUSE_MARKERS):
        return None

    match = _PROF_PATTERN.search(positive_part)
    if not match:
        return None

    candidate = normalize_text(match.group(1)).strip(" :-\"'")
    cand_lower = candidate.casefold()
    # Loại trừ trường hợp "chuyển sang sống ở ..." bị bắt nhầm thành nghề nghiệp hoặc câu hỏi.
    if not candidate or cand_lower.startswith(("sống ", "ở ", "từ ", "gì", "cũ", "mới", "của ")):
        return None
    if cand_lower in {"gì", "cũ", "mới", "việc"}:
        return None
    return candidate


def extract_profile_updates(message: str) -> dict[str, str]:
    """Trích các fact ổn định từ tin nhắn người dùng, bỏ câu hỏi/nhiễu và giữ bản đính chính."""

    normalized = normalize_text(message)
    if not normalized:
        return {}

    updates: dict[str, str] = {}
    for sentence in split_sentences(normalized):
        if _is_question_sentence(sentence):
            continue

        sent_lower = sentence.casefold()
        if any(marker in sent_lower for marker in ("nếu sau này", "nếu ai đó", "đừng lấy")):
            continue

        # 1. Tên người dùng (từ câu khẳng định giới thiệu tên).
        name_match = _NAME_PATTERN.search(sentence)
        if name_match and "không phải" not in sent_lower:
            raw_name = name_match.group(1).strip(" .,:;!?")
            if raw_name and raw_name.casefold() not in {"gì", "là"}:
                updates["name"] = raw_name

        # 2. Tách từng mệnh đề để tránh câu đùa/phủ định ở đầu câu làm mất fact thật ở cuối câu.
        clauses = [c.strip() for c in re.split(r"[;,]|\bnhưng\b", sentence) if c.strip()]
        for clause in clauses:
            clause_lower = clause.casefold()

            location = _extract_location_from_clause(clause)
            if location:
                updates["location"] = location

            profession = _extract_profession_from_clause(clause)
            if profession:
                updates["profession"] = profession

            if not any(m in clause_lower for m in _NOISE_MARKERS):
                drink_match = _DRINK_PATTERN.search(clause)
                if drink_match:
                    val = normalize_text(drink_match.group(1))
                    if val and val.casefold() not in {"gì", "của mình", "nào"}:
                        updates["favorite_drink"] = val

                food_match = _FOOD_PATTERN.search(clause)
                if food_match:
                    val = normalize_text(food_match.group(1))
                    if val and val.casefold() not in {"gì", "của mình", "nào"}:
                        updates["favorite_food"] = val

                pet_match = _PET_PATTERN.search(clause)
                if pet_match:
                    val = normalize_text(pet_match.group(1))
                    if val and not val.casefold().startswith(("con gì", "gì")):
                        updates["pet"] = val

        # 3. Style trả lời mong muốn: bắt buộc có động từ mong muốn + từ khóa style/trả lời.
        if (
            any(k in sent_lower for k in ("trả lời", "style", "bullet", "giải thích"))
            and any(v in sent_lower for v in ("muốn", "hãy", "thích", "ưu tiên", "giữ"))
            and "không thích câu trả lời" not in sent_lower
            and "thông tin ổn định gồm" not in sent_lower
        ):
            updates["response_style"] = sentence

        # 4. Mối quan tâm kỹ thuật (Python, AI, MLOps, benchmark...).
        if (
            any(k in sent_lower for k in ("quan tâm", "mối quan tâm", "mình thích", "vẫn thích", "dài hạn:"))
            and "style" not in sent_lower
            and "trả lời" not in sent_lower
            and "nếu có" not in sent_lower
        ):
            updates["interests"] = sentence

    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tạo bản tóm tắt gọn cho các tin nhắn cũ được chuyển vào compact memory."""

    if not messages or max_items <= 0:
        return ""

    # Giữ lại các mục gần nhất trong nhóm tin nhắn cũ, rút gọn độ dài mỗi mục để giảm token.
    selected = messages[-max_items:]
    lines: list[str] = []
    for item in selected:
        role = item.get("role", "user")
        content = normalize_text(item.get("content", ""))
        if not content:
            continue
        sentences = split_sentences(content)
        first_sentence = sentences[0] if sentences else content
        snippet = first_sentence[:110].rstrip() + ("..." if len(first_sentence) > 110 else "")
        lines.append(f"- {role}: {snippet}")
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Quản lý lịch sử hội thoại theo thread với cơ chế nén tin nhắn cũ thành summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "facts": {},
                "compactions": 0,
            }
        return self.state[thread_id]

    def _total_context_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state["summary"])
        messages = thread_state["messages"]
        assert isinstance(messages, list)
        return estimate_tokens(summary) + sum(
            estimate_tokens(str(msg.get("content", ""))) for msg in messages
        )

    def _merge_summary(self, thread_state: dict[str, object], older: list[dict[str, str]]) -> str:
        """Kế thừa fact từ summary cũ và gộp tóm tắt ngắn gọn cho phần lịch sử vừa nén."""

        facts = thread_state["facts"]
        assert isinstance(facts, dict)

        # Trích và cập nhật các fact ổn định từ tin nhắn cũ trước khi loại khỏi buffer recent.
        for msg in older:
            if msg.get("role") == "user":
                extracted = extract_profile_updates(str(msg.get("content", "")))
                if extracted:
                    facts.update(extracted)

        parts: list[str] = []
        if facts:
            fact_text = "; ".join(f"{k}: {v}" for k, v in facts.items())
            parts.append(f"Facts: {fact_text}")

        # Giữ lại 1-3 dòng bối cảnh gần nhất trong phần vừa nén để bảo toàn mạch chủ đề.
        recent_older_summary = summarize_messages(older, max_items=3)
        if recent_older_summary:
            parts.append(recent_older_summary)

        return "\n".join(parts).strip()

    def append(self, thread_id: str, role: str, content: str) -> None:
        """Thêm một lượt tin nhắn vào thread và kích hoạt compaction nếu vượt ngưỡng."""

        thread_state = self._ensure_thread(thread_id)
        messages = thread_state["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})

        # Chỉ nén khi tổng token context vượt ngưỡng VÀ có tin nhắn cũ nằm ngoài vùng keep_messages.
        keep = max(0, self.keep_messages)
        if len(messages) > keep and self._total_context_tokens(thread_state) > self.threshold_tokens:
            if keep > 0:
                older = messages[:-keep]
                recent = messages[-keep:]
            else:
                older = list(messages)
                recent = []

            if older:
                thread_state["summary"] = self._merge_summary(thread_state, older)
                thread_state["messages"] = recent
                thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        """Trả về trạng thái ngữ cảnh hiện tại của một thread (`messages`, `summary`, `compactions`)."""

        thread_state = self.state.get(thread_id)
        if not thread_state:
            return {"messages": [], "summary": "", "compactions": 0}
        messages = list(thread_state["messages"])  # bản sao nông tránh sửa nhầm state bên ngoài
        return {
            "messages": messages,
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        """Trả về số lần thread đã thực hiện compact memory."""

        thread_state = self.state.get(thread_id)
        if not thread_state:
            return 0
        return int(thread_state["compactions"])
