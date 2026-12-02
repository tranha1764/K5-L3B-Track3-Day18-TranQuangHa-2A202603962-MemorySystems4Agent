# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Trần Quang Hà
- **MSSV:** `2A202603962`
- **Link repo và commit code đã chạy:** [K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent](https://github.com/tranha1764/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent) (commit code xử lý `lab/src/`: `7d1fc95`)
- **Môi trường thực tế:** Python `3.12.10`, hệ điều hành `Windows 11` (`Windows-11-10.0.26300-SP0`), môi trường ảo `.venv` cài đặt từ `lab/config/requirements.txt` (`pytest==8.4.2`, `python-dotenv==1.0.1`, `tabulate==0.9.0`).
- **Lệnh cài đặt và chạy kiểm chứng (từ thư mục gốc repo):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc 3 lớp bộ nhớ và tách biệt `BaselineAgent` / `AdvancedAgent`
- **Short-term memory (trong phiên):** `BaselineAgent` ([agent_baseline.py](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/lab/src/agent_baseline.py)) lưu toàn bộ tin nhắn trong `self.sessions[thread_id]` (`SessionState`), không đọc/ghi `User.md`, không chia sẻ ngữ cảnh khi đổi `thread_id`.
- **Persistent memory (`User.md`):** `UserProfileStore` ([memory_store.py](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/lab/src/memory_store.py)) ánh xạ mỗi `user_id` tới `state/profiles/<user>/User.md`, hỗ trợ `read_text`, `write_text`, `edit_text` (thay đúng 1 lần xuất hiện) và `file_size`.
- **Compact memory:** `CompactMemoryManager` ([memory_store.py](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/lab/src/memory_store.py)) giữ nguyên `keep_messages` tin nhắn gần nhất; khi tổng token của `summary + messages` vượt `threshold_tokens` và có tin nhắn cũ nằm ngoài vùng giữ lại, phần tin nhắn cũ được chuyển vào `_merge_summary` (kế thừa fact ổn định trước đó + `summarize_messages` rút gọn) và tăng `compactions`.

### 2. Token estimator, định dạng `User.md`, correction/nhiễu và bảo vệ đường dẫn
- **Estimator (`estimate_tokens`):** Trả `0` cho chuỗi rỗng/chỉ có khoảng trắng; chuỗi có nội dung trả `max(1, math.ceil(len(stripped) / 4))`. Hàm này dùng chung cho `BaselineAgent`, `AdvancedAgent` và `CompactMemoryManager`.
- **Định dạng `User.md` & cập nhật:** `AdvancedAgent._persist_profile_updates` lưu các trường theo dạng Markdown `- <key>: <value>` (theo gợi ý `PROFILE_FIELDS`). Với các trường đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`), khi có thông tin đính chính, `edit_text` thay trực tiếp dòng cũ bằng giá trị mới để xóa sạch fact hết hiệu lực. Với trường có tính bổ sung (`response_style`, `interests`), `_merge_additive_value` giữ tối đa 3 ý gần nhất chưa trùng lặp.
- **Lọc câu hỏi, đính chính và nhiễu (`extract_profile_updates`):**
  - `_is_question_sentence` loại bỏ câu kết thúc bằng `?`, câu có từ nghi vấn (`là gì`, `tên gì`, `ở đâu`, `con gì`, `như thế nào`, `phải không`, `đâu mới là`) và yêu cầu nhắc lại (`nhắc lại giúp`, `tóm tắt ngắn`, `bạn thử nhớ`).
  - Tách câu theo mệnh đề để xử lý trường hợp đầu câu là phủ định/nhiễu nhưng cuối câu có fact thật (ví dụ: `"Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer."`).
  - `_NOISE_MARKERS` và `_NEGATION_CLAUSE_MARKERS` chặn câu đùa, nơi đi họp (`"nơi đi họp"`, `"bay ra họp"`), và câu phủ định (`"không còn ở..."`, `"không còn làm..."`).
  - `_extract_location_from_clause` và `_extract_profession_from_clause` xử lý mẫu đính chính (`"từ Huế sang Đà Nẵng"`, `"Huế chứ không còn ở Đà Nẵng"`, `"chuyển sang MLOps engineer"`).
- **Tách user/thread và bảo vệ đường dẫn:**
  - `UserProfileStore.path_for` chặn `..`, `/`, `\`, `:`, `\x00` và tên bắt đầu bằng `.` bằng `ValueError`; slugify kèm hash 8 ký tự cho ID hợp lệ không thuần ASCII và xác nhận `.resolve().is_relative_to(root_resolved)`.
  - `AdvancedAgent._scope_thread` tách khóa `CompactMemoryManager` thành `f"{user_id}::{thread_id}"` để hai user dùng chung tên thread không bao giờ lẫn lịch sử hoặc summary.

---

## Hai bảng benchmark CP4

Kết quả trích trực tiếp từ [lab/results/benchmark.txt](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/lab/results/benchmark.txt):

### Standard Benchmark (`lab/raw-data/conversations.json` — 10 conversations, 101 lượt, 14 câu recall)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline |              3317 |                   14735 |                0.000 |             1.04 |                     0 |           0 |
| Advanced |              3605 |                   29515 |                0.929 |             4.75 |                   727 |           0 |

### Long-Context Stress Benchmark (`lab/raw-data/advanced_long_context.json` — 1 conversation, 16 lượt, 3 câu recall)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline |              2845 |                   23309 |                0.000 |             1.00 |                     0 |           0 |
| Advanced |              3350 |                   11322 |                1.000 |             4.83 |                  1106 |          15 |

### Định nghĩa phép đo và tính lặp lại
- **Chuẩn hóa Recall (`recall_points`):** Chuẩn hóa Unicode về `NFC` và `casefold()` cả câu trả lời lẫn từng chuỗi trong `expected_contains`. Khớp toàn bộ → `1.0`; khớp một phần → `0.5`; không khớp hoặc `expected` rỗng → `0.0`.
- **Công thức `heuristic_quality` (thang `0–5`):**
  $$\text{quality} = \min\big(5.0,\ \text{coverage} + \text{substance} + \text{conciseness}\big)$$
  Trong đó: trả `0.0` nếu câu trả lời rỗng; $\text{coverage} = 3.5 \times \frac{\text{hits}}{|\text{expected}|}$ (hoặc `1.5` nếu `expected` rỗng); $\text{substance} = 1.0$ nếu câu trả lời không né tránh (`"chưa có thông tin"`, `"không biết"`) và đủ nội dung (`>= 15` ký tự hoặc `>= 4` từ), ngược lại `0.5`; $\text{conciseness} = 0.5$ nếu độ dài `<= 400` ký tự (`0.25` nếu dài hơn). Đây là thước đo heuristic offline trên khớp chuỗi và độ dài, **không** đại diện cho đánh giá ngữ nghĩa của LLM thật.
- **Phạm vi cộng chỉ số (`run_agent_benchmark`):** Cộng `token_usage`, `prompt_token_usage` và `compaction_count` trên **toàn bộ** training threads và recall threads (mỗi câu recall chạy ngay sau conversation tương ứng trên một thread mới hoàn toàn). `Memory growth (bytes)` là hiệu kích thước `User.md` sau trừ trước trên toàn bộ `user_id` của suite.
- **State sạch và đối chiếu 2 lần chạy:** `_run_suite` dùng `tempfile.TemporaryDirectory()` + `dataclasses.replace(base_config, state_dir=...)` cho từng suite/agent. Chạy `python lab/src/benchmark.py` hai lần liên tiếp cho kết quả giống hệt nhau ở cả 2 bảng.

---

## Phân tích và test CP5

### 1. Phân tích hành vi và trade-off
- **Recall qua instance mới:** Ở `AdvancedAgent`, các fact được ghi ngay xuống `state/profiles/<user>/User.md`, nên khi khởi tạo lại instance `AdvancedAgent` và hỏi ở một `thread_id` hoàn toàn mới, agent vẫn đọc từ đĩa để trả lời đúng (`0.929` ở Standard, `1.000` ở Stress), trong khi `BaselineAgent` chỉ đạt `0.000` ở cả hai suite vì đổi thread là mất lịch sử.
- **Chi phí prompt ở hội thoại ngắn (Standard):** `Advanced` xử lý `29,515` prompt tokens so với `14,735` của `Baseline` (cao hơn gần gấp đôi) vì mỗi conversation trong Standard chỉ dài 10 lượt ngắn (chưa vượt ngưỡng `compact_threshold_tokens = 600` nên `Compactions = 0`), trong khi `Advanced` phải đính kèm thêm toàn bộ `User.md` (`~727` bytes) vào ngữ cảnh ở mọi lượt (kể cả 14 lượt recall).
- **Hiệu quả compact ở hội thoại dài (Stress):** Khi hội thoại dài với các lượt tin tức lớn, `Baseline` phải nạp lại toàn bộ lịch sử tích lũy mỗi lượt nên tốn `23,309` prompt tokens. `Advanced` kích hoạt compaction **`15` lần**, giữ lại `keep_messages = 4` tin nhắn gần nhất cùng bản `summary` nhỏ gọn, giúp `Prompt tokens processed` giảm xuống còn **`11,322` tokens** (giảm **`51.5%`**) mà vẫn đạt `Cross-session recall = 1.000`.
- **Memory growth, rủi ro giữ fact sai/mất ý và giới hạn so khớp chuỗi:**
  - Hồ sơ `User.md` tăng lên `727` bytes (Standard) và `1,106` bytes (Stress). Nếu không kiểm soát hoặc không ghi đè khi đính chính, file sẽ phình to và tăng chi phí prompt cho mọi lượt về sau.
  - Nếu bộ trích xuất nhận nhầm câu hỏi/nhiễu, `User.md` sẽ lưu fact sai và kéo dài sang các phiên sau. Ngược lại, `summarize_messages` rút gọn tin nhắn cũ về 1 câu ngắn (`<= 110` ký tự) và giữ 3 lượt cũ gần nhất nên có thể làm rơi chi tiết thảo luận dài (ví dụ số liệu phụ trong tin tức).
  - Giới hạn so khớp chuỗi thể hiện rõ ở **`conv-02`** (Standard): 2 câu recall về `response_style` đạt `0.5` do trong `conv-02` người dùng bổ sung 3 câu diễn đạt `"bullet ngắn"` và `"giữ câu trả lời gọn"`, đẩy câu ở `conv-01` chứa đúng cụm `"ngắn gọn"` ra khỏi cửa sổ 3 đoạn gần nhất. Về ngữ nghĩa thì câu trả lời vẫn đúng phong cách ngắn gọn, nhưng `recall_points` so khớp chuỗi con `"ngắn gọn"` nên chỉ tính `0` cho phần tử đó.

### 2. Bộ test cá nhân và lỗi thực tế đã tìm – sửa
- **Test cá nhân trong [lab/tests/student/test_agents.py](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/lab/tests/student/test_agents.py)** (đều cô lập bằng `tmp_path` và `force_offline=True`):
  1. `test_user_markdown_read_write_edit`: Kiểm tra tạo mới, đọc rỗng, ghi, sửa đúng 1 lần (`edit_text`), trả `False` khi không tìm thấy, kiểm tra `file_size` và tách biệt 2 user `alice`/`bob`.
  2. `test_compact_trigger`: Kiểm tra kích hoạt compaction nhiều lần (`>= 2`), giữ chính xác 2 tin nhắn cuối, kế thừa fact `"Minh Anh"` trong `summary`, và tách biệt `thread-2`.
  3. `test_cross_session_recall`: Dùng tên và địa danh ngoài dataset (`Hải Đăng`, `Cần Thơ → Quy Nhơn`, nhiễu `Đà Lạt`) để kiểm chứng Baseline quên qua thread mới còn Advanced nhớ qua instance mới và cập nhật đúng đính chính.
  4. `test_compact_reduces_prompt_load_on_long_thread`: Kiểm tra hội thoại 24 lượt dài giúp `AdvancedAgent` giảm `prompt_token_usage` so với `BaselineAgent`.
  5. `test_outside_dataset_user_isolation_and_path_safety` (ca bổ sung ngoài dataset): Kiểm tra 2 user (`Thu Hà`/`Hải Phòng` và `Quốc Bảo`/`Vinh`) dùng chung tên thread `"shared"` không bị lẫn hồ sơ, đồng thời `path_for("../../etc/passwd")` ném `ValueError`.
- **Log bằng chứng chạy thật:**
  - Autograder: [lab/results/pytest-core.txt](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/lab/results/pytest-core.txt) → **`27 passed in 0.81s`**.
  - Student tests: [lab/results/pytest-student.txt](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/lab/results/pytest-student.txt) → **`5 passed in 0.44s`**.
- **Một lỗi đã phát hiện, cách sửa và kiểm chứng lại:**
  - **Lỗi phát hiện:** Khi chạy benchmark lần đầu và đối chiếu nội dung `User.md`, `Standard recall` chỉ đạt `0.607` và `Stress recall` đạt `0.667`. Nguyên nhân: (i) các câu hỏi/yêu cầu nhắc lại không có dấu `?` ở cuối (như `"Nhắc lại giúp mình: tên, món ăn yêu thích và mình nuôi con gì."`) lọt qua `_is_question_sentence` và ghi đè giá trị rác (`"gì"`, `"của mình"`) vào `User.md`; (ii) cụm `"corgi tên Bơ"` khớp vào `_NAME_PATTERN` làm ghi đè `name` thành `"Bơ"`; (iii) regex `nghề` bắt nhầm chữ `"nghiệp"` trong `"nghề nghiệp hiện tại"`; (iv) `_merge_additive_value` chỉ giữ 2 đoạn cuối làm rơi `"ngắn gọn"`.
  - **Cách sửa:** Bổ sung nhận diện câu hỏi không dấu `?` và siết điều kiện gán giá trị ở `extract_profile_updates` trong `memory_store.py`; giới hạn `_NAME_PATTERN` không bắt tên thú cưng; loại trừ `nghề(?!\s+nghiệp)` trong `_PROF_PATTERN`; mở rộng `_merge_additive_value` lên 3 đoạn gần nhất trong `agent_advanced.py`.
  - **Bằng chứng kiểm lại:** Sau khi sửa, toàn bộ `27 passed` ở autograder, `User.md` lưu chính xác `DũngCT` / `Huế` / `MLOps engineer`, recall tăng từ `0.607 → 0.929` (Standard) và `0.667 → 1.000` (Stress).

---

## Bonus và tự đánh giá

- **Bonus (B1, B2, B3):** **Không thực hiện** (tập trung hoàn thiện 100% phần bắt buộc chạy offline).
- **Tự đánh giá phần bắt buộc (`C1–C10`):**

| Mã | Tiêu chí | Điểm tự chấm | Tối đa | Ghi chú bằng chứng |
|---|---|---:|---:|---|
| C1 | Estimator dùng chung, ổn định | 5 | 5 | `estimate_tokens` trong `memory_store.py`, pass `cp1` |
| C2 | CRUD hồ sơ và đường dẫn user | 10 | 10 | `UserProfileStore`, pass `cp1` & student test |
| C3 | Compact memory có tác dụng | 15 | 15 | `CompactMemoryManager` + `summarize_messages`, pass `cp1`/`cp3` |
| C4 | Baseline và counter | 10 | 10 | `BaselineAgent`, pass `cp2` |
| C5 | Persistent recall qua instance mới | 15 | 15 | `AdvancedAgent`, pass `cp3` |
| C6 | Correction, nhiễu, tách user | 10 | 10 | Pass `cp3`, đã kiểm tra trực tiếp `User.md` |
| C7 | Định nghĩa chỉ số & bảng | 10 | 10 | `recall_points`, `heuristic_quality`, `format_rows` |
| C8 | Giao thức benchmark | 10 | 10 | `run_agent_benchmark` pass Spy test, chạy 2 lần giống nhau |
| C9 | Test cá nhân có assertion thật | 5 | 5 | 5 test pass trong `lab/tests/student/test_agents.py` |
| C10 | Báo cáo và bằng chứng | 10 | 10 | Đủ bảng, phân tích, lỗi tự sửa, log trong `lab/results/` |
| | **Tổng bắt buộc** | **100** | **100** | **Bonus: 0/10** |

- **Giới hạn còn lại:** Phiên bản offline sử dụng rule/regex tiếng Việt và ghép câu mẫu nên chưa hiểu được các từ đồng nghĩa hoặc cách diễn đạt hoàn toàn tự do ngoài mẫu (ví dụ `"bullet ngắn"` vs `"ngắn gọn"`), khác với khi chạy cùng một LLM thật.

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và phạm vi hỗ trợ:** Sử dụng trợ lý AI trong IDE (Antigravity) để giải thích cấu trúc đề, lập kế hoạch từng checkpoint CP1–CP5, gợi ý cài đặt các module, hỗ trợ chẩn đoán lỗi trích xuất qua đối chiếu `User.md` và soạn thảo test/báo cáo.
- **Cách tự kiểm chứng:** Kiểm tra từng checkpoint theo thứ tự (`cp1` → `cp5`), đọc trực tiếp nội dung `User.md` sinh ra sau benchmark để phát hiện lỗi regex, chạy `check_frozen.py`, `test_lab.py -q` và `benchmark.py` 2 lần liên tiếp để xác nhận tính lặp lại.
- **Tài liệu tham khảo:** Toàn bộ tài liệu nội bộ trong repo: [RULES.md](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/docs/RULES.md), [contracts.md](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/docs/contracts.md), [CHECKPOINTS.md](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/docs/CHECKPOINTS.md), [RUBRIC.md](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/docs/RUBRIC.md), [student_guide.md](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/docs/student_guide.md), [SUBMISSION.md](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/docs/SUBMISSION.md) và [vi_text.py](file:///d:/AI%20thực%20chiến%20-%20VinUni/lab/day%2018/K5-L3B-Track3-Day18-TranQuangHa-2A202603962-MemorySystems4Agent/lab/src/vi_text.py).
- **Khó khăn gặp phải:** Thiết kế `extract_profile_updates` sao cho vừa tách được mệnh đề đính chính/nhiễu trong cùng một câu ghép tiếng Việt, vừa không bị các câu hỏi không kết thúc bằng dấu `?` làm nhiễm bẩn `User.md`.
