# BÀI LÀM: TÍNH TOÁN — CƠ CHẾ TOKENIZATION & CONTEXT WINDOW

## 1. Khái niệm Tokenization & Đặc thù xử lý Tiếng Việt

### Cơ chế Tokenization là gì?
- **Tokenization** là quá trình phân rã (chia nhỏ) một đoạn văn bản thô (Raw String) thành các phần tử nhỏ hơn gọi là **Tokens** (có thể là một từ hoàn chỉnh, từ con/sub-word, ký tự hoặc dấu câu).
- Đây là bước tiền xử lý bắt buộc của LLM: Chuyển đổi các token này thành chuỗi chỉ số (Token IDs), sau đó ánh xạ thành các Vector toán học (Embeddings) để mô hình AI có thể hiểu và tính toán xác suất.

### Vì sao Tiếng Việt tiêu tốn nhiều Token hơn Tiếng Anh?
- **Sự lệch lạc dữ liệu huấn luyện (Training Data Bias):** Các bộ Tokenizer phổ biến hiện nay (như Byte-Pair Encoding - BPE, WordPiece, SentencePiece) được xây dựng và tối ưu dựa trên kho dữ liệu khổng lồ chủ yếu bằng **Tiếng Anh**.
- **Cấu trúc Từ vựng (Vocabulary Representation):**
  - Trong tập từ vựng chuẩn (Vocabulary) của LLM, đa số từ Tiếng Anh thông dụng được lưu trữ dạng 1 token duy nhất (ví dụ: "technology" = 1 token).
  - Trái lại, Tiếng Việt chứa ký tự có dấu (Unicode) và cấu trúc từ ghép (ví dụ: "công nghệ", "học sinh"). Do không nằm trọn trong tập từ vựng chuẩn, Tokenizer bắt buộc phải chẻ nhỏ một từ Tiếng Việt thành nhiều **sub-words** hoặc **byte-level tokens**.
- **Kết quả:** Cùng một câu văn có dung lượng thông tin tương đương, Tiếng Việt thường tiêu tốn gấp **1.5 đến 2 lần** số lượng token so với Tiếng Anh (`1 word Tiếng Anh ≈ 1.3 tokens`, trong khi `1 word Tiếng Việt ≈ 1.5 – 2 tokens`).

---

## 2. Phân tích hiện tượng tràn Context Window & Hậu quả

### Bối cảnh toán học:
- **Dung lượng Request gửi đi:** ~12,000 tokens (Tài liệu + Prompt tóm tắt).
- **Giới hạn Context Window mặc định của Ollama (Qwen2.5-Coder:7B):** 8,192 tokens.
- **Quy tắc cơ bản:** `Context Window Max = Prompt Tokens (Input) + Completion Tokens (Output)`.

### Hiện tượng xảy ra & Giải thích nguyên nhân:
Xảy ra **Lỗi tràn Context Window (Context Window Overflow / Limit Exceeded)** với các hậu quả kỹ thuật cụ thể:

1. **Bị cắt xén dữ liệu tự động (Prompt Truncation):**
   - Do Input (12,000 tokens) vượt quá trần 8,192 tokens, Ollama/Qwen sẽ tự động cắt bỏ (truncate) khoảng 3,808 tokens (thường là cắt xén phần đầu hoặc phần giữa của tài liệu) để ép Input vừa vặn với kích thước 8,192.
2. **Không còn không gian sinh câu trả lời (Zero/Low Completion Space):**
   - Nếu Input chiếm toàn bộ 8,192 tokens của Context Window, mô hình sẽ không còn dung lượng trống cho tham số `completion_tokens` (`Completion Tokens = 8,192 - 8,192 = 0`). AI sẽ lập tức dừng sinh text, trả về phản hồi rỗng hoặc câu văn bị đứt đoạn giữa chừng.
3. **Suy giảm chất lượng tóm tắt & Hiện tượng Bịa đặt (Hallucination):**
   - Do bị mất hơn 1/3 nội dung tài liệu kỹ thuật, Chatbot không thể nắm bắt trọn vẹn ngữ cảnh, dẫn đến bản tóm tắt bị thiếu các bước kỹ thuật quan trọng, hiểu sai ý hoặc tự bịa ra thông tin không có trong văn bản.

---

## 3. Các giải pháp kỹ thuật khắc phục

### Giải pháp 1: Áp dụng kỹ thuật Chunking & Kịch bản xử lý MapReduce
- **Bước 1 (Chunking - Chia nhỏ):** Tách tài liệu 12,000 tokens thành các đoạn nhỏ hơn (chunks), ví dụ mỗi chunk khoảng 2,000 – 3,000 tokens, có thiết lập độ đè `overlap` (~200 tokens) giữa các đoạn để không bị đứt đoạn ngữ cảnh.
- **Bước 2 (Giai đoạn Map - Tóm tắt song song/tuần tự):** Lần lượt gửi từng chunk vào LLM kèm prompt: *"Tóm tắt các ý chính của đoạn văn bản này"*. Kết quả thu được các bản tóm tắt ngắn cho từng phần.
- **Bước 3 (Giai đoạn Reduce - Tổng hợp hoàn chỉnh):** Gom tất cả các bản tóm tắt ngắn ở bước Map lại thành một Prompt duy nhất (lúc này tổng dung lượng chỉ còn khoảng 1,500 – 2,000 tokens) và gửi cho LLM với yêu cầu: *"Hãy tổng hợp các bản tóm tắt trên thành một bài tóm tắt kỹ thuật hoàn chỉnh"*.

### Giải pháp 2: Tăng kích thước Context Window (`num_ctx`) trong cấu hình Ollama
- **Bản chất:** Mô hình Qwen2.5-Coder hỗ trợ Context Window gốc lên tới 32k/128k tokens, tuy nhiên Ollama để giá trị mặc định là `num_ctx = 8192` để tiết kiệm RAM/VRAM.
- **Cách thực hiện:**
  - **Cách 2.1: Tạo Custom Modelfile trong Ollama:**
    Tạo file `Modelfile` với nội dung:
    ```dockerfile
    FROM qwen2.5-coder:7b
    PARAMETER num_ctx 16384
    ```
    Khởi tạo model mới: `ollama create qwen2.5-coder-16k -f Modelfile`.
  - **Cách 2.2: Cấu hình qua Spring AI Properties:**
    ```properties
    spring.ai.ollama.chat.options.num-ctx=16384
    ```
- **Lưu ý:** Việc tăng `num_ctx` lên 16,384 đòi hỏi phần cứng máy tính phải có đủ RAM/VRAM khả dụng để xử lý.

### Giải pháp 3 (Bổ sung - Chuyển sang Cloud API):
- Nếu phần cứng Local không đáp ứng đủ tài nguyên cho `num_ctx 16k`, có thể chuyển profile sang sử dụng Cloud API như **Google Gemini 2.5 Flash** (hỗ trợ Context Window cực lớn lên tới **1,000,000+ tokens**), hoàn toàn xử lý trơn tru request 12,000 tokens chỉ trong 1 lần gọi.