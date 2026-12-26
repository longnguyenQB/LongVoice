# LongVoice · Giọng kể vlog cá nhân

Bạn chỉ cần giao bản thu của mình một lần và gửi lời kể mỗi khi làm video. Codex đọc `AGENTS.md`, tự chạy các bước kỹ thuật trên máy đang mở dự án. Không có giao diện, dịch vụ chạy nền hay khóa API VieNeu Cloud.

Mã nguồn: [longnguyenQB/LongVoice](https://github.com/longnguyenQB/LongVoice). Hướng dẫn thiết lập, kiểm tra ngoại tuyến và xuất WAV trên máy thứ hai nằm trong [ZENBOOK.md](ZENBOOK.md). Các lệnh kỹ thuật trong tài liệu dành cho Codex thực hiện; chủ giọng không cần tự chạy terminal.

## Phụ thuộc và cài đặt

Máy cần Windows 64-bit, Python 3.11 trở lên để khởi động và mạng ở lần chuẩn bị đầu tiên. Bộ chạy tự tạo môi trường Python 3.11 riêng trong `.longvoice`; Git chỉ cần khi lấy mã bằng Git hoặc huấn luyện trên PC. Nếu nhận mã nguồn bằng ZIP, Zenbook không cần Git.

| Tệp | Vai trò |
|---|---|
| `requirements.txt` | Cài công cụ `uv` để chuẩn bị môi trường |
| `requirements/base.txt` | VieNeu, NumPy, FFmpeg và ONNX Runtime |
| `requirements/torch.txt` | Phiên bản PyTorch/Torchaudio; bộ chạy chọn nguồn wheel CPU hoặc CUDA |
| `requirements/pytorch.txt` | Transformers và thư viện cho mô hình đã gộp |
| `requirements/asr.txt` | ASR cục bộ, chỉ cài khi cần xử lý bản thu |

`lv/runtime.py` đọc trực tiếp các tệp trên; không phải giữ hai danh sách phiên bản riêng. Đây là các phụ thuộc trực tiếp đã chọn, không phải lockfile toàn bộ thư viện phụ thuộc. Bộ huấn luyện dùng `uv.lock` trong bản sao kho VieNeu chính thức và cấu hình tương thích trong `lv/training.py`.

Codex có thể chuẩn bị công cụ bằng `python -m pip install --user -r requirements.txt`, sau đó chạy `python -X utf8 longvoice.py --doctor`. LongVoice cài phần sinh giọng khi nạp bản thu hoặc gói giọng lần đầu. Zenbook dùng `--device cpu`; PyTorch CPU được cài từ nguồn wheel CPU riêng. ONNX Runtime được ghim ở bản đã khắc phục lỗi nạp dữ liệu ngoài của mô hình trong cache Windows.

GitHub chỉ chứa mã nguồn, hướng dẫn, requirements và kiểm thử. Bản thu, kịch bản, WAV xuất, gói giọng, trọng số cá nhân và `.longvoice` được giữ cục bộ. Clone repo không tự mang giọng cá nhân sang máy khác: cần nhận riêng một gói do chủ giọng tạo.

## Lần đầu trên PC RTX 4060

Gửi gói mã nguồn cùng bản ghi cho Codex trên PC. Có thể dùng lời nhắn sau.

> Mở dự án LongVoice, đọc AGENTS.md rồi làm trọn quy trình trên PC RTX 4060. Dùng bản thu của tôi đính kèm, tự cài, thử clone, huấn luyện nếu đủ dữ liệu, kiểm tra và chuẩn bị gói Zenbook. Đừng yêu cầu tôi chạy lệnh.

Một đoạn rõ khoảng 10–15 giây đủ để thử. Nếu muốn huấn luyện riêng, nên thu liền 20–30 phút, chỉ có giọng bạn, không nhạc, ít vang. Hãy kể chuyện theo nhịp tự nhiên như khi làm vlog, với nhiều câu khác nhau. Không cần tự cắt file hay gõ lại lời đã nói. Nhận WAV, MP3, M4A, FLAC, AAC, OGG, OPUS, WMA, WebM và MP4 có âm thanh.

## Lần đầu trên Zenbook

Gói riêng `Zenbook-*.zip` được PC tạo trong `exchange`. Gói có mã nguồn, mẫu giọng ngắn và mô hình cá nhân nếu huấn luyện thành công. Gói không có môi trường Python, toàn bộ bản thu, dữ liệu huấn luyện hay các trọng số công khai có thể tải lại. Lần chuẩn bị đầu tiên trên mỗi máy cần mạng để tải các tài nguyên.

Nếu đã chỉ định thư mục dùng chung, Codex có thể chuyển tệp qua đó. Khi hai máy chưa có đường truyền chung, cần đưa gói riêng sang Zenbook một lần. Không đăng công khai gói này. Mở gói đã giải nén trong Codex trên Zenbook hoặc đưa tệp ZIP cho Codex ở máy đó.

> Đọc AGENTS.md, thiết lập LongVoice trên Zenbook, nạp gói giọng từ PC, kiểm tra bằng CPU khi bật chế độ ngoại tuyến rồi tạo file WAV cho phần lời tôi gửi.

## Mỗi vlog sau đó

Gửi văn bản trực tiếp trong cửa sổ Codex của dự án hoặc đính kèm tệp TXT. Ví dụ dưới đây là lời bạn gửi Codex.

> Đọc nguyên văn bằng giọng của tôi và trả file WAV.\
> Sáng nay trời mưa. Tôi mang ghế ra hiên, ngồi nghe nước rơi trên mái tôn.\
> Lâu rồi tôi mới có một buổi sáng thong thả như thế.

Mỗi đoạn xuống dòng có một khoảng nghỉ. Kết quả nằm trong `output/speech-*.wav` ở định dạng mono PCM 16 bit, 48 kHz. Mỗi lần xuất có tên mới và một tệp JSON nhỏ ghi thông số kỹ thuật. Codex trả đường dẫn trực tiếp tới WAV. Bạn có thể tiếp tục soạn video khi PC đã tắt sau khi Zenbook vượt qua kiểm tra ngoại tuyến.

## Hiểu kết quả

- **reference** dùng mẫu 3–8 giây đã chọn từ bản thu. Mô hình gốc trên CPU dùng ONNX FP32.
- **merged** dùng trọng số v3 Turbo đã gộp LoRA với thông tin giọng của bạn. Phần chạy PyTorch trên CPU là thử nghiệm. SDK chưa nạp mô hình đã tinh chỉnh qua ONNX. Nếu bản này gặp lỗi, LongVoice thử dùng mẫu gốc của chính bạn và báo rõ kết quả.
- Hệ thống chọn giữa hai bản bằng kiểm tra ngoại tuyến và điểm tương đồng trên một câu thử. Điểm này chỉ dùng để xếp thứ tự hai bản. Nghe lại cách phát âm, chất giọng địa phương và nhịp kể mới biết độ giống thực tế. Có thể nhờ Codex xuất riêng cả hai bản với cùng văn bản.
- Huấn luyện tự động dùng ngưỡng do dự án chọn là ít nhất 100 đoạn khác nhau và 600 giây sau lọc. Dữ liệu chép lời tự động có thể sai. Tệp ngắn hoặc chưa đủ sạch vẫn dùng được cho chế độ mẫu khi có ít nhất một đoạn rõ.
- Mã, bản thu và mô hình riêng được xử lý tại máy. Khi gửi tệp hoặc lời thoại vào một dịch vụ trò chuyện, cách dịch vụ đó lưu dữ liệu tùy thuộc vào thiết lập tài khoản. Để giữ bản thu trên máy, có thể đưa đường dẫn cục bộ cho Codex. Gói chuyển máy có chứa giọng và không mã hóa. Hãy dùng thư mục chỉ bạn kiểm soát.

## Tài liệu kỹ thuật

- [VieNeu v3 Turbo và SDK Python](https://pypi.org/project/vieneu/3.9.1/)
- [Mã nguồn nạp giọng và lựa chọn thiết bị](https://github.com/pnnbao97/VieNeu-TTS/blob/main/src/vieneu/v3turbo.py)
- [Tạo bộ dữ liệu và huấn luyện LoRA](https://github.com/pnnbao97/VieNeu-TTS/blob/main/finetune/README.md)
- [Chép lời cục bộ bằng faster-whisper](https://github.com/SYSTRAN/faster-whisper)
