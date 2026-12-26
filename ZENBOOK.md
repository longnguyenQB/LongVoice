# Dùng LongVoice trên Zenbook

Tài liệu này dành cho Codex đang làm việc trực tiếp trên Zenbook của chủ giọng. Codex đọc [AGENTS.md](AGENTS.md), tự cài đặt, chạy lệnh, đọc log, sửa lỗi và trả WAV. Chủ giọng chỉ cung cấp vị trí gói giọng và phần lời cần đọc; không phải mở terminal hay tự chọn tham số.

Sau khi chuẩn bị và kiểm thử ngoại tuyến thành công trên Zenbook, máy có thể tạo WAV khi PC RTX đã tắt. LongVoice không cần GUI, web server, dịch vụ thường trú hay khóa API để sinh giọng cục bộ.

## Chọn một cách lấy mã nguồn

### Cách 1: mã nguồn từ GitHub và gói giọng riêng

[Kho LongVoice](https://github.com/longnguyenQB/LongVoice) chỉ chứa mã nguồn, tài liệu và kiểm thử. Bản thu, lời kể, WAV đầu ra, mẫu giọng và trọng số cá nhân không nằm trên GitHub. Clone kho không tự mang giọng đã chuẩn bị từ PC sang Zenbook.

Codex lấy mã vào thư mục mới, có quyền ghi và đường dẫn ngắn. Ví dụ sau dùng `C:\LV\LongVoice`; Codex chọn đường dẫn phù hợp nếu vị trí đó không ghi được. Git chỉ cần cho cách lấy mã này.

```powershell
git clone https://github.com/longnguyenQB/LongVoice.git "C:\LV\LongVoice"
Set-Location "C:\LV\LongVoice"
```

Nhận riêng tệp `LongVoice-*.lv.zip` do chính chủ tạo trên PC qua USB, thư mục riêng hoặc nơi trung chuyển đã được chủ giọng cho phép. Có thể đặt tệp trong `exchange` hoặc giữ ở vị trí riêng rồi chỉ định đường dẫn đầy đủ. Nếu có mã SHA-256 từ PC, Codex đối chiếu trước khi nạp:

```powershell
Get-FileHash -Algorithm SHA256 "C:\DuLieuRieng\LongVoice-ho-so.lv.zip"
```

Tên tệp trên là ví dụ; mọi lệnh trong tài liệu đều do Codex thực hiện với đường dẫn thật. Gói `.lv.zip` chứa dữ liệu giọng riêng và không mã hóa. Không thêm gói, trọng số, bản thu hoặc WAV vào Git, GitHub Releases, Git LFS hay nơi công khai. Tài khoản Codex trên hai máy không tự đồng bộ ổ đĩa.

### Cách 2: gói riêng `Zenbook-*.zip` đã có từ PC

Gói này chứa mã nguồn cùng một gói giọng trong `LongVoice/exchange`. Chỉ cần chuyển một tệp ZIP riêng này; không cần chuyển thêm một bản `.lv.zip` giống hệt. Không cần Git để dùng mã đã có trong gói.

Codex kiểm tra SHA-256 nếu có, CRC và toàn bộ đường dẫn thành viên trước khi giải nén. Từ chối đường dẫn tuyệt đối, thành phần `..`, đường dẫn ổ đĩa, symlink và tên trùng khi không phân biệt hoa thường. Giải nén vào thư mục mới, không ghi đè hồ sơ hoặc môi trường cũ. Sau đó chuyển tới thư mục `LongVoice` có `longvoice.py` và chỉ định tệp `.lv.zip` bên trong `exchange` khi nạp giọng.

Gói không kèm môi trường Python của PC, toàn bộ bản thu, bộ dữ liệu huấn luyện hoặc các trọng số công khai tải lại được. Với gói cũ, dùng hướng dẫn và mã đi kèm để chuẩn bị; nếu thiếu `requirements.txt`, cài `uv` theo bước dưới.

## Codex chuẩn bị lần đầu

1. Kiểm tra Python 3.11 trở lên, `uv`, quyền ghi và dung lượng trống trước khi tải nhiều GB. Có thể cần mạng để cài Python, thư viện và tải trọng số công khai. Không cần NVIDIA/CUDA để dùng Zenbook bằng CPU.
2. Nếu thiếu Python, Codex cài từ nguồn chính thức trong phạm vi người dùng khi phù hợp. Nếu đã có Python và thiếu `uv`, chạy từ thư mục dự án:

   ```powershell
   python -m pip install --user -r requirements.txt
   ```

   `requirements.txt` chuẩn bị `uv==0.14.0`. Bộ chạy đọc trực tiếp các tệp trong `requirements/` để cài nhóm thư viện phù hợp; nhóm cơ bản gồm ONNX Runtime đã cố định phiên bản. Khi dùng gói cũ chưa có tệp bootstrap, Codex có thể cài `uv` bằng:

   ```powershell
   python -m pip install --user uv
   ```

3. Chạy chẩn đoán:

   ```powershell
   python -X utf8 longvoice.py --device cpu --doctor
   ```

   `--doctor` chỉ kiểm tra, chưa cài mô hình và chưa chứng minh sinh được giọng. Nếu dùng `uv` để gọi Python, lệnh tương đương là:

   ```powershell
   uv run --no-project --python 3.11 python -X utf8 longvoice.py --device cpu --doctor
   ```

4. Nạp đúng gói giọng riêng và giữ tiến trình chạy đến khi xong:

   ```powershell
   python -X utf8 longvoice.py --device cpu --bundle "C:\DuLieuRieng\LongVoice-ho-so.lv.zip"
   ```

   Hoặc trỏ tới gói trong `exchange` của bộ Zenbook đã giải nén. Khi có cả lời kể, thêm `--text "C:\DuLieuRieng\loi-ke.txt"` để xử lý ngay. Không đưa nội dung lời kể trực tiếp lên dòng lệnh.

Bộ chạy tạo môi trường Python 3.11 mới trong `.longvoice/env-onnx` và, khi gói có mô hình đã gộp, `.longvoice/env-pytorch`. PyTorch cho đường CPU được cài từ chỉ mục CPU chính thức. Không sao chép hoặc trỏ tới `.longvoice/env-cuda` của PC. Tài nguyên công khai được lưu cục bộ, mặc định dưới `.longvoice/cache`; bản thu và mô hình cá nhân không được tải lên dịch vụ ngoài.

Lượt nạp thử `reference` bằng ONNX FP32 và thử `merged` bằng PyTorch CPU float32 nếu có trọng số cá nhân. Mỗi chế độ tạo WAV thật; bộ chạy còn mở tiến trình mới để thử sinh giọng ngoại tuyến. Chỉ chạy một lệnh có thể ghi hồ sơ tại một thời điểm.

## Xác nhận ngoại tuyến trên chính Zenbook

Sau lượt chuẩn bị, Codex chạy một lệnh mới:

```powershell
python -X utf8 longvoice.py --device cpu --offline --check
```

Nếu gọi Python qua `uv`, đặt `--offline` ở cả `uv run` và LongVoice:

```powershell
uv run --offline --no-project --python 3.11 python -X utf8 longvoice.py --device cpu --offline --check
```

Lần này phải tạo WAV mới trong thư mục kiểm thử mới. Codex kiểm tra `.longvoice/active.json`, các mục `checks.reference` và `checks.merged` nếu có, cùng `.longvoice/profiles/<hồ-sơ>/test-*/checks.json`. Đối chiếu `device`, `backend`, `voice`, `offline`, lỗi và đường dẫn `preview`; kiểm tra WAV có âm thanh, đúng thời lượng, không cắt đỉnh và không hụt hoặc lặp câu. Nếu có ASR cục bộ, có thể chép ngược để tìm chỗ cần kiểm tra; nhận dạng tự động không thay thế việc nghe.

`--offline` tắt tải tài nguyên và chặn kết nối socket Python trong tiến trình sinh giọng. Nó không tắt mạng toàn hệ điều hành. Chỉ kết luận chạy ngoại tuyến sau khi lượt này sinh WAV thành công. Nếu chỉ `reference` hoạt động, báo chính xác chế độ đã đạt và xử lý lỗi `merged` riêng.

Gói cá nhân đã được thử trên CPU của PC trong môi trường mới, gồm cả lượt sinh giọng ngoại tuyến riêng. Kết quả đó không phải kiểm thử phần cứng Zenbook. Codex phải thực hiện các bước trên ở máy Zenbook thực tế trước khi báo máy này đã sẵn sàng.

## Chọn bản giọng và đọc kịch bản tiếp theo

`reference` dùng mẫu ngắn đã chọn từ chính bản thu. `merged` dùng mô hình đã gộp sau huấn luyện LoRA và thông tin giọng Long. Đường `merged` trên CPU vẫn là thử nghiệm; SDK hiện dùng PyTorch cho trọng số đã tinh chỉnh này.

Trong đánh giá cục bộ của hồ sơ cá nhân hiện có, `reference` cho điểm tương đồng cao hơn khi đối chiếu với các đoạn giọng thật trên các câu thử, nên được ưu tiên để đọc lời kể. Bản LoRA đã kiểm tra vẫn có trong gói để so sánh. Đây là kết quả giới hạn của hồ sơ và các mẫu đã thử, không phải bảo đảm mọi câu đều tốt hơn. Không đổi điểm cosine thành phần trăm giống giọng thật. Lựa chọn tự động của CLI dựa trên một câu kiểm tra và có thể khác; dùng `--mode reference` khi muốn giữ lựa chọn ưu tiên này cho một lần xuất.

Khi đã có `.longvoice/active.json` và chỉ có văn bản mới, Codex dùng hồ sơ hiện tại. Không cần bản thu, nạp lại gói, dùng `--retry` hoặc huấn luyện lại. Nếu lời kể được dán trong chat, Codex lưu nguyên phần lời cần đọc vào tệp UTF-8 mới trong `input`, giữ dấu câu, số, từ địa phương và xuống dòng.

```powershell
python -X utf8 longvoice.py --device cpu --offline --mode reference --text "input\loi-ke.txt"
```

Khi chủ giọng yêu cầu so sánh bản đã huấn luyện trên cùng văn bản:

```powershell
python -X utf8 longvoice.py --device cpu --offline --mode merged --text "input\loi-ke.txt"
```

Mỗi lần xuất tạo tệp mới `output/speech-*.wav` và JSON cùng tên. WAV là mono PCM 16 bit, 48 kHz. Codex kiểm tra đầu ra rồi trả đường dẫn tuyệt đối có thể mở, thời lượng và chế độ đã dùng. Không sửa lời để khớp với kết quả ASR, không tự dùng giọng dựng sẵn khi có lỗi.

## Sau khi cập nhật mã nguồn

Nếu bản cập nhật từ GitHub thay đổi các tệp requirements, Codex giữ hồ sơ đang có và chuẩn bị lại thư viện cần thiết bằng lượt kiểm tra có mạng, rồi xác nhận trong tiến trình ngoại tuyến mới:

```powershell
python -X utf8 longvoice.py --device cpu --check
python -X utf8 longvoice.py --device cpu --offline --check
```

Hai lệnh dùng hồ sơ đã đăng ký, không huấn luyện lại và không cần nạp lại gói. Không dùng `--offline` ngay từ đầu để cài một tập thư viện mới chưa được chuẩn bị. Giữ môi trường và hồ sơ của từng máy độc lập; chỉ đồng bộ mã nguồn công khai qua Git.

## Khi gặp lỗi

| Hiện tượng | Codex kiểm tra và xử lý |
| --- | --- |
| Thiếu Python hoặc không tìm thấy `uv` | Kiểm tra công cụ trong phiên hiện tại, cài phạm vi người dùng và thử lại `--doctor`. Không yêu cầu chủ giọng tự chạy lệnh. |
| Báo chưa cài đủ bộ chạy khi dùng `--offline` | Nếu được dùng mạng, chạy `--device cpu --check` để chuẩn bị tài nguyên công khai còn thiếu, rồi mở tiến trình mới chạy lại `--offline --check`. Khi chưa có hồ sơ, nạp đúng gói bằng `--bundle` trước. |
| SHA-256, CRC hoặc nội dung gói không hợp lệ | Giữ nguyên bản đang có, đối chiếu gói gốc của chủ giọng và nhận lại qua nơi được phép; không bỏ kiểm tra toàn vẹn. |
| Có nhiều gói hoặc tệp đầu vào | Chỉ định đúng đường dẫn đã được giao bằng `--bundle` và `--text`; không đoán theo tên gần giống. |
| `merged` lỗi nhưng `reference` chạy được | Đọc `checks.json` và lỗi của chế độ `merged`, kiểm tra môi trường CPU, thư viện và tệp trọng số/tokenizer. Dùng `--mode reference` để xuất từ mẫu riêng đã đạt, đồng thời báo giới hạn và sửa lỗi nếu có thể. |
| Tải hoặc sinh giọng bị ngắt | Đọc log của tiến trình và dung lượng trống; tiếp tục tải/chạy đến khi hoàn tất. Không xóa hồ sơ hay cache của người dùng để thử lại một cách mù quáng. |
| WAV có lỗi phát âm, hụt câu hoặc lặp | Đối chiếu nguyên văn, chia đoạn theo cách bộ chạy hỗ trợ, thử lại phần lỗi và kiểm tra bằng nghe/ASR cục bộ nếu có. Không đổi kịch bản khi chưa được yêu cầu. |

Hồ sơ và môi trường nằm trong `.longvoice`; bản nghe thử nằm dưới `.longvoice/profiles/<hồ-sơ>/test-*`; WAV bàn giao nằm trong `output`. Log huấn luyện ở `.longvoice/jobs/lv-*/train.log` thuộc máy PC đã huấn luyện và không được kèm trong gói Zenbook. Khi cần lưu log chẩn đoán trên Zenbook, Codex tạo tệp riêng cục bộ trong `.longvoice`, giữ lại lỗi đầy đủ và tránh đưa dữ liệu cá nhân lên GitHub.

Có thể chạy kiểm thử mã sau khi thay đổi chương trình:

```powershell
uv run --no-project --python 3.11 --with numpy --with imageio-ffmpeg python -X utf8 -m unittest discover -v
```

Đây là kiểm thử phần mềm với mô hình mô phỏng. Kết luận về khả năng dùng giọng trên Zenbook vẫn phải dựa vào WAV thật từ SDK và lượt kiểm thử ngoại tuyến trên máy đó.

## Lời nhắn giao việc cho Codex

> Đọc AGENTS.md và ZENBOOK.md trong LongVoice. Dùng gói giọng riêng tôi chỉ định, tự chuẩn bị môi trường CPU trên Zenbook, nạp giọng và kiểm thử lại bằng tiến trình ngoại tuyến mới. Sau đó đọc nguyên văn kịch bản của tôi, ưu tiên bản reference đã kiểm tra, trả WAV cùng thời lượng và báo lỗi nếu còn. Không yêu cầu tôi chạy lệnh, không tạo giao diện và không tải dữ liệu giọng lên GitHub.
