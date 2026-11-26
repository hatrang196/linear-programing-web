# LP Solver — Giải Quy hoạch Tuyến tính Trực tuyến

Ứng dụng web giải bài toán quy hoạch tuyến tính trực tiếp trên trình duyệt, hiển thị từng bước biến đổi bảng từ vựng cho đến khi tìm được nghiệm tối ưu.

**Live Demo:** https://hatrang196.github.io/linear-programing-web/

## Tính năng chính
* **Tùy chỉnh bài toán linh hoạt:** Hỗ trợ từ **2–8 biến** và **1–10 ràng buộc**, chọn bài toán tối đa (`max`) hoặc tối thiểu (`min`).
* **Hỗ trợ nhiều loại ràng buộc & dấu biến:** Cho phép cấu hình ràng buộc dấu của biến (`≥ 0`, `≤ 0`, `tự do`), tự động tách ràng buộc `=` thành hai ràng buộc `≤` và `≥` khi chuẩn hóa, và hỗ trợ nhập phân số (ví dụ: `1/2`) hoặc để trống (mặc định là `0`).
* **Trực quan hóa từng bước:** Hiển thị quá trình biến đổi bảng từ vựng (bao gồm hàng `Z'` sau chuẩn hóa) và phương pháp hai pha khi cần xử lý bài toán có `b < 0` hoặc ràng buộc `=`.
* **Ví dụ mẫu & thao tác nhanh:** Có sẵn danh sách ví dụ để nạp nhanh, nút giải bài toán và nút xóa dữ liệu.
* **Chạy hoàn toàn client-side:** Toàn bộ phép tính thực hiện ngay trên trình duyệt mà không cần máy chủ xử lý.

## Hướng dẫn sử dụng nhanh
1. Chọn **Số biến**, **Số ràng buộc**, **Loại bài toán** (`max` / `min`) hoặc chọn một bài toán từ **Nạp ví dụ**.
2. Nhập hệ số cho **Hàm mục tiêu**, **Ràng buộc**, và thiết lập **Ràng buộc dấu của biến**.
3. Chọn phương pháp giải rồi nhấn **Giải bài toán** để xem các bước biến đổi và nghiệm tối ưu.
