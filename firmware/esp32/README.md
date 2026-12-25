# ESP32 Firmware & Wokwi Simulation Guide

Tệp `lotus_sorter_esp32.ino` là firmware khung tương thích Arduino/ESP32 và mô phỏng [Wokwi](https://wokwi.com/) cho hệ thống **Lotus AI Studio**.

## Ánh xạ chân gợi ý
| Chân ESP32 | Chức năng | Ghi chú |
|---|---|---|
| GPIO 34 | Cảm biến quang (Optical Sensor) | Ngõ vào phát hiện hạt sen |
| GPIO 32 | Encoder xung A | Đếm quãng đường băng tải (`PULSES_PER_CM = 12.0`) |
| GPIO 33 | Nút dừng khẩn cấp E-STOP | Active LOW (bắt buộc kèm ngắt nguồn phần cứng độc lập) |
| GPIO 25 | Servo / Van Tray A (`immature` — Hạt tươi) | Thay bằng PWM `ESP32Servo` khi lắp cơ cấu thật |
| GPIO 26 | Servo / Van Tray B (`mature` — Hạt già) | |
| GPIO 27 | Servo / Van Tray C (`overripe` — Hạt đen) | |
| GPIO 14 | Servo / Van Tray R (`recheck` — Kiểm tra lại) | |

## Giao thức JSON-line (Serial 115200 baud)
- Lệnh kích hoạt: `{"type":"actuate","track_id":12,"tray":"mature","sync_mode":"encoder","delay_ms":1550.0,"target_encoder_cm":120.5}`
- Lệnh E-STOP: `{"type":"estop","active":true}`
- Telemetry (5 Hz): `{"encoder_cm":80.5,"sensor":false,"estop":false}`
