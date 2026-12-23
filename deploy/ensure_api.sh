#!/usr/bin/env bash
# Bật API nếu chưa chạy (ví dụ sau khi Stop/Start máy Vast) rồi chờ tới khi sẵn sàng.
up() { curl -fs -m 5 http://127.0.0.1:17080/health >/dev/null; }
up && { echo "API dang chay."; exit 0; }
echo "Dang bat API, cho khoang 1 phut..."
bash /workspace/open_vocab_construction_safety/deploy/run_api.sh
for _ in $(seq 60); do up && { echo "API da san sang."; exit 0; }; sleep 2; done
echo "API chua len. Xem log: /workspace/open_vocab_construction_safety/api_moi/api.log"; exit 1
