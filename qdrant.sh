#!/usr/bin/env bash
# Bật hoặc tắt Qdrant trên máy này: ./qdrant.sh start | stop
# Dữ liệu nằm trong volume graphrag_qdrant, tắt đi vẫn còn. Giao diện web: http://localhost:6333/dashboard
# Trong .env cần có QDRANT_URL=http://localhost:6333
set -euo pipefail
name=graphrag-qdrant
command -v docker >/dev/null || { echo "Cần cài Docker" >&2; exit 1; }
case "${1:-}" in
  start)
    if docker container inspect "$name" >/dev/null 2>&1; then
      docker start "$name"
    else
      docker run -d --name "$name" --stop-timeout 60 \
        -p 127.0.0.1:6333:6333 -v graphrag_qdrant:/qdrant/storage \
        docker.io/qdrant/qdrant:v1.21.0
    fi
    echo "Qdrant cần vài giây để sẵn sàng." ;;
  stop) docker stop "$name" ;;
  *) echo "Cách dùng: ./qdrant.sh start | stop" >&2; exit 2 ;;
esac
