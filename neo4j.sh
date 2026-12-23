#!/usr/bin/env bash
# Bật hoặc tắt Neo4j trên máy này: ./neo4j.sh start | stop
# Dữ liệu nằm trong volume graphrag_neo4j, tắt đi vẫn còn. Giao diện web: http://localhost:7474
set -euo pipefail
cd "$(dirname "$0")"
name=graphrag-neo4j
engine=$(command -v podman || command -v docker) || { echo "Cần cài Docker hoặc Podman" >&2; exit 1; }
case "${1:-}" in
  start)
    if "$engine" container inspect "$name" >/dev/null 2>&1; then
      "$engine" start "$name"
    else
      password=$(sed -n 's/^NEO4J_PASSWORD=//p' .env)
      [ "${#password}" -ge 8 ] || { echo "NEO4J_PASSWORD trong .env phải có ít nhất 8 ký tự" >&2; exit 1; }
      NEO4J_AUTH="neo4j/$password" "$engine" run -d --name "$name" --stop-timeout 60 \
        -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 -v graphrag_neo4j:/data -e NEO4J_AUTH \
        -e NEO4J_server_memory_heap_max__size=1G -e NEO4J_server_memory_pagecache_size=256M \
        docker.io/library/neo4j:5-community
    fi
    echo "Neo4j cần khoảng 10-20 giây để sẵn sàng." ;;
  stop) "$engine" stop "$name" ;;
  *) echo "Cách dùng: ./neo4j.sh start | stop" >&2; exit 2 ;;
esac
