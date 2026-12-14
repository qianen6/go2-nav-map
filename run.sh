#!/usr/bin/env bash
# 用法：GO2_IP=<狗的IP> GO2_IFACE=<网卡> ./run.sh            启动点图导航网页 http://localhost:8790
#       GO2_IP=... ./run.sh avoid --goal 2 0                 命令行版：只规划不动（加 --execute 才真走）
# 可选：PYTHON=<装了 unitree_sdk2py 的 python>  CYCLONEDDS_HOME=<CycloneDDS 0.10.x 安装目录>
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
if [ -n "$CYCLONEDDS_HOME" ]; then export LD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
if [ "$1" = "avoid" ]; then shift; exec "$PY" -B "$HERE/go2_avoid.py" "$@"; fi
exec "$PY" -B "$HERE/nav_server.py" "$@"
