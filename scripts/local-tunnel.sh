#!/bin/sh
# 把 Colab 上的 Qwen 服务（实例内 127.0.0.1:8081）转发到本机 8081。
# 用法：./colab-qwen-tunnel.sh [本地端口]
set -eu
PORT="${1:-8081}"
SESSION="${COLAB_SESSION:-a100-qwen-test}"
export PATH="$HOME/.local/bin:$PATH"

if curl -s -m 3 -o /dev/null "http://127.0.0.1:$PORT/v1/models"; then
  echo "本机 $PORT 已经在转发，直接可用。"
  exit 0
fi

echo "建立到 $SESSION 的转发：127.0.0.1:$PORT -> 远端 127.0.0.1:8081"
exec ssh -N -L "$PORT:127.0.0.1:8081" \
  -o "ProxyCommand=colab ssh --proxy-mode -s $SESSION" \
  -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
  root@colab-runtime
