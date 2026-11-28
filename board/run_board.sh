#!/bin/bash
set -e
cd "$(dirname "$0")"
for f in /etc/profile.d/pynq_venv.sh /etc/profile.d/xrt_setup.sh; do
  if [ -f "$f" ]; then . "$f"; fi
done
python3 run_board.py "$@"
