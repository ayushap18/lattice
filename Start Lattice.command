#!/bin/zsh
set -eu
cd "${0:A:h}"
if [[ -x .venv/bin/python ]]; then
  exec .venv/bin/python server.py --open
fi
exec python3 server.py --open
