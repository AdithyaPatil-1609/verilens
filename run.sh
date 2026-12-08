#!/usr/bin/env bash
set -e
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
[ -f .env ] || { cp .env.example .env; echo "Created .env - put your keys in it, then run again."; exit 1; }
python smoke_test.py
exec uvicorn app.main:app --reload --port 8000
