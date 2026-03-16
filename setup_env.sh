#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.11}"
VENV_DIR="${VENV_DIR:-venv}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Python 3.11 is required. Set PYTHON_BIN or install python3.11." >&2
    exit 1
fi

"$PYTHON_BIN" -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip
pip install -r requirements.txt

cat <<'EOF'
Environment ready.

Next steps:
1. source venv/bin/activate
2. python manage.py migrate
3. export GROQ_API_KEY=your_groq_api_key
4. export GROQ_MODEL=llama-3.1-8b-instant
5. python manage.py runserver
EOF
