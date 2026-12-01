#!/usr/bin/env bash
# From an empty database to a theme graph, one stage at a time.
#
#     OLLAMA_URL=http://localhost:11434 examples/quickstart.sh
#
# Uses $NOTECAST_DB if set, else a fresh database in a temporary directory,
# so it never touches your own notes. Needs the two models pulled:
#     ollama pull llama3.2:3b && ollama pull nomic-embed-text
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
notecast() { ${NOTECAST:-command notecast} "$@"; }

if [ -z "${NOTECAST_DB:-}" ]; then
    export NOTECAST_DB="$(mktemp -d)/notecast.db"
fi
echo "database: $NOTECAST_DB"

notecast config set ollama_url "${OLLAMA_URL:-http://localhost:11434}"
# the sample set is small; split a theme once it holds three notes
notecast config set split_threshold 3

# Classification only assigns notes to themes that exist: start with anchors.
notecast theme add Tech --base --desc "software, infrastructure, tools"
notecast theme add Work --base --desc "planning, process, operations"
notecast theme add Personal --base --desc "hobbies, health, home"

notecast add-batch "$here/notes" -x README.md

notecast scan --stage process -v     # summary + keywords + embedding per note
notecast scan --stage classify -v    # each note into 1-3 themes
notecast scan --stage organize -v    # split themes with >= split_threshold notes
notecast scan --stage consolidate -v # co-occurrence edges, prune empty themes

notecast status
notecast theme list
notecast search kubernetes --similar

if command -v dot >/dev/null; then
    notecast graph -o "$(dirname "$NOTECAST_DB")/themes"
fi
