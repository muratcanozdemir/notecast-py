#!/usr/bin/env bash
# A cron job: pick up new and edited notes, then let `scan` decide which
# pipeline stages are due.
#
#     # crontab -e
#     0 3 * * *  NOTECAST_DB=$HOME/.notecast.db /path/to/nightly_scan.sh $HOME/notes >> $HOME/notecast.log 2>&1
#
# If Ollama is down, scan exits non-zero and leaves notes queued; the next
# run continues where this one stopped.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
notecast() { ${NOTECAST:-command notecast} "$@"; }
notes=${1:-$here/notes}

if [ -z "${NOTECAST_DB:-}" ]; then
    export NOTECAST_DB="$(mktemp -d)/notecast.db"
fi
[ -n "${OLLAMA_URL:-}" ] && notecast config set ollama_url "$OLLAMA_URL"

echo "== $(date -u +%FT%TZ) nightly scan of $notes"
notecast add-batch "$notes" -x README.md -x '.obsidian/*' -x '**/.obsidian/*'
notecast retry-failed            # give last night's failures another go

if ! notecast scan; then
    echo "scan stopped early; queued notes will be picked up next run" >&2
    exit 1
fi
notecast status
