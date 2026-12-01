#!/usr/bin/env bash
# Importing a folder of notes, and re-importing it after edits.
#
#     examples/import_folder.sh [NOTES_DIR]
#
# Works on a copy of NOTES_DIR (default: examples/notes) in a temporary
# directory, with its own database. No model needed: nothing is processed.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
notecast() { ${NOTECAST:-command notecast} "$@"; }

work=$(mktemp -d)
cp -R "${1:-$here/notes}" "$work/notes"
export NOTECAST_DB="$work/notecast.db"

# Look first: titles come from the first '# Heading', else the file name
# (index.md / README.md take their folder's name).
notecast add-batch "$work/notes" --dry-run -x README.md

notecast add-batch "$work/notes" -x README.md

# Re-importing is safe: unchanged files are skipped...
notecast add-batch "$work/notes" -x README.md

# ...and a changed file updates its note and queues it for processing again.
echo "Add a strides drill on easy days." >> "$work/notes/personal/running-plan.md"
notecast add-batch "$work/notes" -x README.md

notecast status
