#!/usr/bin/env bash
# Upload flam to the Hugging Face Space. Needs: hf CLI, logged in (`hf auth login`).
# Never uploads secrets/, your data, the database or the venv.
set -euo pipefail
SPACE="${SPACE:-nipunkumar01/flam}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$(mktemp -d)"
LIST="$(mktemp)"
trap 'rm -rf "$STAGE" "$LIST"' EXIT

# Allow-list: only files git tracks or would track. Anything .gitignore'd (secrets, data,
# database, logs, receipts, build-plan, venv) can never be uploaded, even if added later.
git -C "$ROOT" ls-files -co --exclude-standard \
  | grep -v -E '^(space/|tests/|README\.md$|readme\.md$)' > "$LIST"
rsync -a --files-from="$LIST" "$ROOT/" "$STAGE/"
cp "$ROOT/space/app.py" "$ROOT/space/packages.txt" "$ROOT/space/README.md" "$STAGE/"
printf '\ngradio>=4.44.1  # older versions could serve local files\nspaces\n' >> "$STAGE/requirements.txt"

hf upload "$SPACE" "$STAGE" . --repo-type=space --commit-message "Deploy flam"
