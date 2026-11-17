#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$HOME/Documents/Alfa_projects/AdvancedRAG"

for repo in "$BASE_DIR"/arag-*/; do
  name=$(basename "$repo")
  echo "===== Indexing: $name ====="
  code-grapher index --project "$repo"
  echo ""
done

echo "Done. Indexed $(ls -d "$BASE_DIR"/arag-*/ | wc -l) repositories."
