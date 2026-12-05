#!/usr/bin/env bash
# Commit the weights written by the Docker training run and push them to GitHub.
#
#   bash scripts/push_models.sh "Add cloud-trained weights"
#
# Prerequisites: git-lfs installed, origin reachable over SSH (run
# scripts/cloud_setup.sh once), and the working tree otherwise clean enough to
# rebase. The script never force-pushes.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MESSAGE="${1:-Add trained model weights}"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"

if [[ "$BRANCH" == "HEAD" ]]; then
    echo "error: detached HEAD; check out a branch first" >&2
    exit 1
fi

if ! command -v git-lfs >/dev/null 2>&1; then
    echo "error: git-lfs is not installed (run scripts/cloud_setup.sh)" >&2
    exit 1
fi

git lfs install --local >/dev/null

# Guard against a model file over GitHub's 100 MB hard limit that is not in LFS.
while IFS= read -r -d '' file; do
    size="$(stat -c '%s' "$file")"
    if (( size > 100000000 )) && ! git check-attr filter -- "$file" | grep -q 'filter: lfs'; then
        echo "error: $file is $((size / 1000000)) MB and not tracked by Git LFS" >&2
        exit 1
    fi
done < <(find models -type f \( -name '*.keras' -o -name '*.pt' -o -name '*.onnx' \) -print0 2>/dev/null)

git add .gitattributes models

if git diff --cached --quiet; then
    echo "No model changes to commit."
    exit 0
fi

git status --short
git commit -m "$MESSAGE"

if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
    git pull --rebase --autostash origin "$BRANCH"
fi

git push origin "$BRANCH"
git lfs ls-files

echo
echo "Pushed $BRANCH. Verify the weights on GitHub (stored via Git LFS)."
