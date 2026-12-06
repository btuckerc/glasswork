#!/bin/bash
# Publish the current HEAD tree to a public GitHub remote as a single commit on top of
# the remote's main branch (or a root commit if the remote is empty), never exposing
# private history and never force-pushing.
#   scripts/publish-github.sh [remote-url] "message"
set -euo pipefail

DEFAULT_REMOTE="https://github.com/btuckerc/glasswork.git"
case $# in
  1) REMOTE="$DEFAULT_REMOTE"; MESSAGE="$1" ;;
  2) REMOTE="$1"; MESSAGE="$2" ;;
  *) echo "usage: $0 [remote-url] \"message\"" >&2; exit 64 ;;
esac

if [ -z "$MESSAGE" ]; then
  echo "error: commit message must not be empty" >&2
  exit 64
fi

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"

if [ -n "$(git status --porcelain)" ]; then
  echo "error: working tree is dirty; commit or clean before publishing" >&2
  exit 1
fi

set +e
MATCHES=$(git grep -I -E '[A-Za-z0-9._%+-]+@(gmail|icloud|me)\.com' HEAD)
GREP_RC=$?
set -e
if [ "$GREP_RC" -eq 0 ]; then
  echo "error: personal email address found in HEAD tree:" >&2
  printf '%s\n' "$MATCHES" >&2
  exit 1
elif [ "$GREP_RC" -ne 1 ]; then
  echo "error: git grep failed (exit $GREP_RC)" >&2
  exit "$GREP_RC"
fi

TREE=$(git rev-parse 'HEAD^{tree}')
REMOTE_HEAD=$(git ls-remote --heads "$REMOTE" refs/heads/main | awk '$2 == "refs/heads/main" {print $1}')

if [ -n "$REMOTE_HEAD" ]; then
  git fetch --no-tags "$REMOTE" refs/heads/main
  COMMIT=$(git commit-tree "$TREE" -p "$REMOTE_HEAD" -m "$MESSAGE")
else
  COMMIT=$(git commit-tree "$TREE" -m "$MESSAGE")
fi

git push "$REMOTE" "$COMMIT:refs/heads/main"
echo "Published $COMMIT to $REMOTE (main)"
