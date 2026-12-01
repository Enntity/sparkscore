#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Move the engine pin in install/glitter-source.json to another Glitter commit.
#
#   install/repin.sh COMMIT [REPOSITORY] [BRANCH]
#
# REPOSITORY defaults to https://github.com/Enntity/glitter.git and BRANCH to main.
# The script fetches the commit, records its tree, checks that the commit is on
# BRANCH and carries the SparkScore Sparkle + native HTTP server, and prints what
# to rebuild and rerun.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
commit=${1:?usage: install/repin.sh COMMIT [REPOSITORY] [BRANCH]}
repo=${2:-https://github.com/Enntity/glitter.git}
branch=${3:-main}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git init -q "$work"
GIT_LFS_SKIP_SMUDGE=1 git -C "$work" fetch -q --filter=blob:none "$repo" "+refs/heads/$branch:refs/pin/branch" "$commit"
full=$(git -C "$work" rev-parse --verify "$commit^{commit}")
tree=$(git -C "$work" rev-parse "$full^{tree}")
git -C "$work" merge-base --is-ancestor "$full" refs/pin/branch || { echo "$full is not on $repo $branch" >&2; exit 1; }
for path in sparkles/sparkscore/sparkscore.cpp sparkles/sparkscore/server.cpp tools/pack_sparkscore.py; do
  git -C "$work" cat-file -e "$full:$path" 2>/dev/null || { echo "$full has no $path: not a SparkScore-capable Glitter" >&2; exit 1; }
done
python3 - "$here/glitter-source.json" "$repo" "$branch" "$full" "$tree" <<'EOF'
import json, sys
path, repo, branch, commit, tree = sys.argv[1:]
m = json.load(open(path))
m.update(repository=repo, branch=branch, commit=commit, tree=tree)
open(path, "w").write(json.dumps(m, indent=2) + "\n")
EOF
echo "pinned $repo $branch at $full (tree $tree)"
echo "next: commit install/glitter-source.json, ./start.sh build, ./start.sh serve, then docs/REPRODUCE.md's quick check"
