#!/bin/bash
# mktree.sh NAME [PATCH...]: worktree of main 97dfd07879 + precompiled artifacts + patches
set -e
N=$1; shift
REPO=$F/vllm; T=$F/wt/$N
mkdir -p $F/wt
[ -d $T ] && git -C $REPO worktree remove --force $T
git -C $REPO worktree add --detach $T 97dfd0787930b4ec17f7fa0ad745f346e13da174 >/dev/null 2>&1
(cd $REPO && git ls-files --others --ignored --exclude-standard vllm/ | grep -v -E "__pycache__|egg-info" > /tmp/art_$N.txt)
rsync -a --files-from=/tmp/art_$N.txt $REPO/ $T/
for p in "$@"; do git -C $T apply --whitespace=nowarn $p; echo "applied $p"; done
echo "tree $N ready: $(git -C $T status --short | wc -l) changed files"
