#!/usr/bin/env bash
# Pairwise + full-stack trial merges of the open PRs, read-only (git merge-tree, no checkout, nothing pushed).
#   bash audit/trial_merge_prs.sh <perception-checkout> <digital-twin-checkout>
# Prints "#a+#b clean" or the conflicting paths for every pair, then the full stack in PR-number order.
set -u
PERC="${1:-.}"; TWIN="${2:-../engr7001-digital-twin}"

pairs() {  # repo base pr...
  local repo="$1" base="$2"; shift 2
  git -C "$repo" fetch -q origin "+refs/pull/*/head:refs/remotes/pr/*" "$base" || return 1
  echo "== $(basename "$(git -C "$repo" rev-parse --show-toplevel)") base $base @ $(git -C "$repo" rev-parse --short "origin/$base")"
  for a in "$@"; do for b in "$@"; do
    [ "$a" -lt "$b" ] || continue
    if out=$(git -C "$repo" merge-tree --write-tree --name-only --merge-base="origin/$base" "pr/$a" "pr/$b" 2>&1); then
      echo "  #$a+#$b clean"
    else
      echo "  #$a+#$b CONFLICT: $(echo "$out" | sed -n '2,/^$/p' | tr '\n' ' ')"
    fi
  done; done
  # full stack: merge each PR onto the previous result (temporary unreferenced commits, nothing is checked out)
  local cur ok=1 out tree
  cur=$(git -C "$repo" rev-parse "origin/$base")
  for n in "$@"; do
    if ! out=$(git -C "$repo" merge-tree --write-tree --name-only "$cur" "pr/$n" 2>&1); then
      echo "  full stack: conflict adding #$n: $(echo "$out" | sed -n '2,/^$/p' | tr '\n' ' ')"; ok=0; continue
    fi
    tree=$(echo "$out" | head -1)
    cur=$(git -C "$repo" commit-tree "$tree" -p "$cur" -p "pr/$n" -m "trial #$n")
  done
  [ $ok = 1 ] && echo "  full stack ($*): clean" || echo "  full stack: the other PRs stack cleanly"
}

pairs "$PERC" v4-gpu-twin-v6 3 4 5
pairs "$TWIN" main 1 2 3 4 5 6
