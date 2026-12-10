#!/usr/bin/env bash
# Usage: ./scripts/week1_commit.sh <step>     (run from repo root)
# Each step = one reviewable commit on its own feature branch, merged into
# develop. Run ONE step per working day as you actually do the work.
set -euo pipefail

step="${1:-}"
[ -z "$step" ] && { echo "usage: $0 <1-5>"; exit 1; }

git rev-parse --git-dir >/dev/null 2>&1 || { echo "not a git repo - run 'git init' first"; exit 1; }
git show-ref --verify --quiet refs/heads/develop || { git checkout -B main; git commit --allow-empty -m "chore(repo): initialise repository"; git checkout -b develop; }
git checkout develop

commit_on_branch () {  # branch, message, paths...
  local br="$1" msg="$2"; shift 2
  git checkout -b "$br" develop
  git add "$@"
  git commit -m "$msg"
  git checkout develop
  git merge --no-ff "$br" -m "Merge $br into develop"
}

case "$step" in
  1) commit_on_branch docs/repo-setup "build(repo): scaffold project, gitignore and packaging" \
       pyproject.toml .gitignore README.md data/.gitkeep kernels/.gitkeep ;;
  2) commit_on_branch docs/branching-rules "docs(repo): define branch and commit rules separating Python from kernels" \
       docs/BRANCHING.md ;;
  3) commit_on_branch feat/py-mmap-fasta-reader "feat(io): add memory-mapped chunked FASTA/FASTQ readers" \
       src/genalign/__init__.py src/genalign/io.py tests/test_io.py \
       scripts/gen_synthetic_fasta.py ;;
  4) commit_on_branch feat/py-smith-waterman-baseline "feat(sw): add pure-Python Smith-Waterman accuracy baseline" \
       src/genalign/smith_waterman.py tests/test_smith_waterman.py scripts/demo.py ;;
  5) git checkout develop && git tag -a v0.1.0-week1 -m "Week 1 complete" && echo "tagged v0.1.0-week1" ;;
  *) echo "unknown step $step"; exit 1 ;;
esac
git push -u origin develop --follow-tags || echo "push failed - check 'git remote -v'"
