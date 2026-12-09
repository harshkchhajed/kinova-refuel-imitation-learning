#!/usr/bin/env bash
# Re-sync phase 2's copy of phase 1 to a phase 1 COMMIT (read-only on phase1/: git archive, then rsync).
# Usage: bash tools/resync_phase1.sh <commit>
# Kept phase-2 versions (not overwritten): run.sh, .gitignore. Phase 1 docs go to phase1_docs/. out/ is not copied:
# rebuild the scene in phase2 afterwards (build_scene.py). Prints the files that changed.
set -e
C=$1; [ -n "$C" ] || { echo "usage: $0 <phase1 commit>"; exit 1; }
cd "$(dirname "$0")/.."
P1=${PHASE1_REPO:?set PHASE1_REPO to a git checkout of phase1}
S=$(mktemp -d /tmp/kp2_resync_XXXX)
git -C $P1 archive "$C" -o $S/p1.tar
mkdir $S/p1; tar -xf $S/p1.tar -C $S/p1
rsync -a --itemize-changes --checksum --exclude out/ --exclude README.md --exclude 'REVIEW_*.md' --exclude run.sh \
  --exclude .gitignore $S/p1/ ./ | grep -v '^\.d' || true
mkdir -p phase1_docs; rsync -a $S/p1/README.md phase1_docs/README.md
for f in $S/p1/REVIEW_*.md; do [ -e "$f" ] && rsync -a "$f" phase1_docs/; done
echo "$(git -C $P1 rev-parse "$C") phase1 commit re-synced $(date +%F' '%T) (git archive | rsync, out/ excluded; scene rebuilt in phase2/out)" > PHASE1_BASE.txt
rm -rf $S
cat PHASE1_BASE.txt
