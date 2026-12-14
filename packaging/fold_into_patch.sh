#!/bin/bash
# Folds the working tree's changes that aren't in the master patch chain yet into one patch of the
# chain, then rewrites that patch and the ones after it, and checks the chain still reproduces
# ~/claude/Eden-master's working tree exactly.
# Usage: fold_into_patch.sh <patch-name-without-.patch>   (e.g. eden-bcn-cache-master)
set -e
# The trees the chain changes (compared with the working tree).
DIRS="src externals tools CMakeLists.txt cpmfile.json CMakeModules .patch"
TARGET=$1
P=~/claude/eden-patches; E=~/claude/Eden-master; W=$E/wt_fold
CHAIN="eden-astc-decoder-master eden-mp4-sparse-fixes-with-residency-master eden-audio-paced-render-master eden-sparse-residency-log-master eden-audio-diag-master eden-descriptor-diag-master eden-descriptor-clamp-master eden-tex-garbage-diag-master eden-astc-partial-refresh-master eden-bcn-cache-master eden-write-tracking-pages-master eden-gpu-range-lookup-master eden-frame-diag-master eden-depth-feedback-snapshot-master eden-threaded-unswizzle-master eden-dynarmic-touched-locs-master eden-blit-gpu-data-master eden-same-layout-rt-master eden-bcn-per-game-dirs-master eden-tfb-buffer-clamp-master eden-rescale-push-constant-master eden-gpu-page-table-order-master eden-bcn-convert-master eden-stall-watchdog-master eden-depth-snapshot-cache-rule-master eden-frame-log-master eden-gc-pr4684-master eden-fs-read-unthrottle-master eden-sparse-bind-gpu-order-master eden-bcn-xxh3-master eden-gpu-timing-master eden-bcn-exact-match-master eden-review-fixes-master eden-blit-same-layout-master eden-export-reachable-levels-master eden-bcn-reachable-levels-master eden-sparse-recycle-master eden-gpu-unswizzle-2d-master eden-orb-capture-diag-master eden-audio-stall-fix-master eden-validation-fixes-master eden-texel-write-tracking-master eden-vic-gpu-master eden-vic-vulkan-decode-master eden-present-backpressure-master eden-descriptor-ring-master eden-vic-resource-lifetime-master eden-read-feedback-master eden-thread-cpu-diag-master eden-per-level-storage-master eden-service-shutdown-deadlock-master eden-deferred-creation-upload-master eden-fs-read-no-mmap-master eden-bcn-staging-ring-master eden-readback-apart-master eden-bcn-source-prefetch-master eden-texture-array-limits-master eden-table-diag-master eden-descriptor-table-pages-master eden-image-read-state-master eden-gpu-table-diag-master eden-gpu-table-model-master eden-gpu-table-vulkan-master eden-gpu-table-shaders-master eden-rescale-point-line-master eden-surface-copy-reduction-master eden-gpu-work-reduction-master eden-surface-model-master eden-storage-on-demand-master eden-surface-model-exact-master eden-msaa-diag-master eden-defaults-on-master eden-review-fixes-1126-master eden-feedback-loop-layout-master eden-pipeline-stall-diag-master eden-amd-tsc-clock-master eden-jit-warmup-master eden-dynarmic-compile-speed-master eden-assert-inline-master eden-shader-capture-diag-master eden-shader-decode-table-master eden-shader-ssa-speed-master eden-feedback-classify-diag-master eden-snapshot-size-diag-master eden-shadow-translate-diag-master eden-async-translation-master eden-gpu-unswizzle-bcn-master eden-upload-staging-reserve-master eden-part-descriptor-sets-master eden-part-layouts-master eden-library-keys-master eden-pipeline-libraries-master eden-lookahead-diag-master eden-descriptor-reuse-fix-master eden-descriptor-array-limits-master eden-feedback-loop-static-master"
echo " $CHAIN " | grep -q " $TARGET " || { echo "unknown patch $TARGET"; exit 1; }
apply() { patch -p1 --no-backup-if-mismatch --fuzz=3 -s < "$1"; find . -name '*.rej' -o -name '*.orig' | xargs -r rm; }
commit() { git add -A >/dev/null; git -c user.name=x -c user.email=x commit -q --no-gpg-sign --allow-empty -m "$1"; }

cd $E; git worktree remove --force $W 2>/dev/null || true; git worktree add -q --detach $W HEAD
# 1. The new changes: working tree minus the whole chain.
cd $W
for p in $CHAIN; do apply $P/$p.patch; done
NEW=$(mktemp); for d in $DIRS; do (cd $E && git diff --no-index ./wt_fold/$d ./$d || true) | sed "s#a/wt_fold/$d#a/$d#"; done > $NEW
[ -s $NEW ] || { echo "nothing new to fold"; cd $E; git worktree remove --force $W; exit 0; }
git -C $W checkout -q -- . ; git -C $W clean -qfd
# 2. Replay the chain, adding the new changes right after the target patch.
for p in $CHAIN; do
  apply $P/$p.patch
  [ "$p" = "$TARGET" ] && apply $NEW
  commit "$p"
done
cd $E
for d in $DIRS; do if ! git diff --no-index --quiet $W/$d ./$d; then echo "MISMATCH after folding ($d)"; git diff --no-index --stat $W/$d ./$d | tail -3; exit 1; fi; done
# 3. Rewrite every patch from the commits.
cd $W
for c in $(git rev-list --reverse HEAD~$(echo $CHAIN | wc -w)..HEAD); do git diff $c~1 $c > $P/$(git log -1 --format=%s $c).patch; done
cd $E; git worktree remove --force $W; rm -f $NEW
echo "folded into $TARGET; chain == working tree"
