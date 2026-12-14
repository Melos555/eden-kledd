#!/bin/bash
# Rebuilds the Windows Eden from ~/claude/Eden-master's current tree on the win10 VM (MSYS2 UCRT64,
# clang + lld, Eden's static Qt) and zips it here. The VM must be running with sshd up.
# Usage: build_windows.sh [jobs]   (default 4; the VM has 6 vCPUs / 8 GB)
set -eo pipefail
JOBS=${1:-4}
VM=vasishath@192.168.122.2; KEY=~/.ssh/eden_winvm
E=~/claude/Eden-master; OUT=~/claude/eden-windows
ssh_() { ssh -i $KEY -o BatchMode=yes -o LogLevel=ERROR $VM "$@" 2>&1 | grep --line-buffered -v -e post-quantum -e 'store now' -e 'may need to be upgraded'; }
msys() { ssh_ 'set MSYSTEM=UCRT64&& set CHERE_INVOKING=1&& E:\msys64\usr\bin\bash.exe -l -s'; }

# 1. Ship the tree, and the list of files whose content changed since the last successful build.
# The VM's clock doesn't match the host's (it was 5.5 hours ahead), so the shipped mtimes can't be
# trusted to make ninja rebuild what changed: the VM touches exactly the changed files instead.
# Without a previous manifest (first run, or after a failed build) every file is touched.
cd $E
MANIFEST=$OUT/sent_manifest.txt
NEW_MANIFEST=$(mktemp); CHANGED=$(mktemp)
git ls-files -co --exclude-standard -z | grep -zv '^build/' | xargs -0 sha1sum > $NEW_MANIFEST
if [ -f $MANIFEST ]; then
    # Files new or different since the last build (second column onward is the path).
    comm -13 <(sort $MANIFEST) <(sort $NEW_MANIFEST) | cut -c43- > $CHANGED
else
    echo ALL > $CHANGED
fi
echo "files to rebuild from: $( [ "$(cat $CHANGED)" = ALL ] && echo all || wc -l < $CHANGED)"
TGZ=$(mktemp --suffix=.tgz)
git ls-files -co --exclude-standard -z | grep -zv '^build/' | tar --null -T - -czf $TGZ
scp -q -i $KEY -o LogLevel=ERROR $TGZ $VM:E:/eden-src.tgz
scp -q -i $KEY -o LogLevel=ERROR $CHANGED $VM:E:/eden-changed.txt
rm -f $TGZ $CHANGED
REV=$(git rev-parse --short=10 HEAD)

# 2. Build. A gpg-agent left running keeps the ssh session open, hence the kill.
msys <<EOF
trap 'gpgconf --kill all 2>/dev/null' EXIT
cd /e/eden && tar xzf /e/eden-src.tgz
# Outputs the VM's clock dated in its future (the clock has jumped back before) would look newer
# than the sources touched below, hiding them from ninja: date them a minute ago instead.
find build -newermt "\$(date '+%F %T')" -exec touch -d '1 minute ago' {} +
if [ "\$(cat /e/eden-changed.txt)" = ALL ]; then
    find . -path ./build -prune -o -type f -exec touch {} +
else
    tr '\n' '\0' < /e/eden-changed.txt | xargs -0 -r touch
fi
cd build
ninja -j$JOBS > /e/build.log 2>&1 && echo BUILD_OK || { grep -E "error:|FAILED" /e/build.log | head -20; exit 1; }
EOF
# Only a successful build moves the manifest on (a failed one must touch the same files again).
mv $NEW_MANIFEST $MANIFEST

# 3. Fetch and zip.
D=$OUT/Eden-mp4; mkdir -p $D
for f in eden.exe eden-cli.exe; do scp -q -i $KEY -o LogLevel=ERROR $VM:E:/eden/build/bin/$f $D/; done
sed -i "1s/built [0-9-]*/built $(date +%F)/" $D/README.txt
cd $OUT; Z=Eden-Windows-$REV-mp4-$(date +%Y%m%d)-amd64.zip
rm -f "$Z"; zip -qr9 "$Z" Eden-mp4; ls -lh "$OUT/$Z"
