#!/bin/bash
# Builds an Eden AppImage locally, the way Eden's CI does (Eden-CI/Workflow: appimage.yml,
# .ci/build/configure.sh, .ci/package/linux.sh), from any Eden source tree.
#
# Usage: build_appimage.sh [source_dir] [target] [label]
#   source_dir  Eden source tree (default ~/claude/Eden-master, the working tree with our patches)
#   target      amd64 (x86-64-v3, like the official builds; default) or legacy (any x86-64 CPU)
#   label       goes into the file name (default: the source's short commit + "-mp4")
#   JOBS=N      build jobs (default 14)
#   PACKAGE=host  package with the host's libraries instead of the container (bundles the
#               system's full Mesa with LLVM: needs I_WANT_FAT_APPIMAGE=1, ~180 MB)
#
# Steps: configure a separate Release+LTO build (bundled SDL3, FFmpeg and sirit, no update
# checker) in build-<target>/, build eden and eden-cli, then package them with quick-sharun
# (tools/quick-sharun.sh, a copy of pkgforge-dev's script that the CI downloads; it fetches
# pinned releases of sharun and appimagetool) into out/. Packaging runs in an archlinux:latest
# Docker container with the debloated packages the official builds use
# (tools/package_in_container.sh, dl/get-debloated-pkgs.sh); the AppImage bundles its own glibc,
# so building on Arch does not limit which distros it runs on.
set -e
A=$(cd "$(dirname "$0")" && pwd)
SRC=$(cd "${1:-$HOME/claude/Eden-master}" && pwd)
TARGET=${2:-amd64}
LABEL=${3:-$(git -C "$SRC" rev-parse --short HEAD)-mp4}
case $TARGET in
amd64) MARCH="-march=x86-64-v3 -mtune=generic" ;;
legacy) MARCH="-march=x86-64 -mtune=generic" ;;
*) echo "unknown target $TARGET (amd64 or legacy)"; exit 1 ;;
esac
B=$A/build-$TARGET

echo "== configure $SRC -> $B ($TARGET)"
cmake -S "$SRC" -B "$B" -G Ninja \
	-DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_C_FLAGS="$MARCH" -DCMAKE_CXX_FLAGS="$MARCH" \
	-DENABLE_LTO=ON \
	-DBUILD_TESTING=OFF -DYUZU_TESTS=OFF \
	-DENABLE_QT_TRANSLATION=ON \
	-DENABLE_UPDATE_CHECKER=OFF \
	-DUSE_DISCORD_PRESENCE=OFF \
	-DYUZU_USE_BUNDLED_SIRIT=ON \
	-DYUZU_USE_BUNDLED_FFMPEG=ON \
	-DYUZU_USE_BUNDLED_SDL3=ON \
	-DYUZU_DISABLE_LLVM=ON \
	-DYUZU_ROOM_STANDALONE=OFF \
	-DCMAKE_INSTALL_PREFIX=/usr \
	-DCPM_SOURCE_CACHE="$HOME/claude/Eden/.cache/cpm"
[ "$CONFIGURE_ONLY" = 1 ] && exit 0

echo "== build"
nice -n 10 cmake --build "$B" -j"${JOBS:-14}"

echo "== package"
if [ "${PACKAGE:-container}" = container ]; then
	docker run --rm --device /dev/fuse --cap-add SYS_ADMIN \
		-v "$A:/work" -v "$SRC/dist:/dist:ro" -v /usr/lib:/hostlib:ro \
		-e TARGET="$TARGET" -e LABEL="$LABEL" -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
		archlinux:latest bash /work/tools/package_in_container.sh
	exit 0
fi
W=$A/work-$TARGET
rm -rf "$W"; mkdir -p "$W" "$A/out"
cd "$W"
export APPDIR="$W/AppDir"
export ICON="$SRC/dist/dev.eden_emu.eden.svg"
export DESKTOP="$SRC/dist/dev.eden_emu.eden.desktop"
export OPTIMIZE_LAUNCH=1 DEPLOY_OPENGL=1 DEPLOY_VULKAN=1
export VERSION="$LABEL"
export OUTPATH="$A/out"
export OUTNAME="Eden-Linux-$LABEL-$TARGET.AppImage"
export ADD_HOOKS="" # no self-updater (it would update to official builds)
sh "$A/tools/quick-sharun.sh" "$B/bin/eden" "$B/bin/eden-cli"
sh "$A/tools/quick-sharun.sh" --make-appimage
rm -f "$OUTPATH/$OUTNAME.zsync"
echo "AppImage: $OUTPATH/$OUTNAME"
