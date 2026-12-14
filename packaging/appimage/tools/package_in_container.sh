#!/bin/bash
# Packaging step of build_appimage.sh, run as root inside an archlinux:latest container. Installs
# the libraries Eden links to plus the debloated Arch packages the official builds use (Mesa
# without LLVM, small Qt and ICU; pkgforge-dev/archlinux-pkgs-debloated), then packages the
# binaries built on the host with quick-sharun.
#
# Mounts: /work = the eden-appimage folder, /dist = the source tree's dist/, /hostlib = files
# copied from the host's /usr/lib (libcubeb, which is AUR-only).
# Environment: TARGET, LABEL, HOST_UID, HOST_GID.
set -e

pacman -Syu --noconfirm --needed \
	patchelf strace xorg-server-xvfb file binutils findutils wget curl fuse3 \
	boost-libs enet libusb liburing libva libvdpau openssl openssl-3 opus speexdsp \
	qt6-base qt6-5compat qt6-charts qt6-wayland quazip-qt6 xxhash
cp -a /hostlib/libcubeb.so* /usr/lib/
sh /work/dl/get-debloated-pkgs.sh --add-mesa icu-mini opus-mini qt6-base-mini

# Optional: our patched RADV (radv/libvulkan_radeon.so, built from the eden-debug Mesa branch,
# e.g. the NGG streamout overflow fix) replaces the debloated package's driver. Built without
# LLVM like that package, against the same Arch libraries.
if [ -f /work/radv/libvulkan_radeon.so ]; then
	echo "Replacing RADV $(pacman -Q vulkan-radeon-mini 2>/dev/null || pacman -Qs vulkan-radeon | head -1) with /work/radv ($(cat /work/radv/VERSION 2>/dev/null))"
	pacman -S --noconfirm --needed spirv-tools libdisplay-info libxshmfence
	install -m755 /work/radv/libvulkan_radeon.so "$(readlink -f /usr/lib/libvulkan_radeon.so)"
	if ldd /usr/lib/libvulkan_radeon.so | grep 'not found'; then
		echo "The patched RADV lacks libraries in the container"
		exit 1
	fi
fi

B=/work/build-$TARGET
if ldd "$B/bin/eden" "$B/bin/eden-cli" | grep 'not found'; then
	echo "The container lacks libraries the host build links to (host and container out of sync?)"
	exit 1
fi

W=/work/work-$TARGET
rm -rf "$W"; mkdir -p "$W" /work/out
cd "$W"
export APPDIR="$W/AppDir"
export ICON=/dist/dev.eden_emu.eden.svg
export DESKTOP=/dist/dev.eden_emu.eden.desktop
export OPTIMIZE_LAUNCH=1 DEPLOY_OPENGL=1 DEPLOY_VULKAN=1
export VERSION="$LABEL"
export OUTPATH=/work/out
export OUTNAME="Eden-Linux-$LABEL-$TARGET.AppImage"
export ADD_HOOKS="" # no self-updater (it would update to official builds)
sh /work/tools/quick-sharun.sh "$B/bin/eden" "$B/bin/eden-cli"
sh /work/tools/quick-sharun.sh --make-appimage
rm -f "$OUTPATH/$OUTNAME.zsync"
chown -R "$HOST_UID:$HOST_GID" "$W" /work/out
echo "AppImage: $OUTPATH/$OUTNAME"
