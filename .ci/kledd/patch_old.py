#!/usr/bin/env python3
"""Apply Kledd's Android fixes to an extracted official Eden source tree.

Usage: patch_old.py <eden source root>
Each patch is reported as APPLIED / ALREADY / SKIPPED (pattern not found), so the build log
shows exactly which fixes made it into the old code. Only the storage format fix is required;
the rest are best-effort.
"""
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
results = []


def report(name, status):
    results.append((name, status))
    print(f"[kledd-patch] {name}: {status}")


def patch(name, rel, old, new, required=False):
    p = root / rel
    if not p.exists():
        report(name, f"SKIPPED (no file {rel})")
        if required:
            sys.exit(f"required patch {name} failed")
        return False
    s = p.read_text()
    if new in s:
        report(name, "ALREADY")
        return True
    if s.count(old) != 1:
        report(name, f"SKIPPED (pattern found {s.count(old)}x in {rel})")
        if required:
            sys.exit(f"required patch {name} failed")
        return False
    p.write_text(s.replace(old, new))
    report(name, "APPLIED")
    return True


def ensure_include(rel, inc, after_regex=r'#include <[a-z_]+>\n'):
    p = root / rel
    s = p.read_text()
    if inc in s:
        return
    m = re.search(after_regex, s)
    if m:
        s = s[: m.end()] + inc + "\n" + s[m.end():]
    else:
        s = inc + "\n" + s
    p.write_text(s)


# 1. Storage format fix (required): ABGR8 -> byte-identical RGBA8 twin
dev = "src/video_core/vulkan_common/vulkan_device.cpp"
ok = patch(
    "storage-fix: GetSupportedFormat twin",
    dev,
    """    if (IsFormatSupported(wanted_format, wanted_usage, format_type)) {
        return wanted_format;
    }
""",
    """    if (IsFormatSupported(wanted_format, wanted_usage, format_type)) {
        return wanted_format;
    }
    // [Kledd storage format fix] A8B8G8R8_*_PACK32 and R8G8B8A8_* store identical bytes on
    // little-endian hosts. PowerVR supports storage on R8G8B8A8 but not on A8B8G8R8.
    {
        VkFormat kledd_twin = VK_FORMAT_UNDEFINED;
        switch (wanted_format) {
        case VK_FORMAT_A8B8G8R8_UNORM_PACK32: kledd_twin = VK_FORMAT_R8G8B8A8_UNORM; break;
        case VK_FORMAT_A8B8G8R8_SNORM_PACK32: kledd_twin = VK_FORMAT_R8G8B8A8_SNORM; break;
        case VK_FORMAT_A8B8G8R8_UINT_PACK32: kledd_twin = VK_FORMAT_R8G8B8A8_UINT; break;
        case VK_FORMAT_A8B8G8R8_SINT_PACK32: kledd_twin = VK_FORMAT_R8G8B8A8_SINT; break;
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32: kledd_twin = VK_FORMAT_R8G8B8A8_SRGB; break;
        default: break;
        }
        if (kledd_twin != VK_FORMAT_UNDEFINED &&
            IsFormatSupported(kledd_twin, wanted_usage, format_type)) {
            static std::atomic<int> kledd_logged{0};
            if (kledd_logged.fetch_add(1) < 8) {
                LOG_INFO(Render_Vulkan, "[Kledd] Format {} -> byte-identical twin {} (usage {})",
                         static_cast<u32>(wanted_format), static_cast<u32>(kledd_twin),
                         static_cast<u32>(wanted_usage));
            }
            return kledd_twin;
        }
    }
""",
    required=True,
)
if ok:
    ensure_include(dev, "#include <atomic>")

m2v = "src/video_core/renderer_vulkan/maxwell_to_vk.cpp"
s = (root / m2v).read_text()
m = re.search(
    r"\n(\s*)return \{device\.GetSupportedFormat\(tuple\.format, usage, format_type\), attachable,\s*storage\};",
    s,
)
if "[Kledd storage format fix] never create storage" in s:
    report("storage-fix: SurfaceFormat drop storage", "ALREADY")
elif m:
    ind = m.group(1)
    new = (
        f"\n{ind}const VkFormat kledd_chosen = device.GetSupportedFormat(tuple.format, usage, format_type);\n"
        f"{ind}// [Kledd storage format fix] never create storage images in a format that can't store\n"
        f"{ind}if (storage && format_type == FormatType::Optimal &&\n"
        f"{ind}    !device.IsFormatSupported(kledd_chosen, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, format_type)) {{\n"
        f"{ind}    return {{kledd_chosen, attachable, false}};\n"
        f"{ind}}}\n"
        f"{ind}return {{kledd_chosen, attachable, storage}};"
    )
    (root / m2v).write_text(s[: m.start()] + new + s[m.end():])
    report("storage-fix: SurfaceFormat drop storage", "APPLIED")
else:
    report("storage-fix: SurfaceFormat drop storage", "SKIPPED (return pattern not found)")

# 2. Quick Settings null-config guard (best effort)
nc = "src/android/app/src/main/jni/native_config.cpp"
patch(
    "crash-fix: saveGlobalConfig null guard",
    nc,
    "    global_config->AndroidConfig::SaveAllValues();",
    "    if (!global_config) { return; } // [Kledd] null-config crash guard\n"
    "    global_config->AndroidConfig::SaveAllValues();",
)
patch(
    "crash-fix: savePerGameConfig null guard",
    nc,
    "    per_game_config->AndroidConfig::SaveAllValues();",
    "    if (!per_game_config) { return; } // [Kledd] null-config crash guard\n"
    "    per_game_config->AndroidConfig::SaveAllValues();",
)

# 3. No screen rebuild on display changes (best effort)
man = root / "src/android/app/src/main/AndroidManifest.xml"
s = man.read_text()
old = 'android:configChanges="orientation|screenSize|smallestScreenSize|screenLayout|uiMode"'
if "fontScale" in s:
    report("crash-fix: configChanges", "ALREADY")
elif s.count(old) == 1:
    man.write_text(s.replace(old, 'android:configChanges="orientation|screenSize|smallestScreenSize|'
                                  'screenLayout|uiMode|density|fontScale|locale|layoutDirection|'
                                  'keyboard|keyboardHidden|navigation"'))
    report("crash-fix: configChanges", "APPLIED")
else:
    report("crash-fix: configChanges", f"SKIPPED (pattern found {s.count(old)}x)")

# 4. Own package + name so it installs next to everything else
gradle = root / "src/android/app/build.gradle.kts"
s = gradle.read_text()
s2, n = re.subn(r'(defaultConfig\s*\{)', r'\1\n        applicationIdSuffix = ".oldsf" // [Kledd]', s, count=1)
if n == 1:
    gradle.write_text(s2)
    report("package: applicationIdSuffix .oldsf", "APPLIED")
else:
    report("package: applicationIdSuffix .oldsf", "SKIPPED")

strings = root / "src/android/app/src/main/res/values/strings.xml"
s = strings.read_text()
s2, n = re.subn(r'(<string name="app_name"[^>]*>)([^<]*)(</string>)', r'\1\2 Old SF\3', s, count=1)
if n == 1:
    strings.write_text(s2)
    report("package: app name + Old SF", "APPLIED")
else:
    report("package: app name + Old SF", "SKIPPED")

print("[kledd-patch] summary:")
for name, status in results:
    print(f"  {name}: {status}")
