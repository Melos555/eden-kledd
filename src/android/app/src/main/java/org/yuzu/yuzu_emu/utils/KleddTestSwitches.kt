// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

package org.yuzu.yuzu_emu.utils

import android.content.Context
import org.yuzu.yuzu_emu.R
import org.yuzu.yuzu_emu.YuzuApplication
import org.yuzu.yuzu_emu.features.settings.model.BooleanSetting

/**
 * [Kledd] PowerVR test switchboard: only one test switch is on at a time, and every switch that a
 * game has been started with is remembered as tested (shown green in settings).
 */
object KleddTestSwitches {
    const val BASELINE = "baseline"
    private const val PREFS = "kledd_test_switches"
    private const val KEY_TESTED = "tested"
    private const val KEY_LAST = "last_run"

    val group = listOf(
        BooleanSetting.KLEDD_PERVERTEX,
        BooleanSetting.KLEDD_PROBE_UV,
        BooleanSetting.KLEDD_PROBE_IDS,
        BooleanSetting.KLEDD_KENJI_MODE,
        BooleanSetting.DISABLE_MACRO_HLE,
        BooleanSetting.KLEDD_NO_PROVOKING_VERTEX,
        BooleanSetting.KLEDD_NO_MAINTENANCE,
        BooleanSetting.KLEDD_NO_PUSH_DESCRIPTOR,
        BooleanSetting.KLEDD_DRAW_OWN_PASS,
        BooleanSetting.KLEDD_WHOLE_OUTPUTS,
        BooleanSetting.KLEDD_NO_FLOAT_CONTROLS,
        BooleanSetting.KLEDD_SHADER_YFLIP,
        BooleanSetting.KLEDD_NO_ROBUST_BUFFER
    )

    fun isInGroup(key: String): Boolean = group.any { it.key == key }

    private fun prefs() =
        YuzuApplication.appContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    /** Turn every other test switch off when [key] is turned on. */
    fun onSwitchedOn(key: String) {
        if (BooleanSetting.KLEDD_SWITCHBOARD_MULTI.getBoolean(false)) {
            return
        }
        group.filter { it.key != key && it.getBoolean(false) }.forEach { it.setBoolean(false) }
    }

    /** The test switches on right now joined with "+", or [BASELINE] when none is. */
    fun activeKey(): String {
        val on = group.filter { it.getBoolean(false) }.map { it.key }
        return if (on.isEmpty()) BASELINE else on.joinToString("+")
    }

    /** Called when a game starts: remember the active switch as tested. */
    fun markRunStarted() {
        // Frame dumps are the visual proof for every run: keep them on.
        if (!BooleanSetting.KLEDD_FRAME_DUMP.getBoolean(false)) {
            BooleanSetting.KLEDD_FRAME_DUMP.setBoolean(true)
            NativeConfig.saveGlobalConfig()
        }
        val key = activeKey()
        val tested = tested().toMutableSet().apply { add(key) }
        prefs().edit().putStringSet(KEY_TESTED, tested).putString(KEY_LAST, key).apply()
        Log.info("[Kledd] test switchboard: game started with '$key'")
    }

    fun tested(): Set<String> = prefs().getStringSet(KEY_TESTED, emptySet()) ?: emptySet()

    fun isTested(key: String): Boolean = tested().contains(key)

    fun lastRun(): String = prefs().getString(KEY_LAST, "none") ?: "none"

    private fun titleOf(context: Context, key: String): String {
        val id = when (key) {
            BooleanSetting.KLEDD_KENJI_MODE.key -> R.string.kledd_kenji_mode
            BooleanSetting.KLEDD_PERVERTEX.key -> R.string.kledd_pervertex
            BooleanSetting.KLEDD_PROBE_UV.key -> R.string.kledd_probe_uv
            BooleanSetting.KLEDD_PROBE_IDS.key -> R.string.kledd_probe_ids
            BooleanSetting.DISABLE_MACRO_HLE.key -> R.string.kledd_macro_hle_off
            BooleanSetting.KLEDD_NO_PROVOKING_VERTEX.key -> R.string.kledd_no_provoking_vertex
            BooleanSetting.KLEDD_NO_MAINTENANCE.key -> R.string.kledd_no_maintenance
            BooleanSetting.KLEDD_NO_PUSH_DESCRIPTOR.key -> R.string.kledd_no_push_descriptor
            BooleanSetting.KLEDD_DRAW_OWN_PASS.key -> R.string.kledd_draw_own_pass
            BooleanSetting.KLEDD_WHOLE_OUTPUTS.key -> R.string.kledd_whole_outputs
            BooleanSetting.KLEDD_NO_FLOAT_CONTROLS.key -> R.string.kledd_no_float_controls
            BooleanSetting.KLEDD_SHADER_YFLIP.key -> R.string.kledd_shader_yflip
            BooleanSetting.KLEDD_NO_ROBUST_BUFFER.key -> R.string.kledd_no_robust_buffer
            else -> R.string.kledd_switchboard_baseline
        }
        return context.getString(id)
    }

    fun statusText(context: Context): String {
        val baseline = if (isTested(BASELINE)) "\u2705 tested" else "not tested yet"
        val last = lastRun()
        val lastText = if (last == "none") {
            "none yet"
        } else {
            last.split("+").joinToString(" + ") { titleOf(context, it) }
        }
        val count = group.count { isTested(it.key) }
        return "No switch on (plain run): $baseline\n" +
            "Switches tested: $count of ${group.size}\n" +
            "Last game started with: $lastText"
    }

    fun clearTested() {
        prefs().edit().remove(KEY_TESTED).remove(KEY_LAST).apply()
    }
}
