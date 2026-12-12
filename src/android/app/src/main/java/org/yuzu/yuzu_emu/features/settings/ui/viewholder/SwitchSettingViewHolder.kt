// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

package org.yuzu.yuzu_emu.features.settings.ui.viewholder

import android.content.res.ColorStateList
import android.graphics.Color
import android.view.View
import android.widget.CompoundButton
import org.yuzu.yuzu_emu.databinding.ListItemSettingSwitchBinding
import org.yuzu.yuzu_emu.features.settings.model.view.SettingsItem
import org.yuzu.yuzu_emu.features.settings.model.view.SwitchSetting
import org.yuzu.yuzu_emu.features.settings.ui.SettingsAdapter
import org.yuzu.yuzu_emu.utils.KleddTestSwitches
import org.yuzu.yuzu_emu.utils.ViewUtils.setVisible

class SwitchSettingViewHolder(val binding: ListItemSettingSwitchBinding, adapter: SettingsAdapter) :
    SettingViewHolder(binding.root, adapter) {

    private lateinit var setting: SwitchSetting
    private var defaultTitleColors: ColorStateList? = null
    private var defaultBackground: android.graphics.drawable.Drawable? = null
    private var defaultBackgroundSaved = false

    override fun bind(item: SettingsItem) {
        setting = item as SwitchSetting
        binding.textSettingName.text = setting.title

        // [Kledd] Test switchboard: switches a game has run with turn green.
        if (defaultTitleColors == null) {
            defaultTitleColors = binding.textSettingName.textColors
        }
        if (!defaultBackgroundSaved) {
            defaultBackground = binding.root.background
            defaultBackgroundSaved = true
        }
        val key = setting.setting.key
        if (KleddTestSwitches.isInGroup(key) && KleddTestSwitches.isTested(key)) {
            binding.textSettingName.text = "\u2705 ${setting.title}  (tested)"
            binding.textSettingName.setTextColor(Color.parseColor("#4CAF50"))
            binding.root.setBackgroundColor(Color.parseColor("#264CAF50"))
        } else {
            defaultTitleColors?.let { binding.textSettingName.setTextColor(it) }
            binding.root.background = defaultBackground
        }
        binding.textSettingDescription.setVisible(setting.description.isNotEmpty())
        binding.textSettingDescription.text = setting.description

        // TODO(alekpop): A race condition occurs here if the button is clicked too fast
        binding.switchWidget.setOnCheckedChangeListener(null)
        binding.switchWidget.isChecked = setting.getIsChecked(setting.needsRuntimeGlobal)
        binding.switchWidget.setOnCheckedChangeListener { _: CompoundButton, _: Boolean ->
            adapter.onBooleanClick(setting, binding.switchWidget.isChecked, bindingAdapterPosition)
        }

        binding.buttonClear.setVisible(setting.clearable)
        binding.buttonClear.setOnClickListener {
            adapter.onClearClick(setting, bindingAdapterPosition)
        }

        setStyle(setting.isEditable, binding)
    }

    override fun onClick(clicked: View) {
        if (setting.isEditable) {
            binding.switchWidget.toggle()
        }
    }

    override fun onLongClick(clicked: View): Boolean {
        if (setting.isEditable) {
            return adapter.onLongClick(setting, bindingAdapterPosition)
        }
        return false
    }
}
