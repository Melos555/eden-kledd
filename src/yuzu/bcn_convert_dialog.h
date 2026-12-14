// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <QDialog>
#include <QElapsedTimer>

#include "common/common_types.h"
#include "video_core/texture_cache/bcn_convert.h"

class QCheckBox;
class QComboBox;
class QDialogButtonBox;
class QLabel;
class QLineEdit;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QTimer;

/// Converts the ASTC textures Eden exported for a game into that game's BCn cache.
class BcnConvertDialog : public QDialog {
    Q_OBJECT

public:
    explicit BcnConvertDialog(QWidget* parent, u64 program_id, const QString& game_name);
    ~BcnConvertDialog() override;

protected:
    void reject() override;

private:
    QLineEdit* AddFolderRow(class QGridLayout* grid, int row, const QString& label,
                            const QString& value);
    void UpdateSummary();
    void UpdateEstimate();
    VideoCommon::BcnConvertOptions Options() const;
    void UpdateModeDescription();
    void Start();
    void Poll();
    void SetRunning(bool running);

    QLineEdit* export_dir;
    QLineEdit* cache_dir;
    QLabel* summary;
    QLabel* estimate;
    VideoCommon::BcnExportSummary scan;
    QElapsedTimer elapsed;
    QComboBox* mode;
    QLabel* mode_description;
    QComboBox* bc7_quality;
    VideoCommon::BcnGpuInfo gpu;
    QCheckBox* reencode;
    QCheckBox* keep_exports;
    QSpinBox* threads;
    QProgressBar* progress;
    QLabel* status_label;
    QPushButton* start_button;
    QDialogButtonBox* buttons;
    QTimer* timer;

    std::mutex status_mutex;
    VideoCommon::BcnConvertStatus status;
    bool finished = false;
    std::jthread worker;
};
