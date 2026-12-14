// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cmath>
#include <filesystem>

#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDesktopServices>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QSpinBox>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>

#include "common/settings.h"
#include "video_core/texture_cache/bcn_cache.h"
#include "yuzu/bcn_convert_dialog.h"

namespace {
QString FormatDuration(double seconds) {
    if (seconds < 60) {
        return QObject::tr("about %1 s").arg((std::max)(1, int(std::lround(seconds))));
    }
    return QObject::tr("about %1 min").arg(int(std::lround(seconds / 60)));
}

QString FormatSize(u64 bytes) {
    if (bytes >= (u64{1} << 30)) {
        return QStringLiteral("%1 GiB").arg(double(bytes) / double(u64{1} << 30), 0, 'f', 2);
    }
    return QStringLiteral("%1 MiB").arg(double(bytes) / double(1 << 20), 0, 'f', 1);
}
} // Anonymous namespace

BcnConvertDialog::BcnConvertDialog(QWidget* parent, u64 program_id, const QString& game_name)
    : QDialog(parent) {
    setWindowTitle(tr("Convert Exported ASTC Textures to BCn"));
    setModal(true);
    setMinimumWidth(620);

    auto* layout = new QVBoxLayout(this);
    auto* intro = new QLabel(
        tr("Converts the ASTC textures saved while playing %1 into BCn textures, which load "
           "faster. Only parts of the game you've played with the BCn texture cache on are "
           "covered.")
            .arg(game_name),
        this);
    intro->setWordWrap(true);
    layout->addWidget(intro);

    auto* grid = new QGridLayout;
    export_dir = AddFolderRow(
        grid, 0, tr("Exported textures:"),
        QString::fromStdString(VideoCommon::BcnExportDirForTitle(program_id)));
    cache_dir = AddFolderRow(grid, 1, tr("BCn cache:"),
                             QString::fromStdString(VideoCommon::BcnCacheDirForTitle(program_id)));

    mode = new QComboBox(this);
    mode->addItem(tr("Quality"), static_cast<int>(VideoCommon::BcnConvertMode::Quality));
    mode->addItem(tr("Balanced"), static_cast<int>(VideoCommon::BcnConvertMode::Balanced));
    mode->addItem(tr("Compact"), static_cast<int>(VideoCommon::BcnConvertMode::Compact));
    mode->addItem(tr("Smallest"), static_cast<int>(VideoCommon::BcnConvertMode::Smallest));
    mode->setCurrentIndex(
        (std::max)(0, mode->findData(int(Settings::values.bcn_convert_mode.GetValue()))));
    auto* mode_label = new QLabel(tr("Quality mode:"), this);
    grid->addWidget(mode_label, 2, 0);
    grid->addWidget(mode, 2, 1, 1, 2);
    mode_description = new QLabel(this);
    mode_description->setWordWrap(true);
    grid->addWidget(mode_description, 3, 1, 1, 2);

    bc7_quality = new QComboBox(this);
    bc7_quality->addItem(tr("Automatic (4 - Thorough)"), -1);
    const QString levels[] = {tr("Fastest"), tr("Very fast"), tr("Fast"),   tr("Balanced"),
                              tr("Thorough"), tr("High"),    tr("Highest")};
    for (int level = 0; level <= 6; ++level) {
        bc7_quality->addItem(QStringLiteral("%1 - %2").arg(level).arg(levels[level]), level);
    }
    bc7_quality->setToolTip(tr("Higher levels take longer to convert but stay closer to the "
                               "original. The size stays the same. Only affects textures "
                               "stored as BC7."));
    bc7_quality->setCurrentIndex(
        (std::max)(0, bc7_quality->findData(Settings::values.bcn_convert_bc7_effort.GetValue())));
    auto* bc7_label = new QLabel(tr("BC7 quality:"), this);
    grid->addWidget(bc7_label, 4, 0);
    grid->addWidget(bc7_quality, 4, 1, 1, 2);

    // Only formats the GPU can use are written. Without BC7 every mode gives the same result.
    gpu = VideoCommon::QueryBcnGpuFormats();
    if (gpu.known && !gpu.formats.bc7) {
        for (QWidget* widget : std::initializer_list<QWidget*>{mode_label, mode, mode_description,
                                                               bc7_label, bc7_quality}) {
            widget->setVisible(false);
        }
    }

    const int cores = static_cast<int>((std::max)(1U, std::thread::hardware_concurrency()));
    threads = new QSpinBox(this);
    threads->setRange(1, cores);
    threads->setValue((std::max)(1, cores - 1));
    grid->addWidget(new QLabel(tr("CPU threads:"), this), 5, 0);
    grid->addWidget(threads, 5, 1);
    grid->setColumnStretch(1, 1);
    layout->addLayout(grid);

    reencode = new QCheckBox(tr("Re-convert textures already in the cache"),
                             this);
    // Exports are only needed until they're converted at the quality wanted.
    keep_exports = new QCheckBox(tr("Keep the exported ASTC textures"), this);
    keep_exports->setChecked(Settings::values.bcn_convert_keep_exports.GetValue());
    layout->addWidget(reencode);
    layout->addWidget(keep_exports);

    if (gpu.known && (!gpu.formats.Any() || !gpu.formats.bc7)) {
        auto* gpu_note = new QLabel(
            gpu.formats.Any()
                ? tr("%1 doesn't support BC7, so textures are stored as BC1, or BC3 when they "
                     "have transparency.")
                      .arg(QString::fromStdString(gpu.device_name))
                : tr("%1 doesn't support BCn textures, so the cache can't be used on this "
                     "system.")
                      .arg(QString::fromStdString(gpu.device_name)),
            this);
        gpu_note->setWordWrap(true);
        layout->addWidget(gpu_note);
    }

    summary = new QLabel(this);
    summary->setWordWrap(true);
    layout->addWidget(summary);
    estimate = new QLabel(this);
    layout->addWidget(estimate);

    progress = new QProgressBar(this);
    progress->setVisible(false);
    layout->addWidget(progress);
    status_label = new QLabel(this);
    status_label->setWordWrap(true);
    layout->addWidget(status_label);

    buttons = new QDialogButtonBox(QDialogButtonBox::Close, this);
    start_button = buttons->addButton(tr("Convert"), QDialogButtonBox::AcceptRole);
    layout->addWidget(buttons);

    connect(start_button, &QPushButton::clicked, this, &BcnConvertDialog::Start);
    connect(buttons, &QDialogButtonBox::rejected, this, &BcnConvertDialog::reject);
    connect(mode, &QComboBox::currentIndexChanged, this,
            &BcnConvertDialog::UpdateModeDescription);
    connect(mode, &QComboBox::currentIndexChanged, this, &BcnConvertDialog::UpdateEstimate);
    connect(bc7_quality, &QComboBox::currentIndexChanged, this,
            &BcnConvertDialog::UpdateEstimate);
    connect(threads, &QSpinBox::valueChanged, this, &BcnConvertDialog::UpdateEstimate);
    connect(reencode, &QCheckBox::toggled, this, &BcnConvertDialog::UpdateEstimate);

    timer = new QTimer(this);
    timer->setInterval(100);
    connect(timer, &QTimer::timeout, this, &BcnConvertDialog::Poll);

    UpdateModeDescription();
    UpdateSummary();
}

BcnConvertDialog::~BcnConvertDialog() = default;

QLineEdit* BcnConvertDialog::AddFolderRow(QGridLayout* grid, int row, const QString& label,
                                          const QString& value) {
    auto* edit = new QLineEdit(value, this);
    edit->setReadOnly(true);
    auto* open = new QPushButton(tr("Open"), this);
    connect(open, &QPushButton::clicked, this, [edit] {
        std::error_code ec;
        std::filesystem::create_directories(edit->text().toStdString(), ec);
        QDesktopServices::openUrl(QUrl::fromLocalFile(edit->text()));
    });
    grid->addWidget(new QLabel(label, this), row, 0);
    grid->addWidget(edit, row, 1);
    grid->addWidget(open, row, 2);
    return edit;
}

void BcnConvertDialog::UpdateModeDescription() {
    using Mode = VideoCommon::BcnConvertMode;
    switch (static_cast<Mode>(mode->currentData().toInt())) {
    case Mode::Quality:
        mode_description->setText(tr("Best quality, largest size."));
        break;
    case Mode::Balanced:
        mode_description->setText(tr("Like Quality, but uses the smaller BC1 where it looks "
                                     "the same. Recommended."));
        break;
    case Mode::Compact:
        mode_description->setText(
            tr("Uses BC1 more often, with small quality losses. Smaller size."));
        break;
    case Mode::Smallest:
        mode_description->setText(
            tr("Uses BC1 wherever possible. Smallest size, some textures may show banding."));
        break;
    }
}

void BcnConvertDialog::UpdateSummary() {
    const std::string exports = export_dir->text().toStdString();
    std::error_code ec;
    scan = VideoCommon::ScanAstcExports(exports, cache_dir->text().toStdString());
    UpdateEstimate();
    const QString cache_line =
        tr("BCn cache: %1 textures (%2)").arg(scan.cache_textures).arg(FormatSize(scan.cache_bytes));
    if (exports.empty() || !std::filesystem::is_directory(exports, ec)) {
        summary->setText(tr("No exported textures yet. Turn on \"Use BCn texture cache\" in "
                            "Configure > Graphics > Advanced (or in this game's properties) and "
                            "play the game first.") +
                         QStringLiteral("\n") + cache_line);
        start_button->setEnabled(false);
        return;
    }
    summary->setText(tr("Exported textures: %1 (%2), already converted: %3")
                         .arg(scan.textures)
                         .arg(FormatSize(scan.bytes))
                         .arg(scan.cached) +
                     QStringLiteral("\n") + cache_line);
    start_button->setEnabled(scan.textures > 0 && !cache_dir->text().isEmpty() &&
                             (!gpu.known || gpu.formats.Any()));
}

VideoCommon::BcnConvertOptions BcnConvertDialog::Options() const {
    return VideoCommon::BcnConvertOptions{
        .export_dir = export_dir->text().toStdString(),
        .cache_dir = cache_dir->text().toStdString(),
        .mode = static_cast<VideoCommon::BcnConvertMode>(mode->currentData().toInt()),
        .bc7_effort = bc7_quality->currentData().toInt(),
        .formats = gpu.known ? gpu.formats : VideoCommon::BcnGpuFormats{},
        .reencode = reencode->isChecked(),
        .delete_converted = !keep_exports->isChecked(),
        .threads = static_cast<u32>(threads->value()),
    };
}

void BcnConvertDialog::UpdateEstimate() {
    const double mpx = reencode->isChecked() ? scan.mpx : scan.pending_mpx;
    estimate->setVisible(mpx > 0);
    estimate->setText(tr("Estimated time: %1")
                          .arg(FormatDuration(VideoCommon::EstimateConvertSeconds(mpx, Options()))));
}

void BcnConvertDialog::SetRunning(bool running) {
    for (QWidget* widget : std::initializer_list<QWidget*>{mode, bc7_quality, threads,
                                                           reencode, keep_exports}) {
        widget->setEnabled(!running);
    }
    start_button->setEnabled(!running);
    QPushButton* const close = buttons->button(QDialogButtonBox::Close);
    close->setText(running ? tr("Cancel") : tr("Close"));
    close->setEnabled(true);
}

void BcnConvertDialog::Start() {
    const VideoCommon::BcnConvertOptions options = Options();
    // Converting at game start uses the same choices.
    Settings::values.bcn_convert_mode = static_cast<u32>(options.mode);
    Settings::values.bcn_convert_bc7_effort = options.bc7_effort;
    Settings::values.bcn_convert_keep_exports = !options.delete_converted;
    estimate->setVisible(false);
    elapsed.start();
    {
        std::scoped_lock lock{status_mutex};
        status = {};
        finished = false;
    }
    progress->setValue(0);
    progress->setVisible(true);
    status_label->setText(tr("Looking for exported textures..."));
    SetRunning(true);
    worker = std::jthread([this, options](std::stop_token stop) {
        const auto result = VideoCommon::ConvertAstcExports(
            options,
            [this](const VideoCommon::BcnConvertStatus& current) {
                std::scoped_lock lock{status_mutex};
                status = current;
            },
            stop);
        std::scoped_lock lock{status_mutex};
        status = result;
        finished = true;
    });
    timer->start();
}

void BcnConvertDialog::Poll() {
    VideoCommon::BcnConvertStatus current;
    bool done;
    {
        std::scoped_lock lock{status_mutex};
        current = status;
        done = finished;
    }
    progress->setMaximum(static_cast<int>(std::max<size_t>(current.total, 1)));
    progress->setValue(static_cast<int>(current.processed));
    QStringList formats;
    for (const auto& [count, name] :
         {std::pair{current.bc1, "BC1"}, std::pair{current.bc3, "BC3"},
          std::pair{current.bc4, "BC4"}, std::pair{current.bc5, "BC5"},
          std::pair{current.bc7, "BC7"}}) {
        if (count) {
            formats << QStringLiteral("%1 %2").arg(QString::fromLatin1(name)).arg(count);
        }
    }
    formats << FormatSize(current.written_bytes);
    QString text = tr("%1 of %2 done: %3 converted (%4), %5 already converted")
                       .arg(current.processed)
                       .arg(current.total)
                       .arg(current.converted)
                       .arg(formats.join(QStringLiteral(", ")))
                       .arg(current.already_cached);
    if (current.incomplete) {
        text += tr(", %1 skipped (not fully loaded when exported)").arg(current.incomplete);
    }
    if (current.unsupported) {
        text += tr(", %1 skipped (no supported format)").arg(current.unsupported);
    }
    if (current.failed) {
        text += tr(", %1 failed (see the log)").arg(current.failed);
    }
    if (current.deleted) {
        text += tr(", %1 ASTC files deleted").arg(current.deleted);
    }
    if (!done) {
        if (current.processed_mpx > 0 && current.total_mpx > current.processed_mpx) {
            const double seconds = elapsed.elapsed() / 1000.0 *
                                   (current.total_mpx - current.processed_mpx) /
                                   current.processed_mpx;
            text += QStringLiteral(". ") + tr("Time left: %1").arg(FormatDuration(seconds));
        }
        status_label->setText(text + QStringLiteral("..."));
        return;
    }
    timer->stop();
    worker = {};
    const bool cancelled = current.processed < current.total;
    status_label->setText((cancelled ? tr("Cancelled. ") : tr("Finished. ")) + text + QLatin1Char('.'));
    SetRunning(false);
    UpdateSummary();
}

void BcnConvertDialog::reject() {
    if (worker.joinable()) {
        // Textures being encoded finish first; the rest is left for a later run.
        worker.request_stop();
        status_label->setText(tr("Stopping..."));
        buttons->button(QDialogButtonBox::Close)->setEnabled(false);
        return;
    }
    QDialog::reject();
}
