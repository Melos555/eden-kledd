// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstring>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <vector>

#include "common/assert.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/memory.h"
#include "video_core/host1x/ffmpeg.h"
#include "video_core/host1x/vulkan_video_device.h"
#include "video_core/memory_manager.h"

extern "C" {
#ifdef LIBVA_FOUND
// for querying VAAPI driver information
#include <libavutil/hwcontext_vaapi.h>
#endif

#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_vulkan.h>
#if defined(__linux__) && !defined(__ANDROID__)
#include <libavutil/hwcontext_drm.h>
#endif
}

namespace FFmpeg {

namespace {

constexpr AVPixelFormat PreferredGpuFormat = AV_PIX_FMT_NV12;
constexpr AVPixelFormat PreferredCpuFormat = AV_PIX_FMT_YUV420P;
constexpr std::array PreferredGpuDecoders = {
#if defined(_WIN32)
    AV_HWDEVICE_TYPE_CUDA,
    AV_HWDEVICE_TYPE_D3D11VA,
    AV_HWDEVICE_TYPE_DXVA2,
    AV_HWDEVICE_TYPE_D3D12VA,
#elif defined(__FreeBSD__)
    AV_HWDEVICE_TYPE_VAAPI,
    AV_HWDEVICE_TYPE_VDPAU,
    AV_HWDEVICE_TYPE_DRM,
#elif defined(__APPLE__)
    AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
#elif defined(__ANDROID__)
    AV_HWDEVICE_TYPE_MEDIACODEC,
#elif defined(__unix__)
    AV_HWDEVICE_TYPE_CUDA,
    AV_HWDEVICE_TYPE_VAAPI,
    AV_HWDEVICE_TYPE_VDPAU,
#endif
    AV_HWDEVICE_TYPE_VULKAN,
};

AVPixelFormat GetGpuFormat(AVCodecContext* codec_context, const AVPixelFormat* pix_fmts) {
    const auto desc = av_pix_fmt_desc_get(codec_context->pix_fmt);
    if (desc && !(desc->flags & AV_PIX_FMT_FLAG_HWACCEL)) {
        for (int i = 0;; i++) {
            const AVCodecHWConfig* config = avcodec_get_hw_config(codec_context->codec, i);
            if (!config) {
                break;
            }

            for (const auto type : PreferredGpuDecoders) {
                if (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX && config->device_type == type) {
                    codec_context->pix_fmt = config->pix_fmt;
                }
            }
        }
    }

    for (const AVPixelFormat* p = pix_fmts; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == codec_context->pix_fmt) {
            return codec_context->pix_fmt;
        }
    }

    LOG_INFO(HW_GPU, "Could not find supported GPU pixel format, falling back to CPU decoder");
    av_buffer_unref(&codec_context->hw_device_ctx);
    codec_context->pix_fmt = PreferredCpuFormat;
    return codec_context->pix_fmt;
}

std::string AVError(int errnum) {
    char errbuf[AV_ERROR_MAX_STRING_SIZE] = {};
    av_make_error_string(errbuf, sizeof(errbuf) - 1, errnum);
    return errbuf;
}

#if defined(__ANDROID__)
size_t FindNalStartCode(std::span<const u8> data, size_t i) {
    const size_t n = data.size();
    if (i + 3 < n && data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0 && data[i + 3] == 1) {
        return 4;
    }
    if (i + 2 < n && data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1) {
        return 3;
    }
    return 0;
}

std::vector<u8> ExtractH264ParameterSetExtradata(std::span<const u8> packet) {
    std::vector<u8> extradata;
    const size_t size = packet.size();
    size_t i = 0;
    while (i < size) {
        const size_t sc = FindNalStartCode(packet, i);
        if (sc == 0) {
            ++i;
            continue;
        }
        const size_t nal_start = i + sc;
        if (nal_start >= size) {
            break;
        }
        const u8 nal_type = packet[nal_start] & 0x1F;

        size_t j = nal_start + 1;
        while (j < size && FindNalStartCode(packet, j) == 0) {
            ++j;
        }

        if (nal_type == 7 || nal_type == 8) {
            constexpr u8 start[4] = {0, 0, 0, 1};
            extradata.insert(extradata.end(), start, start + sizeof(start));
            extradata.insert(extradata.end(), packet.begin() + nal_start, packet.begin() + j);
        } else if (nal_type == 1 || nal_type == 5) {
            break;
        }
        i = j;
    }
    return extradata;
}
#endif

}

Packet::Packet(std::span<const u8> data) {
    m_packet = av_packet_alloc();
    m_packet->data = const_cast<u8*>(data.data());
    m_packet->size = static_cast<s32>(data.size());
}

Packet::~Packet() {
    av_packet_free(&m_packet);
}

Frame::Frame() {
    m_frame = av_frame_alloc();
}

Frame::~Frame() {
    av_frame_free(&m_drm_frame);
    av_frame_free(&m_software_frame);
    av_frame_free(&m_frame);
}

namespace {
std::atomic<u64> cpu_frame_downloads{};
}

u64 Frame::CpuDownloadCount() {
    return cpu_frame_downloads.load(std::memory_order_relaxed);
}

AVPixelFormat Frame::GetSoftwareFormat() const {
    if (m_frame->hw_frames_ctx) {
        const auto* context = reinterpret_cast<const AVHWFramesContext*>(m_frame->hw_frames_ctx->data);
        return context->sw_format;
    }
    return static_cast<AVPixelFormat>(m_frame->format);
}

bool Frame::EnsureSoftwareFrame() const {
    if (!IsHardwareDecoded()) return true;
    std::scoped_lock lock{m_frame_mutex};
    if (m_software_frame) return true;
    if (m_download_failed) return false;
    AVFrame* frame = av_frame_alloc();
    if (!frame) return false;
    frame->format = GetSoftwareFormat();
    const int result = av_hwframe_transfer_data(frame, m_frame, 0);
    if (result < 0) {
        LOG_ERROR(HW_GPU, "Lazy video frame download failed: {}", AVError(result));
        av_frame_free(&frame);
        m_download_failed = true;
        return false;
    }
    m_software_frame = frame;
    const u64 count = ++cpu_frame_downloads;
    if (count <= 4)
        LOG_INFO(HW_GPU, "Video CPU download {}: {}x{}", count, m_frame->width, m_frame->height);
    return true;
}

AVFrame* Frame::SoftwareFrame() const {
    if (!EnsureSoftwareFrame()) return nullptr;
    return IsHardwareDecoded() ? m_software_frame : m_frame;
}

AVFrame* Frame::GetDrmFrame() const {
#if defined(__linux__) && !defined(__ANDROID__)
    if (m_frame->format != AV_PIX_FMT_VAAPI) return nullptr;
    std::scoped_lock lock{m_frame_mutex};
    if (m_drm_attempted) return m_drm_frame;
    m_drm_attempted = true;
    AVFrame* frame = av_frame_alloc();
    if (!frame) return nullptr;
    frame->format = AV_PIX_FMT_DRM_PRIME;
    const int result = av_hwframe_map(frame, m_frame, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_DIRECT);
    if (result < 0) {
        LOG_INFO(HW_GPU, "Video DMA-BUF export unavailable: {}", AVError(result));
        av_frame_free(&frame);
        return nullptr;
    }
    m_drm_frame = frame;
    return frame;
#else
    return nullptr;
#endif
}

static AVCodecID GetAVCodec(Tegra::Host1x::NvdecCommon::VideoCodec codec) {
    switch (codec) {
    case Tegra::Host1x::NvdecCommon::VideoCodec::H264:
        return AV_CODEC_ID_H264;
    case Tegra::Host1x::NvdecCommon::VideoCodec::VP8:
        return AV_CODEC_ID_VP8;
    case Tegra::Host1x::NvdecCommon::VideoCodec::VP9:
        return AV_CODEC_ID_VP9;
    default:
        UNIMPLEMENTED_MSG("Unknown codec {}", codec);
        return AV_CODEC_ID_NONE;
    }
}

Decoder::Decoder(Tegra::Host1x::NvdecCommon::VideoCodec codec) {
    const AVCodecID av_codec = GetAVCodec(codec);

#if defined(__ANDROID__)
    if (Settings::values.nvdec_emulation.GetValue() == Settings::NvdecEmulation::Gpu) {
        const char* mc_name = nullptr;
        switch (av_codec) {
        case AV_CODEC_ID_H264: mc_name = "h264_mediacodec"; break;
        // Disabled: causes crashes in Diablo II
        // case AV_CODEC_ID_VP8:  mc_name = "vp8_mediacodec";  break;
        case AV_CODEC_ID_VP9:  mc_name = "vp9_mediacodec";  break;
        default: break;
        }
        if (mc_name) {
            m_codec = avcodec_find_decoder_by_name(mc_name);
        }
    }
#endif
    if (!m_codec) {
        m_codec = avcodec_find_decoder(av_codec);
    }
}

bool Decoder::SupportsDecodingOnDevice(AVPixelFormat* out_pix_fmt, AVHWDeviceType type) const {
    for (int i = 0;; i++) {
        const AVCodecHWConfig* config = avcodec_get_hw_config(m_codec, i);
        if (!config) {
            LOG_DEBUG(HW_GPU, "{} decoder does not support device type {}", m_codec->name, av_hwdevice_get_type_name(type));
            break;
        }

        if (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX && config->device_type == type) {
            LOG_INFO(HW_GPU, "Using {} GPU decoder", av_hwdevice_get_type_name(type));
            *out_pix_fmt = config->pix_fmt;
            return true;
        }
    }

    return false;
}

namespace {
std::mutex vulkan_video_device_mutex;
std::shared_ptr<const VulkanVideoDevice> vulkan_video_device;

bool GpuVicEnabled() {
    return Settings::values.gpu_video_processing.GetValue();
}

VkVideoCodecOperationFlagsKHR VulkanDecodeOperation(AVCodecID codec) {
    switch (codec) {
    case AV_CODEC_ID_H264:
        return VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR;
#ifdef VK_KHR_video_decode_vp9
    case AV_CODEC_ID_VP9:
        return VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR;
#endif
    default:
        return 0;
    }
}
} // namespace

void SetVulkanVideoDevice(std::shared_ptr<const VulkanVideoDevice> device) {
    std::scoped_lock lock{vulkan_video_device_mutex};
    vulkan_video_device = std::move(device);
}

std::shared_ptr<const VulkanVideoDevice> GetVulkanVideoDevice() {
    std::scoped_lock lock{vulkan_video_device_mutex};
    return vulkan_video_device;
}

bool HardwareContext::InitializeWithRendererVulkan(const Decoder& decoder) {
    if (!GpuVicEnabled()) {
        return false;
    }
    auto device = GetVulkanVideoDevice();
    const VkVideoCodecOperationFlagsKHR operation = VulkanDecodeOperation(decoder.GetCodec()->id);
    if (!device || !operation || !(device->decode_operations & operation)) {
        return false;
    }
    av_buffer_unref(&m_gpu_decoder);
    m_gpu_decoder = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_VULKAN);
    if (!m_gpu_decoder) {
        return false;
    }
    auto* context = reinterpret_cast<AVHWDeviceContext*>(m_gpu_decoder->data);
    auto* vulkan = static_cast<AVVulkanDeviceContext*>(context->hwctx);
    // The queues are the renderer's: FFmpeg submits under the renderer's queue locks. Frames can
    // outlive this decoder, so the device context itself keeps the description alive.
    struct Owner {
        std::shared_ptr<const VulkanVideoDevice> device;
        std::vector<const char*> instance_extensions;
        std::vector<const char*> extensions;
    };
    auto* owner = new Owner{device, {}, {}};
    for (const auto& extension : device->instance_extensions) {
        owner->instance_extensions.push_back(extension.c_str());
    }
    for (const auto& extension : device->device_extensions) {
        owner->extensions.push_back(extension.c_str());
    }
    context->user_opaque = owner;
    context->free = [](AVHWDeviceContext* ctx) { delete static_cast<Owner*>(ctx->user_opaque); };
    vulkan->get_proc_addr = device->get_instance_proc_addr;
    vulkan->inst = device->instance;
    vulkan->phys_dev = device->physical;
    vulkan->act_dev = device->device;
    // FFmpeg reads the device's enabled features (and the feature structs chained to them) to
    // decide what it may use, so it gets the chain the device was created with.
    vulkan->device_features = *device->enabled_features;
    vulkan->enabled_inst_extensions = owner->instance_extensions.data();
    vulkan->nb_enabled_inst_extensions = static_cast<int>(owner->instance_extensions.size());
    vulkan->enabled_dev_extensions = owner->extensions.data();
    vulkan->nb_enabled_dev_extensions = static_cast<int>(owner->extensions.size());
    vulkan->nb_qf = 0;
    for (const auto& family : device->queue_families) {
        vulkan->qf[vulkan->nb_qf++] = AVVulkanDeviceQueueFamily{
            .idx = static_cast<int>(family.index),
            .num = static_cast<int>(family.count),
            .flags = static_cast<VkQueueFlagBits>(family.flags),
            .video_caps = static_cast<VkVideoCodecOperationFlagBitsKHR>(family.video_operations),
        };
    }
    vulkan->lock_queue = [](AVHWDeviceContext* ctx, uint32_t family, uint32_t index) {
        static_cast<Owner*>(ctx->user_opaque)->device->lock_queue(family, index);
    };
    vulkan->unlock_queue = [](AVHWDeviceContext* ctx, uint32_t family, uint32_t index) {
        static_cast<Owner*>(ctx->user_opaque)->device->unlock_queue(family, index);
    };
    if (const int ret = av_hwdevice_ctx_init(m_gpu_decoder); ret < 0) {
        LOG_WARNING(HW_GPU, "Vulkan video decoding on the renderer's device failed: {}",
                    AVError(ret));
        av_buffer_unref(&m_gpu_decoder);
        return false;
    }
    return true;
}

std::vector<AVHWDeviceType> HardwareContext::GetSupportedDeviceTypes() {
    std::vector<AVHWDeviceType> types;
    AVHWDeviceType current_device_type = AV_HWDEVICE_TYPE_NONE;

    while (true) {
        current_device_type = av_hwdevice_iterate_types(current_device_type);
        if (current_device_type == AV_HWDEVICE_TYPE_NONE) {
            return types;
        }

        types.push_back(current_device_type);
    }
}

HardwareContext::~HardwareContext() {
    av_buffer_unref(&m_gpu_decoder);
}

bool HardwareContext::InitializeForDecoder(DecoderContext& decoder_context, const Decoder& decoder) {
    // Decoding on the renderer's own device leaves the frames where GPU VIC reads them.
    if (AVPixelFormat hw_pix_fmt; InitializeWithRendererVulkan(decoder) &&
                                  decoder.SupportsDecodingOnDevice(&hw_pix_fmt, AV_HWDEVICE_TYPE_VULKAN)) {
        decoder_context.InitializeHardwareDecoder(*this, hw_pix_fmt);
        return true;
    }
    const auto supported_types = GetSupportedDeviceTypes();
    for (const auto type : PreferredGpuDecoders) {
        AVPixelFormat hw_pix_fmt;

        if (std::ranges::find(supported_types, type) == supported_types.end()) {
            LOG_DEBUG(HW_GPU, "{} explicitly unsupported", av_hwdevice_get_type_name(type));
            continue;
        }

        if (!this->InitializeWithType(type)) {
            continue;
        }

        if (decoder.SupportsDecodingOnDevice(&hw_pix_fmt, type)) {
            decoder_context.InitializeHardwareDecoder(*this, hw_pix_fmt);
            return true;
        }
    }

    return false;
}

bool HardwareContext::InitializeWithType(AVHWDeviceType type) {
    av_buffer_unref(&m_gpu_decoder);

    if (const int ret = av_hwdevice_ctx_create(&m_gpu_decoder, type, nullptr, nullptr, 0); ret < 0) {
        LOG_DEBUG(HW_GPU, "av_hwdevice_ctx_create({}) failed: {}", av_hwdevice_get_type_name(type), AVError(ret));
        return false;
    }

#ifdef LIBVA_FOUND
    if (type == AV_HWDEVICE_TYPE_VAAPI) {
        // We need to determine if this is an impersonated VAAPI driver.
        auto* hwctx = reinterpret_cast<AVHWDeviceContext*>(m_gpu_decoder->data);
        auto* vactx = static_cast<AVVAAPIDeviceContext*>(hwctx->hwctx);
        const char* vendor_name = vaQueryVendorString(vactx->display);
        if (strstr(vendor_name, "VDPAU backend")) {
            // VDPAU impersonated VAAPI impls are super buggy, we need to skip them.
            LOG_DEBUG(HW_GPU, "Skipping VDPAU impersonated VAAPI driver");
            return false;
        } else {
            // According to some user testing, certain VAAPI drivers (Intel?) could be buggy.
            // Log the driver name just in case.
            LOG_DEBUG(HW_GPU, "Using VAAPI driver: {}", vendor_name);
        }
    }
#endif

    return true;
}

DecoderContext::DecoderContext(const Decoder& decoder) : m_decoder{decoder} {
    m_codec_context = avcodec_alloc_context3(m_decoder.GetCodec());
    av_opt_set(m_codec_context->priv_data, "tune", "zerolatency", 0);
    m_codec_context->thread_count = 0;
    m_codec_context->thread_type &= ~FF_THREAD_FRAME;
#if defined(__ANDROID__)
    m_codec_context->flags |= AV_CODEC_FLAG_LOW_DELAY;
    m_codec_context->flags2 |= AV_CODEC_FLAG2_FAST;
#endif
}

DecoderContext::~DecoderContext() {
    av_buffer_unref(&m_codec_context->hw_device_ctx);
    avcodec_free_context(&m_codec_context);
}

void DecoderContext::InitializeHardwareDecoder(const HardwareContext& context, AVPixelFormat hw_pix_fmt) {
    m_codec_context->hw_device_ctx = av_buffer_ref(context.GetBufferRef());
    m_codec_context->get_format = GetGpuFormat;
    m_codec_context->pix_fmt = hw_pix_fmt;
}

bool DecoderContext::OpenContext(const Decoder& decoder, std::span<const u8> extradata) {
    if (!extradata.empty()) {
        av_freep(&m_codec_context->extradata);
        m_codec_context->extradata = static_cast<u8*>(
            av_mallocz(extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE));
        if (!m_codec_context->extradata) {
            LOG_ERROR(HW_GPU, "Failed to allocate extradata");
            return false;
        }
        std::memcpy(m_codec_context->extradata, extradata.data(), extradata.size());
        m_codec_context->extradata_size = static_cast<int>(extradata.size());
    }

    if (const int ret = avcodec_open2(m_codec_context, decoder.GetCodec(), nullptr); ret < 0) {
        LOG_ERROR(HW_GPU, "avcodec_open2 error: {}", AVError(ret));
        return false;
    }

    LOG_INFO(HW_GPU, "Using decoder {}", decoder.GetCodec()->name);

    return true;
}

bool DecoderContext::SendPacket(const Packet& packet) {
    if (const int ret = avcodec_send_packet(m_codec_context, packet.GetPacket()); ret < 0 && ret != AVERROR_EOF && ret != AVERROR(EAGAIN)) {
        LOG_ERROR(HW_GPU, "avcodec_send_packet error: {}", AVError(ret));
        return false;
    }

    return true;
}

std::shared_ptr<Frame> DecoderContext::ReceiveFrame() {
    auto ReceiveImpl = [&](AVFrame* frame) -> int {
        const int ret = avcodec_receive_frame(m_codec_context, frame);
        if (ret < 0 && ret != AVERROR_EOF && ret != AVERROR(EAGAIN)) {
            LOG_ERROR(HW_GPU, "avcodec_receive_frame error: {}", AVError(ret));
        }
        return ret;
    };

    std::shared_ptr<Frame> intermediate_frame = std::make_shared<Frame>();
    if (ReceiveImpl(intermediate_frame->GetFrame()) < 0) {
        return {};
    }

    const char* zero_copy = std::getenv("EDEN_VIC_ZERO_COPY");
    if (intermediate_frame->IsHardwareDecoded() && GpuVicEnabled() &&
        (!zero_copy || *zero_copy != '0')) {
        // Decoded on the renderer's device: GPU VIC samples the frame in place.
        if (intermediate_frame->GetFrame()->format == AV_PIX_FMT_VULKAN) return intermediate_frame;
        // VAAPI's direct read mapping synchronizes decoding without copying pixel data.
        // Do this on the decoder thread, before publishing the frame to VIC.
        if (intermediate_frame->GetDrmFrame()) return intermediate_frame;
    }

    m_final_frame = std::make_shared<Frame>();
    if (m_codec_context->hw_device_ctx) {
        m_final_frame->SetFormat(PreferredGpuFormat);
        if (const int ret = av_hwframe_transfer_data(m_final_frame->GetFrame(), intermediate_frame->GetFrame(), 0); ret < 0) {
            LOG_ERROR(HW_GPU, "av_hwframe_transfer_data error: {}", AVError(ret));
            return {};
        }
        ++cpu_frame_downloads;
    } else {
        m_final_frame = std::move(intermediate_frame);
    }

    return std::move(m_final_frame);
}

void DecodeApi::Reset() {
    m_hardware_context.reset();
    m_decoder_context.reset();
    m_decoder.reset();
    m_opened = false;
    m_defer_android_mediacodec_open = false;
    m_needs_h264_extradata = false;
    m_next_pts = 0;
    while (!m_pending_offsets.empty()) {
        m_pending_offsets.pop();
    }
}

bool DecodeApi::Initialize(Tegra::Host1x::NvdecCommon::VideoCodec codec) {
    this->Reset();
    m_decoder.emplace(codec);
    m_decoder_context.emplace(*m_decoder);

    bool is_mediacodec = false;
#if defined(__ANDROID__)
    const std::string_view decoder_name = m_decoder->GetCodec() ? m_decoder->GetCodec()->name : "";
    is_mediacodec = decoder_name == "h264_mediacodec" ||
                    decoder_name == "vp8_mediacodec" ||
                    decoder_name == "vp9_mediacodec";
#endif

    // Enable GPU decoding if requested.
    if (!is_mediacodec &&
        Settings::values.nvdec_emulation.GetValue() == Settings::NvdecEmulation::Gpu) {
        m_hardware_context.emplace();
        m_hardware_context->InitializeForDecoder(*m_decoder_context, *m_decoder);
    }

#if defined(__ANDROID__)
    m_defer_android_mediacodec_open = is_mediacodec;
    m_needs_h264_extradata = decoder_name == "h264_mediacodec";
    if (m_defer_android_mediacodec_open) {
        return true;
    }
#endif

    // Open the decoder context.
    if (!m_decoder_context->OpenContext(*m_decoder)) {
        this->Reset();
        return false;
    }
    m_opened = true;

    return true;
}

bool DecodeApi::SendPacket(std::span<const u8> packet_data, const FrameOffsets& offsets,
                           std::optional<FrameDimensions> dimensions) {
    if (!m_opened) {
        std::vector<u8> extradata;
#if defined(__ANDROID__)
        if (m_defer_android_mediacodec_open) {
            if (!dimensions) {
                return true;
            }

            auto* ctx = m_decoder_context->GetCodecContext();
            ctx->width = dimensions->width;
            ctx->height = dimensions->height;
            ctx->coded_width = dimensions->width;
            ctx->coded_height = dimensions->height;
        }

        if (m_needs_h264_extradata) {
            extradata = ExtractH264ParameterSetExtradata(packet_data);
            if (extradata.empty()) {
                return true;
            }
        }
#endif
        if (!m_decoder_context->OpenContext(*m_decoder, extradata)) {
            this->Reset();
            return false;
        }
        m_opened = true;
    }
    if (!offsets.hidden) {
        m_pending_offsets.push(offsets);
    }
    FFmpeg::Packet packet(packet_data);
    packet.GetPacket()->pts = m_next_pts;
    packet.GetPacket()->dts = m_next_pts;
    ++m_next_pts;
    return m_decoder_context->SendPacket(packet);
}

std::optional<DecodeApi::DecodedFrame> DecodeApi::ReceiveFrame() {
    auto frame = m_decoder_context->ReceiveFrame();
    if (!frame) {
        return std::nullopt;
    }
    FrameOffsets offsets{};
    if (!m_pending_offsets.empty()) {
        offsets = m_pending_offsets.front();
        m_pending_offsets.pop();
    }
    return DecodedFrame{std::move(frame), offsets};
}

}
