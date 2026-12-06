/*
 * Copyright (C) 2025-2026 IRedDragonICY
 * Copyright (C) 2026 SharkSpace-HyperOS-Port
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 *
 * Lean Vulkan frame recorder feeding IRedDragonICY's Rust Lapis classifier
 * (liblapis_rs.a + lapis/classifier.cpp) inside libVkLayer_AFME.so.
 *
 * Records render passes, dynamic rendering passes, descriptor-set image reads,
 * draw/depth-write counts, transfers, blits, and image layout transitions in
 * submission order, then classifies each frame at vkQueuePresentKHR to locate
 * the pre-HUD 3D scene image S.
 */
#include "shark_lapis_vk.h"

#include "afme_core.h"
#include "lapis/classifier.h"
#include "lapis/model.h"
#include "shark_safety.h"
#include "shark_vk_depth.h"

#include <android/log.h>
#include <cutils/properties.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef LOG_TAG
#define LOG_TAG "AFME"
#endif
#define ALOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define ALOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)

namespace shark {
namespace lapis_vk {
namespace {

using framefx::lapis::Frame;
using framefx::lapis::Image;
using framefx::lapis::ImageId;
using framefx::lapis::Images;
using framefx::lapis::Op;
using framefx::lapis::OpKind;
using framefx::lapis::Pass;
using framefx::lapis::Roles;
using framefx::lapis::Step;
using framefx::lapis::Target;
using framefx::lapis::Tracker;

struct AttachmentDesc {
    VkFormat              format = VK_FORMAT_UNDEFINED;
    VkAttachmentLoadOp    loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    VkAttachmentStoreOp   storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    VkImageLayout         finalLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
};

struct RenderPassDesc {
    std::vector<AttachmentDesc> attachments;
};

struct FramebufferDesc {
    std::vector<ImageId> attachments;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct ImageRecord {
    ImageId           id = 0;
    VkImage           handle = VK_NULL_HANDLE;
    VkFormat          format = VK_FORMAT_UNDEFINED;
    uint32_t          width = 0;
    uint32_t          height = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageUsageFlags usage = 0;
    bool              swapchain = false;
    bool              canTransferSrc = false;
    bool              canSampleDepth = false;
    VkImageLayout     layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct CmdBufRecord {
    VkDevice device = VK_NULL_HANDLE;
    bool allocatedSecondary = false;
    bool isSecondary = false;
    std::vector<Step> steps;
    std::unordered_map<VkImage, VkImageLayout> layoutEnd;
    bool inPass = false;
    Pass activePass;
    bool activeDepthWrite = false;
    bool hasViewport = false;
    std::vector<VkImageLayout> activeFinalLayouts;
    std::vector<ImageId> activeAttachIds;
    // [SHARK-PATCH] Phase 16C: Mid-frame depth snapshot captured right after geometry pass
    VkImage               capturedKeepDepthImg = VK_NULL_HANDLE;
    ImageId               capturedKeepDepthSrcId = 0;
    VkFormat              capturedKeepDepthFmt = VK_FORMAT_UNDEFINED;
    uint32_t              capturedKeepDepthW = 0;
    uint32_t              capturedKeepDepthH = 0;
    VkSampleCountFlagBits capturedKeepDepthSamples = VK_SAMPLE_COUNT_1_BIT;
};

struct DeviceDispatch {
    PFN_vkGetDeviceProcAddr            nextGipa = nullptr;
    PFN_vkAllocateMemory               AllocateMemory = nullptr;
    PFN_vkFreeMemory                   FreeMemory = nullptr;
    PFN_vkGetImageMemoryRequirements   GetImageMemoryRequirements = nullptr;
    PFN_vkBindImageMemory              BindImageMemory = nullptr;
    PFN_vkDeviceWaitIdle               DeviceWaitIdle = nullptr;
    PFN_vkCreateImage                  CreateImage = nullptr;
    PFN_vkDestroyImage                 DestroyImage = nullptr;
    PFN_vkCreateImageView              CreateImageView = nullptr;
    PFN_vkDestroyImageView             DestroyImageView = nullptr;
    PFN_vkCreateRenderPass             CreateRenderPass = nullptr;
    PFN_vkCreateRenderPass2            CreateRenderPass2 = nullptr;
    PFN_vkCreateRenderPass2KHR         CreateRenderPass2KHR = nullptr;
    PFN_vkDestroyRenderPass            DestroyRenderPass = nullptr;
    PFN_vkCreateFramebuffer            CreateFramebuffer = nullptr;
    PFN_vkDestroyFramebuffer           DestroyFramebuffer = nullptr;
    PFN_vkCreateGraphicsPipelines      CreateGraphicsPipelines = nullptr;
    PFN_vkDestroyPipeline              DestroyPipeline = nullptr;
    PFN_vkUpdateDescriptorSets         UpdateDescriptorSets = nullptr;
    PFN_vkFreeDescriptorSets           FreeDescriptorSets = nullptr;
    PFN_vkResetDescriptorPool          ResetDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool        DestroyDescriptorPool = nullptr;
    PFN_vkAllocateCommandBuffers       AllocateCommandBuffers = nullptr;
    PFN_vkFreeCommandBuffers           FreeCommandBuffers = nullptr;
    PFN_vkResetCommandPool             ResetCommandPool = nullptr;
    PFN_vkDestroyCommandPool           DestroyCommandPool = nullptr;
    PFN_vkBeginCommandBuffer           BeginCommandBuffer = nullptr;
    PFN_vkResetCommandBuffer           ResetCommandBuffer = nullptr;
    PFN_vkCmdBeginRenderPass           CmdBeginRenderPass = nullptr;
    PFN_vkCmdBeginRenderPass2          CmdBeginRenderPass2 = nullptr;
    PFN_vkCmdBeginRenderPass2KHR       CmdBeginRenderPass2KHR = nullptr;
    PFN_vkCmdEndRenderPass             CmdEndRenderPass = nullptr;
    PFN_vkCmdEndRenderPass2            CmdEndRenderPass2 = nullptr;
    PFN_vkCmdEndRenderPass2KHR         CmdEndRenderPass2KHR = nullptr;
    PFN_vkCmdBeginRendering            CmdBeginRendering = nullptr;
    PFN_vkCmdBeginRenderingKHR         CmdBeginRenderingKHR = nullptr;
    PFN_vkCmdEndRendering              CmdEndRendering = nullptr;
    PFN_vkCmdEndRenderingKHR           CmdEndRenderingKHR = nullptr;
    PFN_vkCmdBindPipeline              CmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets        CmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushDescriptorSetKHR      CmdPushDescriptorSetKHR = nullptr;
    PFN_vkCmdSetDepthWriteEnable       CmdSetDepthWriteEnable = nullptr;
    PFN_vkCmdSetDepthWriteEnableEXT    CmdSetDepthWriteEnableEXT = nullptr;
    PFN_vkCmdSetViewport               CmdSetViewport = nullptr;
    PFN_vkCmdDraw                      CmdDraw = nullptr;
    PFN_vkCmdDrawIndexed               CmdDrawIndexed = nullptr;
    PFN_vkCmdDrawIndirect              CmdDrawIndirect = nullptr;
    PFN_vkCmdDrawIndexedIndirect       CmdDrawIndexedIndirect = nullptr;
    PFN_vkCmdClearAttachments          CmdClearAttachments = nullptr;
    PFN_vkCmdCopyImage                 CmdCopyImage = nullptr;
    PFN_vkCmdCopyImage2                CmdCopyImage2 = nullptr;
    PFN_vkCmdCopyImage2KHR             CmdCopyImage2KHR = nullptr;
    PFN_vkCmdBlitImage                 CmdBlitImage = nullptr;
    PFN_vkCmdBlitImage2                CmdBlitImage2 = nullptr;
    PFN_vkCmdBlitImage2KHR             CmdBlitImage2KHR = nullptr;
    PFN_vkCmdResolveImage              CmdResolveImage = nullptr;
    PFN_vkCmdClearDepthStencilImage    CmdClearDepthStencilImage = nullptr;
    PFN_vkCmdPipelineBarrier           CmdPipelineBarrier = nullptr;
    PFN_vkCmdPipelineBarrier2          CmdPipelineBarrier2 = nullptr;
    PFN_vkCmdPipelineBarrier2KHR       CmdPipelineBarrier2KHR = nullptr;
    PFN_vkCmdExecuteCommands           CmdExecuteCommands = nullptr;
    PFN_vkQueueSubmit                  QueueSubmit = nullptr;
    PFN_vkQueueSubmit2                 QueueSubmit2 = nullptr;
    PFN_vkQueueSubmit2KHR              QueueSubmit2KHR = nullptr;
    PFN_vkGetDeviceQueue               GetDeviceQueue = nullptr;
    PFN_vkGetDeviceQueue2              GetDeviceQueue2 = nullptr;
};

struct KeepImageSlot {
    VkImage               image = VK_NULL_HANDLE;
    VkDeviceMemory        memory = VK_NULL_HANDLE;
    VkFormat              format = VK_FORMAT_UNDEFINED;
    uint32_t              width = 0;
    uint32_t              height = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    bool                  hasWritten = false;
};

struct KeepDepthState {
    bool                  armed = false;
    VkRenderPass          pass = VK_NULL_HANDLE;
    ImageId               srcId = 0;
    std::vector<KeepImageSlot> pool;
    bool                  capturedThisFrame = false;
    VkImage               lastImg = VK_NULL_HANDLE;
    ImageId               lastSrcId = 0;
    VkFormat              lastFmt = VK_FORMAT_UNDEFINED;
    uint32_t              lastW = 0;
    uint32_t              lastH = 0;
    VkSampleCountFlagBits lastSamples = VK_SAMPLE_COUNT_1_BIT;
};

struct DeviceState {
    VkDevice device = VK_NULL_HANDLE;
    DeviceDispatch fn;
    VkPhysicalDeviceMemoryProperties memProps = {};
    bool hasMemProps = false;
    uint32_t deviceLocalMemType = UINT32_MAX;
    bool strippedTransientDepth = false;
    std::mutex mu;
    ImageId nextId = 1;

    std::unordered_map<VkImage, ImageId>           imgToId;
    std::unordered_map<ImageId, ImageRecord>       idToImg;
    std::unordered_map<VkImageView, ImageId>       viewToId;
    std::unordered_map<VkRenderPass, RenderPassDesc> renderPasses;
    std::unordered_map<VkFramebuffer, FramebufferDesc> framebuffers;
    std::unordered_map<VkPipeline, bool>           pipeDepthWrite;
    std::unordered_map<VkDescriptorSet, std::unordered_map<uint64_t, ImageId>> descReads;
    std::unordered_map<VkDescriptorPool, std::vector<VkDescriptorSet>> poolSets;
    std::unordered_map<VkCommandPool, std::vector<VkCommandBuffer>> poolCmds;

    Frame activeFrame;
    std::unordered_map<VkSwapchainKHR, Tracker> trackers;
    std::unordered_map<VkSwapchainKHR, std::vector<VkImage>> swapchainImgs;
    std::unordered_map<VkSwapchainKHR, SceneTap> lastValidTap;
    std::unordered_map<VkSwapchainKHR, bool> wasEngaged;
    KeepDepthState keepDepth;
    uint64_t presentCount = 0;
    bool loggedEngage = false;
    bool loggedDepthLock = false;
};

std::atomic<bool> gArmed{false};
std::atomic<bool> gArmDecided{false};

std::mutex gGlobalMu;
std::unordered_map<VkDevice, DeviceState*> gDevices;
std::unordered_map<VkCommandBuffer, CmdBufRecord*> gCmds;
std::unordered_set<VkCommandBuffer> gIgnoredCmds;
std::unordered_map<VkQueue, VkDevice> gQueueToDevice;

DeviceState* deviceOf(VkDevice dev) {
    std::lock_guard<std::mutex> lock(gGlobalMu);
    auto it = gDevices.find(dev);
    return (it != gDevices.end()) ? it->second : nullptr;
}

DeviceState* deviceOfQueue(VkQueue q) {
    std::lock_guard<std::mutex> lock(gGlobalMu);
    auto it = gQueueToDevice.find(q);
    if (it != gQueueToDevice.end()) {
        auto dit = gDevices.find(it->second);
        if (dit != gDevices.end()) return dit->second;
    }
    if (gDevices.size() == 1) return gDevices.begin()->second;
    return nullptr;
}

CmdBufRecord* cmdRecordOf(VkCommandBuffer cb, bool createIfMissing = false) {
    std::lock_guard<std::mutex> lock(gGlobalMu);
    if (gIgnoredCmds.count(cb)) return nullptr;
    auto it = gCmds.find(cb);
    if (it != gCmds.end()) return it->second;
    if (!createIfMissing) return nullptr;
    auto* rec = new CmdBufRecord();
    if (gDevices.size() == 1) rec->device = gDevices.begin()->first;
    gCmds[cb] = rec;
    return rec;
}

DeviceState* deviceOfCmd(CmdBufRecord* rec) {
    if (!rec) return nullptr;
    std::lock_guard<std::mutex> lock(gGlobalMu);
    if (rec->device != VK_NULL_HANDLE) {
        auto it = gDevices.find(rec->device);
        if (it != gDevices.end()) return it->second;
    }
    if (gDevices.size() == 1) return gDevices.begin()->second;
    return nullptr;
}

template <typename T>
void loadFn(VkDevice dev, PFN_vkGetDeviceProcAddr gipa, const char* name, T& out) {
    out = reinterpret_cast<T>(gipa(dev, name));
}

bool isDepthFmt(VkFormat fmt) {
    return framefx::lapis::IsDepthFormat(fmt);
}

VkImageAspectFlags depthAspectMask(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_D16_UNORM_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        default:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
    }
}

bool shouldPromoteDepthStore() {
    const bool want = (afme::config().depthFx.load(std::memory_order_relaxed) > 0) ||
                      (afme::config().sgsrMode.load(std::memory_order_relaxed) == 2);
    if (!want) return false;
    return shark::safety::arm(afme::processName(), shark::safety::Feature::kDepth);
}

uint32_t findMemType(const VkPhysicalDeviceMemoryProperties& props,
                     uint32_t typeBits, VkMemoryPropertyFlags required) {
    // Prefer non-lazy, non-protected memory matching required flags
    const VkMemoryPropertyFlags forbidden =
            VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT;
    for (uint32_t i = 0; i < props.memoryTypeCount; i++) {
        if ((typeBits & (1u << i)) == 0) continue;
        const VkMemoryPropertyFlags f = props.memoryTypes[i].propertyFlags;
        if ((f & required) == required && (f & forbidden) == 0) return i;
    }
    for (uint32_t i = 0; i < props.memoryTypeCount; i++) {
        if ((typeBits & (1u << i)) == 0) continue;
        const VkMemoryPropertyFlags f = props.memoryTypes[i].propertyFlags;
        if ((f & forbidden) == 0) return i;
    }
    return UINT32_MAX;
}

// Callers hold ds->mu. Returns a pooled depth snapshot image matching (fmt, w, h, samples)
// so dynamic-resolution games (like GRID Autosport) never stall or reallocate mid-frame.
KeepImageSlot* getOrCreateKeepSlotLocked(DeviceState* ds, VkFormat fmt,
                                         uint32_t w, uint32_t h,
                                         VkSampleCountFlagBits samples) {
    if (!ds || !ds->hasMemProps || ds->device == VK_NULL_HANDLE ||
        !ds->fn.CreateImage || !ds->fn.GetImageMemoryRequirements ||
        !ds->fn.AllocateMemory || !ds->fn.BindImageMemory) {
        return nullptr;
    }
    for (auto& slot : ds->keepDepth.pool) {
        if (slot.format == fmt && slot.width == w && slot.height == h &&
            slot.samples == samples && slot.image != VK_NULL_HANDLE) {
            return &slot;
        }
    }
    if (ds->keepDepth.pool.size() >= 8) {
        return nullptr;
    }

    VkImageCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = samples;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage img = VK_NULL_HANDLE;
    if (ds->fn.CreateImage(ds->device, &ci, nullptr, &img) != VK_SUCCESS ||
        img == VK_NULL_HANDLE) {
        return nullptr;
    }
    VkMemoryRequirements req = {};
    ds->fn.GetImageMemoryRequirements(ds->device, img, &req);
    const uint32_t memType = findMemType(ds->memProps, req.memoryTypeBits,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memType == UINT32_MAX) {
        if (ds->fn.DestroyImage) ds->fn.DestroyImage(ds->device, img, nullptr);
        return nullptr;
    }
    VkMemoryAllocateInfo ai = {};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memType;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (ds->fn.AllocateMemory(ds->device, &ai, nullptr, &mem) != VK_SUCCESS ||
        mem == VK_NULL_HANDLE) {
        if (ds->fn.DestroyImage) ds->fn.DestroyImage(ds->device, img, nullptr);
        return nullptr;
    }
    if (ds->fn.BindImageMemory(ds->device, img, mem, 0) != VK_SUCCESS) {
        if (ds->fn.FreeMemory) ds->fn.FreeMemory(ds->device, mem, nullptr);
        if (ds->fn.DestroyImage) ds->fn.DestroyImage(ds->device, img, nullptr);
        return nullptr;
    }

    KeepImageSlot slot;
    slot.image = img;
    slot.memory = mem;
    slot.format = fmt;
    slot.width = w;
    slot.height = h;
    slot.samples = samples;
    slot.hasWritten = false;
    ds->keepDepth.pool.push_back(slot);
    ALOGI("AFME-LAPIS: created keepDepth snapshot slot #%zu (%ux%u fmt=%d samples=%u)",
          ds->keepDepth.pool.size(), w, h, (int)fmt, (uint32_t)samples);
    return &ds->keepDepth.pool.back();
}

void maybeRecordKeepDepth(VkCommandBuffer cb, CmdBufRecord* rec, DeviceState* ds,
                          uint64_t rpHandle, ImageId depthId, VkImageLayout depthLayout) {
    if (!rec || rec->isSecondary || !ds || rpHandle == 0 || depthId == 0 ||
        depthLayout == VK_IMAGE_LAYOUT_UNDEFINED || !ds->fn.CmdCopyImage ||
        !ds->fn.CmdPipelineBarrier || !shouldPromoteDepthStore()) {
        return;
    }

    VkImage srcImg = VK_NULL_HANDLE;
    VkImage dstImg = VK_NULL_HANDLE;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t w = 0, h = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageLayout dstOldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    {
        std::lock_guard<std::mutex> lock(ds->mu);
        if (!ds->keepDepth.armed ||
            reinterpret_cast<uint64_t>(ds->keepDepth.pass) != rpHandle ||
            ds->keepDepth.srcId != depthId) {
            return;
        }
        auto it = ds->idToImg.find(depthId);
        if (it == ds->idToImg.end() || it->second.handle == VK_NULL_HANDLE ||
            it->second.samples > VK_SAMPLE_COUNT_4_BIT ||
            !(it->second.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
            it->second.width == 0 || it->second.height == 0) {
            return;
        }
        KeepImageSlot* slot = getOrCreateKeepSlotLocked(ds, it->second.format,
                                                        it->second.width, it->second.height,
                                                        it->second.samples);
        if (!slot) return;
        srcImg = it->second.handle;
        dstImg = slot->image;
        fmt = slot->format;
        w = slot->width;
        h = slot->height;
        samples = slot->samples;
        dstOldLayout = slot->hasWritten ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                        : VK_IMAGE_LAYOUT_UNDEFINED;
        slot->hasWritten = true;
    }

    const VkImageAspectFlags aspect = depthAspectMask(fmt);
    VkImageMemoryBarrier pre[2] = {};
    pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    pre[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    pre[0].oldLayout = depthLayout;
    pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    pre[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[0].image = srcImg;
    pre[0].subresourceRange = {aspect, 0, 1, 0, 1};

    pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    pre[1].srcAccessMask = (dstOldLayout == VK_IMAGE_LAYOUT_UNDEFINED)
                                   ? 0
                                   : VK_ACCESS_SHADER_READ_BIT;
    pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    pre[1].oldLayout = dstOldLayout;
    pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    pre[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[1].image = dstImg;
    pre[1].subresourceRange = {aspect, 0, 1, 0, 1};

    ds->fn.CmdPipelineBarrier(
            cb,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr, 2, pre);

    VkImageCopy region = {};
    region.srcSubresource = {aspect, 0, 0, 1};
    region.dstSubresource = {aspect, 0, 0, 1};
    region.extent = {w, h, 1};
    ds->fn.CmdCopyImage(cb, srcImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        dstImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    VkImageMemoryBarrier post[2] = {};
    post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    post[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT;
    post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    post[0].newLayout = depthLayout;
    post[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post[0].image = srcImg;
    post[0].subresourceRange = {aspect, 0, 1, 0, 1};

    post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    post[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post[1].image = dstImg;
    post[1].subresourceRange = {aspect, 0, 1, 0, 1};

    ds->fn.CmdPipelineBarrier(
            cb,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 2, post);

    rec->capturedKeepDepthImg = dstImg;
    rec->capturedKeepDepthSrcId = depthId;
    rec->capturedKeepDepthFmt = fmt;
    rec->capturedKeepDepthW = w;
    rec->capturedKeepDepthH = h;
    rec->capturedKeepDepthSamples = samples;
}

void addUniqueRead(std::vector<ImageId>& reads, ImageId id) {
    if (id == 0) return;
    if (std::find(reads.begin(), reads.end(), id) == reads.end()) {
        reads.push_back(id);
    }
}

void finishActivePass(CmdBufRecord* rec, DeviceState* ds) {
    if (!rec || !rec->inPass) return;
    Step st;
    st.isPass = true;
    st.pass = std::move(rec->activePass);
    rec->steps.push_back(std::move(st));

    if (ds && !rec->activeAttachIds.empty()) {
        std::lock_guard<std::mutex> dlock(ds->mu);
        const size_t n = std::min(rec->activeAttachIds.size(), rec->activeFinalLayouts.size());
        for (size_t i = 0; i < n; i++) {
            if (rec->activeFinalLayouts[i] == VK_IMAGE_LAYOUT_UNDEFINED) continue;
            auto it = ds->idToImg.find(rec->activeAttachIds[i]);
            if (it != ds->idToImg.end() && it->second.handle != VK_NULL_HANDLE) {
                rec->layoutEnd[it->second.handle] = rec->activeFinalLayouts[i];
            }
        }
    }
    rec->activePass = Pass{};
    rec->activeFinalLayouts.clear();
    rec->activeAttachIds.clear();
    rec->inPass = false;
    rec->hasViewport = false;
}

// ─── Intercepted Vulkan Entry Points ────────────────────────────────────────

VKAPI_ATTR VkResult VKAPI_CALL hook_vkAllocateMemory(
        VkDevice device, const VkMemoryAllocateInfo* pAllocateInfo,
        const VkAllocationCallbacks* pAllocator, VkDeviceMemory* pMemory) {
    DeviceState* ds = deviceOf(device);
    if (!ds || !ds->fn.AllocateMemory) return VK_ERROR_INITIALIZATION_FAILED;

    // [SHARK-PATCH] Phase 16C: If we stripped TRANSIENT_ATTACHMENT_BIT from a 1x depth
    // image, ensure any plain LAZILY_ALLOCATED memory allocation falls back to regular
    // DEVICE_LOCAL memory so vkBindImageMemory stays 100% spec-compliant on Adreno.
    if (ds->hasMemProps && ds->strippedTransientDepth &&
        ds->deviceLocalMemType != UINT32_MAX &&
        pAllocateInfo && pAllocateInfo->pNext == nullptr &&
        pAllocateInfo->memoryTypeIndex < ds->memProps.memoryTypeCount) {
        const VkMemoryPropertyFlags flags =
                ds->memProps.memoryTypes[pAllocateInfo->memoryTypeIndex].propertyFlags;
        if ((flags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) != 0) {
            VkMemoryAllocateInfo mod = *pAllocateInfo;
            mod.memoryTypeIndex = ds->deviceLocalMemType;
            VkResult r = ds->fn.AllocateMemory(device, &mod, pAllocator, pMemory);
            if (r == VK_SUCCESS) return r;
        }
    }
    return ds->fn.AllocateMemory(device, pAllocateInfo, pAllocator, pMemory);
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateImage(
        VkDevice device, const VkImageCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator, VkImage* pImage) {
    DeviceState* ds = deviceOf(device);
    if (!ds || !ds->fn.CreateImage) return VK_ERROR_INITIALIZATION_FAILED;

    bool modifiedUsage = false;
    bool strippedTransient = false;
    VkImageCreateInfo modInfo = {};
    const VkImageCreateInfo* useInfo = pCreateInfo;
    if (pCreateInfo && pCreateInfo->imageType == VK_IMAGE_TYPE_2D) {
        const bool isTransient =
                (pCreateInfo->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0;
        if (!isTransient &&
            pCreateInfo->samples == VK_SAMPLE_COUNT_1_BIT &&
            (pCreateInfo->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
            !(pCreateInfo->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
            modInfo = *pCreateInfo;
            modInfo.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            useInfo = &modInfo;
            modifiedUsage = true;
        } else if (isDepthFmt(pCreateInfo->format) &&
                   pCreateInfo->samples <= VK_SAMPLE_COUNT_4_BIT &&
                   (pCreateInfo->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
            // [SHARK-PATCH] Phase 16C: Enable SAMPLED_BIT + TRANSFER_SRC_BIT on 1x/2x/4x
            // depth images so DepthBlitter (sampler2D or sampler2DMS) and keepDepth work
            // seamlessly on both non-MSAA and 4x MSAA titles (e.g. GRID Autosport).
            const VkImageUsageFlags needBits =
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            if (!isTransient && (pCreateInfo->usage & needBits) != needBits) {
                modInfo = *pCreateInfo;
                modInfo.usage |= needBits;
                useInfo = &modInfo;
                modifiedUsage = true;
            } else if (isTransient && shouldPromoteDepthStore()) {
                modInfo = *pCreateInfo;
                modInfo.usage &= ~VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
                modInfo.usage |= needBits;
                useInfo = &modInfo;
                modifiedUsage = true;
                strippedTransient = true;
            }
        }
    }

    VkResult res = ds->fn.CreateImage(device, useInfo, pAllocator, pImage);
    if (res != VK_SUCCESS && modifiedUsage) {
        // Fallback: retry unmodified so we never break an exotic driver format
        modifiedUsage = false;
        strippedTransient = false;
        res = ds->fn.CreateImage(device, pCreateInfo, pAllocator, pImage);
    }

    if (res == VK_SUCCESS && pImage && *pImage != VK_NULL_HANDLE && pCreateInfo) {
        const VkImageUsageFlags finalUsage = modifiedUsage ? modInfo.usage : pCreateInfo->usage;
        std::lock_guard<std::mutex> lock(ds->mu);
        if (strippedTransient) {
            ds->strippedTransientDepth = true;
        }
        ImageId id = ds->nextId++;
        ImageRecord rec;
        rec.id = id;
        rec.handle = *pImage;
        rec.format = pCreateInfo->format;
        rec.width = pCreateInfo->extent.width;
        rec.height = pCreateInfo->extent.height;
        rec.samples = pCreateInfo->samples;
        rec.usage = finalUsage;
        rec.swapchain = false;
        rec.canTransferSrc = (finalUsage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
        rec.canSampleDepth = isDepthFmt(pCreateInfo->format) &&
                             (finalUsage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0 &&
                             !(finalUsage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT);
        rec.layout = pCreateInfo->initialLayout;
        ds->imgToId[*pImage] = id;
        ds->idToImg[id] = rec;
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL hook_vkDestroyImage(
        VkDevice device, VkImage image, const VkAllocationCallbacks* pAllocator) {
    if (image != VK_NULL_HANDLE) {
        shark::vk_depth::notifyImageDestroyed(device, image);
    }
    DeviceState* ds = deviceOf(device);
    if (ds && image != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(ds->mu);
        auto it = ds->imgToId.find(image);
        if (it != ds->imgToId.end()) {
            ds->idToImg.erase(it->second);
            ds->imgToId.erase(it);
        }
    }
    if (ds && ds->fn.DestroyImage) ds->fn.DestroyImage(device, image, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateImageView(
        VkDevice device, const VkImageViewCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator, VkImageView* pView) {
    DeviceState* ds = deviceOf(device);
    if (!ds || !ds->fn.CreateImageView) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = ds->fn.CreateImageView(device, pCreateInfo, pAllocator, pView);
    if (res == VK_SUCCESS && pView && *pView != VK_NULL_HANDLE && pCreateInfo) {
        std::lock_guard<std::mutex> lock(ds->mu);
        auto it = ds->imgToId.find(pCreateInfo->image);
        if (it != ds->imgToId.end()) {
            ds->viewToId[*pView] = it->second;
        }
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL hook_vkDestroyImageView(
        VkDevice device, VkImageView imageView, const VkAllocationCallbacks* pAllocator) {
    DeviceState* ds = deviceOf(device);
    if (ds && imageView != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(ds->mu);
        ds->viewToId.erase(imageView);
    }
    if (ds && ds->fn.DestroyImageView) ds->fn.DestroyImageView(device, imageView, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateRenderPass(
        VkDevice device, const VkRenderPassCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    DeviceState* ds = deviceOf(device);
    if (!ds || !ds->fn.CreateRenderPass) return VK_ERROR_INITIALIZATION_FAILED;

    // [SHARK-PATCH] Phase 16C: Promote 1x MSAA depth DONT_CARE -> STORE when Depth FX / SGSR2
    // is active (unlocks tier=2 -> tier=1 depth capture in games like GRID Autosport).
    std::vector<VkAttachmentDescription> modAtts;
    VkRenderPassCreateInfo modInfo = {};
    const VkRenderPassCreateInfo* useInfo = pCreateInfo;
    bool promoted = false;
    if (pCreateInfo && pCreateInfo->pAttachments && pCreateInfo->attachmentCount > 0 &&
        shouldPromoteDepthStore()) {
        for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
            const auto& a = pCreateInfo->pAttachments[i];
            if (isDepthFmt(a.format) && a.samples <= VK_SAMPLE_COUNT_4_BIT &&
                a.storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
                a.finalLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
                if (!promoted) {
                    modAtts.assign(pCreateInfo->pAttachments,
                                   pCreateInfo->pAttachments + pCreateInfo->attachmentCount);
                    modInfo = *pCreateInfo;
                    modInfo.pAttachments = modAtts.data();
                    useInfo = &modInfo;
                    promoted = true;
                }
                modAtts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
        }
    }

    VkResult res = ds->fn.CreateRenderPass(device, useInfo, pAllocator, pRenderPass);
    if (res != VK_SUCCESS && promoted) {
        promoted = false;
        useInfo = pCreateInfo;
        res = ds->fn.CreateRenderPass(device, pCreateInfo, pAllocator, pRenderPass);
    }
    if (res == VK_SUCCESS && pRenderPass && *pRenderPass != VK_NULL_HANDLE && useInfo) {
        RenderPassDesc desc;
        desc.attachments.reserve(useInfo->attachmentCount);
        for (uint32_t i = 0; i < useInfo->attachmentCount; i++) {
            const auto& a = useInfo->pAttachments[i];
            desc.attachments.push_back({a.format, a.loadOp, a.storeOp, a.finalLayout, a.samples});
        }
        std::lock_guard<std::mutex> lock(ds->mu);
        ds->renderPasses[*pRenderPass] = std::move(desc);
    }
    return res;
}

template <typename Fn>
VkResult handleCreateRenderPass2(VkDevice device, const VkRenderPassCreateInfo2* pCreateInfo,
                                 const VkAllocationCallbacks* pAllocator,
                                 VkRenderPass* pRenderPass, Fn fn) {
    DeviceState* ds = deviceOf(device);
    if (!ds || !fn) return VK_ERROR_INITIALIZATION_FAILED;

    std::vector<VkAttachmentDescription2> modAtts;
    VkRenderPassCreateInfo2 modInfo = {};
    const VkRenderPassCreateInfo2* useInfo = pCreateInfo;
    bool promoted = false;
    if (pCreateInfo && pCreateInfo->pAttachments && pCreateInfo->attachmentCount > 0 &&
        shouldPromoteDepthStore()) {
        for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
            const auto& a = pCreateInfo->pAttachments[i];
            if (isDepthFmt(a.format) && a.samples <= VK_SAMPLE_COUNT_4_BIT &&
                a.storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
                a.finalLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
                if (!promoted) {
                    modAtts.assign(pCreateInfo->pAttachments,
                                   pCreateInfo->pAttachments + pCreateInfo->attachmentCount);
                    modInfo = *pCreateInfo;
                    modInfo.pAttachments = modAtts.data();
                    useInfo = &modInfo;
                    promoted = true;
                }
                modAtts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
        }
    }

    VkResult res = fn(device, useInfo, pAllocator, pRenderPass);
    if (res != VK_SUCCESS && promoted) {
        promoted = false;
        useInfo = pCreateInfo;
        res = fn(device, pCreateInfo, pAllocator, pRenderPass);
    }
    if (res == VK_SUCCESS && pRenderPass && *pRenderPass != VK_NULL_HANDLE && useInfo) {
        RenderPassDesc desc;
        desc.attachments.reserve(useInfo->attachmentCount);
        for (uint32_t i = 0; i < useInfo->attachmentCount; i++) {
            const auto& a = useInfo->pAttachments[i];
            desc.attachments.push_back({a.format, a.loadOp, a.storeOp, a.finalLayout, a.samples});
        }
        std::lock_guard<std::mutex> lock(ds->mu);
        ds->renderPasses[*pRenderPass] = std::move(desc);
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateRenderPass2(
        VkDevice device, const VkRenderPassCreateInfo2* pCreateInfo,
        const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    DeviceState* ds = deviceOf(device);
    return handleCreateRenderPass2(device, pCreateInfo, pAllocator, pRenderPass,
                                   ds ? ds->fn.CreateRenderPass2 : nullptr);
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateRenderPass2KHR(
        VkDevice device, const VkRenderPassCreateInfo2* pCreateInfo,
        const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    DeviceState* ds = deviceOf(device);
    return handleCreateRenderPass2(device, pCreateInfo, pAllocator, pRenderPass,
                                   ds ? ds->fn.CreateRenderPass2KHR : nullptr);
}

VKAPI_ATTR void VKAPI_CALL hook_vkDestroyRenderPass(
        VkDevice device, VkRenderPass renderPass, const VkAllocationCallbacks* pAllocator) {
    DeviceState* ds = deviceOf(device);
    if (ds && renderPass != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(ds->mu);
        ds->renderPasses.erase(renderPass);
    }
    if (ds && ds->fn.DestroyRenderPass) ds->fn.DestroyRenderPass(device, renderPass, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateFramebuffer(
        VkDevice device, const VkFramebufferCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator, VkFramebuffer* pFramebuffer) {
    DeviceState* ds = deviceOf(device);
    if (!ds || !ds->fn.CreateFramebuffer) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = ds->fn.CreateFramebuffer(device, pCreateInfo, pAllocator, pFramebuffer);
    if (res == VK_SUCCESS && pFramebuffer && *pFramebuffer != VK_NULL_HANDLE && pCreateInfo) {
        std::lock_guard<std::mutex> lock(ds->mu);
        FramebufferDesc fb;
        fb.width = pCreateInfo->width;
        fb.height = pCreateInfo->height;
        if (!(pCreateInfo->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) && pCreateInfo->pAttachments) {
            fb.attachments.reserve(pCreateInfo->attachmentCount);
            for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
                auto vit = ds->viewToId.find(pCreateInfo->pAttachments[i]);
                fb.attachments.push_back(vit != ds->viewToId.end() ? vit->second : 0);
            }
        }
        ds->framebuffers[*pFramebuffer] = std::move(fb);
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL hook_vkDestroyFramebuffer(
        VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* pAllocator) {
    DeviceState* ds = deviceOf(device);
    if (ds && framebuffer != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(ds->mu);
        ds->framebuffers.erase(framebuffer);
    }
    if (ds && ds->fn.DestroyFramebuffer) ds->fn.DestroyFramebuffer(device, framebuffer, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateGraphicsPipelines(
        VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
        const VkGraphicsPipelineCreateInfo* pCreateInfos,
        const VkAllocationCallbacks* pAllocator, VkPipeline* pPipelines) {
    DeviceState* ds = deviceOf(device);
    if (!ds || !ds->fn.CreateGraphicsPipelines) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = ds->fn.CreateGraphicsPipelines(device, pipelineCache, createInfoCount,
                                                  pCreateInfos, pAllocator, pPipelines);
    if (pCreateInfos && pPipelines) {
        std::lock_guard<std::mutex> lock(ds->mu);
        for (uint32_t i = 0; i < createInfoCount; i++) {
            if (pPipelines[i] == VK_NULL_HANDLE) continue;
            const auto* dsState = pCreateInfos[i].pDepthStencilState;
            const bool dw = dsState && (dsState->depthWriteEnable == VK_TRUE);
            ds->pipeDepthWrite[pPipelines[i]] = dw;
        }
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL hook_vkDestroyPipeline(
        VkDevice device, VkPipeline pipeline, const VkAllocationCallbacks* pAllocator) {
    DeviceState* ds = deviceOf(device);
    if (ds && pipeline != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(ds->mu);
        ds->pipeDepthWrite.erase(pipeline);
    }
    if (ds && ds->fn.DestroyPipeline) ds->fn.DestroyPipeline(device, pipeline, pAllocator);
}

VKAPI_ATTR void VKAPI_CALL hook_vkUpdateDescriptorSets(
        VkDevice device, uint32_t descriptorWriteCount, const VkWriteDescriptorSet* pDescriptorWrites,
        uint32_t descriptorCopyCount, const VkCopyDescriptorSet* pDescriptorCopies) {
    DeviceState* ds = deviceOf(device);
    if (ds && ds->fn.UpdateDescriptorSets) {
        ds->fn.UpdateDescriptorSets(device, descriptorWriteCount, pDescriptorWrites,
                                    descriptorCopyCount, pDescriptorCopies);
    }
    if (!ds || (!pDescriptorWrites && !pDescriptorCopies)) return;
    std::lock_guard<std::mutex> lock(ds->mu);
    for (uint32_t i = 0; pDescriptorWrites && i < descriptorWriteCount; i++) {
        const auto& w = pDescriptorWrites[i];
        if (!w.pImageInfo) continue;
        if (w.descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
            w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
            w.descriptorType != VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT &&
            w.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
            continue;
        }
        auto& slotMap = ds->descReads[w.dstSet];
        for (uint32_t j = 0; j < w.descriptorCount; j++) {
            const uint64_t slotKey = (static_cast<uint64_t>(w.dstBinding) << 32) |
                                     static_cast<uint64_t>(w.dstArrayElement + j);
            VkImageView iv = w.pImageInfo[j].imageView;
            if (iv == VK_NULL_HANDLE) {
                slotMap.erase(slotKey);
                continue;
            }
            auto vit = ds->viewToId.find(iv);
            if (vit != ds->viewToId.end() && vit->second != 0) {
                slotMap[slotKey] = vit->second;
            } else {
                slotMap.erase(slotKey);
            }
        }
    }
    for (uint32_t i = 0; pDescriptorCopies && i < descriptorCopyCount; i++) {
        const auto& c = pDescriptorCopies[i];
        auto sit = ds->descReads.find(c.srcSet);
        auto& dstMap = ds->descReads[c.dstSet];
        for (uint32_t j = 0; j < c.descriptorCount; j++) {
            const uint64_t srcKey = (static_cast<uint64_t>(c.srcBinding) << 32) |
                                    static_cast<uint64_t>(c.srcArrayElement + j);
            const uint64_t dstKey = (static_cast<uint64_t>(c.dstBinding) << 32) |
                                    static_cast<uint64_t>(c.dstArrayElement + j);
            if (sit != ds->descReads.end()) {
                auto kit = sit->second.find(srcKey);
                if (kit != sit->second.end()) {
                    dstMap[dstKey] = kit->second;
                } else {
                    dstMap.erase(dstKey);
                }
            } else {
                dstMap.erase(dstKey);
            }
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkFreeDescriptorSets(
        VkDevice device, VkDescriptorPool descriptorPool, uint32_t descriptorSetCount,
        const VkDescriptorSet* pDescriptorSets) {
    DeviceState* ds = deviceOf(device);
    if (ds && pDescriptorSets) {
        std::lock_guard<std::mutex> lock(ds->mu);
        for (uint32_t i = 0; i < descriptorSetCount; i++) {
            ds->descReads.erase(pDescriptorSets[i]);
        }
    }
    return (ds && ds->fn.FreeDescriptorSets)
                   ? ds->fn.FreeDescriptorSets(device, descriptorPool, descriptorSetCount, pDescriptorSets)
                   : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkResetDescriptorPool(
        VkDevice device, VkDescriptorPool descriptorPool, VkDescriptorPoolResetFlags flags) {
    DeviceState* ds = deviceOf(device);
    if (ds) {
        std::lock_guard<std::mutex> lock(ds->mu);
        auto it = ds->poolSets.find(descriptorPool);
        if (it != ds->poolSets.end()) {
            for (VkDescriptorSet s : it->second) ds->descReads.erase(s);
            it->second.clear();
        }
    }
    return (ds && ds->fn.ResetDescriptorPool)
                   ? ds->fn.ResetDescriptorPool(device, descriptorPool, flags)
                   : VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL hook_vkDestroyDescriptorPool(
        VkDevice device, VkDescriptorPool descriptorPool, const VkAllocationCallbacks* pAllocator) {
    DeviceState* ds = deviceOf(device);
    if (ds) {
        std::lock_guard<std::mutex> lock(ds->mu);
        auto it = ds->poolSets.find(descriptorPool);
        if (it != ds->poolSets.end()) {
            for (VkDescriptorSet s : it->second) ds->descReads.erase(s);
            ds->poolSets.erase(it);
        }
    }
    if (ds && ds->fn.DestroyDescriptorPool) {
        ds->fn.DestroyDescriptorPool(device, descriptorPool, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkAllocateCommandBuffers(
        VkDevice device, const VkCommandBufferAllocateInfo* pAllocateInfo,
        VkCommandBuffer* pCommandBuffers) {
    DeviceState* ds = deviceOf(device);
    if (!ds || !ds->fn.AllocateCommandBuffers) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = ds->fn.AllocateCommandBuffers(device, pAllocateInfo, pCommandBuffers);
    if (res == VK_SUCCESS && pAllocateInfo && pCommandBuffers) {
        std::lock_guard<std::mutex> lock(gGlobalMu);
        for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; i++) {
            auto* rec = new CmdBufRecord();
            rec->device = device;
            rec->allocatedSecondary = (pAllocateInfo->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY);
            auto it = gCmds.find(pCommandBuffers[i]);
            if (it != gCmds.end()) delete it->second;
            gCmds[pCommandBuffers[i]] = rec;
        }
        std::lock_guard<std::mutex> dlock(ds->mu);
        auto& vec = ds->poolCmds[pAllocateInfo->commandPool];
        for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; i++) {
            vec.push_back(pCommandBuffers[i]);
        }
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL hook_vkFreeCommandBuffers(
        VkDevice device, VkCommandPool commandPool, uint32_t commandBufferCount,
        const VkCommandBuffer* pCommandBuffers) {
    DeviceState* ds = deviceOf(device);
    if (pCommandBuffers) {
        std::lock_guard<std::mutex> lock(gGlobalMu);
        for (uint32_t i = 0; i < commandBufferCount; i++) {
            gIgnoredCmds.erase(pCommandBuffers[i]);
            auto it = gCmds.find(pCommandBuffers[i]);
            if (it != gCmds.end()) {
                delete it->second;
                gCmds.erase(it);
            }
        }
    }
    if (ds && ds->fn.FreeCommandBuffers) {
        ds->fn.FreeCommandBuffers(device, commandPool, commandBufferCount, pCommandBuffers);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkResetCommandPool(
        VkDevice device, VkCommandPool commandPool, VkCommandPoolResetFlags flags) {
    DeviceState* ds = deviceOf(device);
    if (ds) {
        std::vector<VkCommandBuffer> cbs;
        {
            std::lock_guard<std::mutex> dlock(ds->mu);
            auto it = ds->poolCmds.find(commandPool);
            if (it != ds->poolCmds.end()) cbs = it->second;
        }
        std::lock_guard<std::mutex> lock(gGlobalMu);
        for (VkCommandBuffer cb : cbs) {
            auto it = gCmds.find(cb);
            if (it != gCmds.end()) {
                it->second->steps.clear();
                it->second->layoutEnd.clear();
                it->second->inPass = false;
                it->second->capturedKeepDepthImg = VK_NULL_HANDLE;
            }
        }
    }
    return (ds && ds->fn.ResetCommandPool)
                   ? ds->fn.ResetCommandPool(device, commandPool, flags)
                   : VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL hook_vkDestroyCommandPool(
        VkDevice device, VkCommandPool commandPool, const VkAllocationCallbacks* pAllocator) {
    DeviceState* ds = deviceOf(device);
    if (ds) {
        std::vector<VkCommandBuffer> cbs;
        {
            std::lock_guard<std::mutex> dlock(ds->mu);
            auto it = ds->poolCmds.find(commandPool);
            if (it != ds->poolCmds.end()) {
                cbs = std::move(it->second);
                ds->poolCmds.erase(it);
            }
        }
        std::lock_guard<std::mutex> lock(gGlobalMu);
        for (VkCommandBuffer cb : cbs) {
            gIgnoredCmds.erase(cb);
            auto it = gCmds.find(cb);
            if (it != gCmds.end()) {
                delete it->second;
                gCmds.erase(it);
            }
        }
    }
    if (ds && ds->fn.DestroyCommandPool) {
        ds->fn.DestroyCommandPool(device, commandPool, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkBeginCommandBuffer(
        VkCommandBuffer commandBuffer, const VkCommandBufferBeginInfo* pBeginInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, true);
    DeviceState* ds = deviceOfCmd(rec);
    if (rec) {
        rec->steps.clear();
        rec->layoutEnd.clear();
        rec->inPass = false;
        rec->activePass = Pass{};
        rec->activeDepthWrite = false;
        rec->hasViewport = false;
        rec->capturedKeepDepthImg = VK_NULL_HANDLE;
        rec->isSecondary = rec->allocatedSecondary ||
                           (pBeginInfo && (pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT));
    }
    if (!ds) {
        std::lock_guard<std::mutex> lock(gGlobalMu);
        if (!gDevices.empty()) ds = gDevices.begin()->second;
    }
    return (ds && ds->fn.BeginCommandBuffer)
                   ? ds->fn.BeginCommandBuffer(commandBuffer, pBeginInfo)
                   : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkResetCommandBuffer(
        VkCommandBuffer commandBuffer, VkCommandBufferResetFlags flags) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (rec) {
        rec->steps.clear();
        rec->layoutEnd.clear();
        rec->inPass = false;
        rec->capturedKeepDepthImg = VK_NULL_HANDLE;
    }
    if (!ds) {
        std::lock_guard<std::mutex> lock(gGlobalMu);
        if (!gDevices.empty()) ds = gDevices.begin()->second;
    }
    return (ds && ds->fn.ResetCommandBuffer)
                   ? ds->fn.ResetCommandBuffer(commandBuffer, flags)
                   : VK_SUCCESS;
}

void recordBeginRenderPass(CmdBufRecord* rec, DeviceState* ds,
                           const VkRenderPassBeginInfo* info) {
    if (!rec || !ds || !info) return;
    finishActivePass(rec, ds);

    Pass pass;
    pass.dynamic = false;
    pass.renderPass = reinterpret_cast<uint64_t>(info->renderPass);
    pass.width = info->renderArea.extent.width;
    pass.height = info->renderArea.extent.height;

    std::vector<ImageId> attachIds;
    std::vector<VkImageLayout> finalLayouts;

    // Support VK_KHR_imageless_framebuffer if attached via pNext
    const VkRenderPassAttachmentBeginInfo* imageless = nullptr;
    for (const auto* next = reinterpret_cast<const VkBaseInStructure*>(info->pNext);
         next; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO) {
            imageless = reinterpret_cast<const VkRenderPassAttachmentBeginInfo*>(next);
            break;
        }
    }

    {
        std::lock_guard<std::mutex> lock(ds->mu);
        auto rpit = ds->renderPasses.find(info->renderPass);
        auto fbit = ds->framebuffers.find(info->framebuffer);
        if (fbit != ds->framebuffers.end()) {
            if (pass.width == 0) pass.width = fbit->second.width;
            if (pass.height == 0) pass.height = fbit->second.height;
            attachIds = fbit->second.attachments;
        }
        if (imageless && imageless->pAttachments) {
            attachIds.clear();
            attachIds.reserve(imageless->attachmentCount);
            for (uint32_t i = 0; i < imageless->attachmentCount; i++) {
                auto vit = ds->viewToId.find(imageless->pAttachments[i]);
                attachIds.push_back(vit != ds->viewToId.end() ? vit->second : 0);
            }
        }
        if (rpit != ds->renderPasses.end()) {
            const auto& atts = rpit->second.attachments;
            finalLayouts.reserve(atts.size());
            for (uint32_t i = 0; i < atts.size(); i++) {
                const auto& a = atts[i];
                const ImageId imgId = (i < attachIds.size()) ? attachIds[i] : 0;
                finalLayouts.push_back(a.finalLayout);
                Target t;
                t.image = imgId;
                t.format = a.format;
                t.load = a.loadOp;
                t.store = a.storeOp;
                t.final = a.finalLayout;
                t.samples = a.samples;
                t.attachment = i;
                if (isDepthFmt(a.format)) {
                    if (!pass.hasDepth || a.samples > pass.depth.samples) {
                        pass.hasDepth = true;
                        pass.depth = t;
                        if (a.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
                            info->pClearValues && i < info->clearValueCount) {
                            pass.clearDepth = info->pClearValues[i].depthStencil.depth;
                        }
                    } else {
                        // Resolved single-sample depth attachment (e.g. MSAA resolve)
                        pass.colors.push_back(t);
                    }
                } else {
                    pass.colors.push_back(t);
                }
            }
        }
    }

    rec->activePass = std::move(pass);
    rec->activeAttachIds = std::move(attachIds);
    rec->activeFinalLayouts = std::move(finalLayouts);
    rec->inPass = true;
    rec->hasViewport = false;
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdBeginRenderPass(
        VkCommandBuffer commandBuffer, const VkRenderPassBeginInfo* pRenderPassBegin,
        VkSubpassContents contents) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    recordBeginRenderPass(rec, ds, pRenderPassBegin);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdBeginRenderPass) {
        ds->fn.CmdBeginRenderPass(commandBuffer, pRenderPassBegin, contents);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdBeginRenderPass2(
        VkCommandBuffer commandBuffer, const VkRenderPassBeginInfo* pRenderPassBegin,
        const VkSubpassBeginInfo* pSubpassBeginInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    recordBeginRenderPass(rec, ds, pRenderPassBegin);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdBeginRenderPass2) {
        ds->fn.CmdBeginRenderPass2(commandBuffer, pRenderPassBegin, pSubpassBeginInfo);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdBeginRenderPass2KHR(
        VkCommandBuffer commandBuffer, const VkRenderPassBeginInfo* pRenderPassBegin,
        const VkSubpassBeginInfo* pSubpassBeginInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    recordBeginRenderPass(rec, ds, pRenderPassBegin);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdBeginRenderPass2KHR) {
        ds->fn.CmdBeginRenderPass2KHR(commandBuffer, pRenderPassBegin, pSubpassBeginInfo);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdEndRenderPass(VkCommandBuffer commandBuffer) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    const uint64_t endRp = (rec && rec->inPass) ? rec->activePass.renderPass : 0;
    const ImageId endDepthId = (rec && rec->inPass && rec->activePass.hasDepth)
                                       ? rec->activePass.depth.image : 0;
    const VkImageLayout endDepthLayout = (rec && rec->inPass && rec->activePass.hasDepth)
                                                 ? rec->activePass.depth.final
                                                 : VK_IMAGE_LAYOUT_UNDEFINED;
    finishActivePass(rec, ds);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdEndRenderPass) ds->fn.CmdEndRenderPass(commandBuffer);
    maybeRecordKeepDepth(commandBuffer, rec, ds, endRp, endDepthId, endDepthLayout);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdEndRenderPass2(
        VkCommandBuffer commandBuffer, const VkSubpassEndInfo* pSubpassEndInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    const uint64_t endRp = (rec && rec->inPass) ? rec->activePass.renderPass : 0;
    const ImageId endDepthId = (rec && rec->inPass && rec->activePass.hasDepth)
                                       ? rec->activePass.depth.image : 0;
    const VkImageLayout endDepthLayout = (rec && rec->inPass && rec->activePass.hasDepth)
                                                 ? rec->activePass.depth.final
                                                 : VK_IMAGE_LAYOUT_UNDEFINED;
    finishActivePass(rec, ds);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdEndRenderPass2) ds->fn.CmdEndRenderPass2(commandBuffer, pSubpassEndInfo);
    maybeRecordKeepDepth(commandBuffer, rec, ds, endRp, endDepthId, endDepthLayout);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdEndRenderPass2KHR(
        VkCommandBuffer commandBuffer, const VkSubpassEndInfo* pSubpassEndInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    const uint64_t endRp = (rec && rec->inPass) ? rec->activePass.renderPass : 0;
    const ImageId endDepthId = (rec && rec->inPass && rec->activePass.hasDepth)
                                       ? rec->activePass.depth.image : 0;
    const VkImageLayout endDepthLayout = (rec && rec->inPass && rec->activePass.hasDepth)
                                                 ? rec->activePass.depth.final
                                                 : VK_IMAGE_LAYOUT_UNDEFINED;
    finishActivePass(rec, ds);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdEndRenderPass2KHR) ds->fn.CmdEndRenderPass2KHR(commandBuffer, pSubpassEndInfo);
    maybeRecordKeepDepth(commandBuffer, rec, ds, endRp, endDepthId, endDepthLayout);
}

void recordBeginRendering(CmdBufRecord* rec, DeviceState* ds,
                          const VkRenderingInfo* info) {
    if (!rec || !ds || !info) return;
    finishActivePass(rec, ds);

    Pass pass;
    pass.dynamic = true;
    pass.width = info->renderArea.extent.width;
    pass.height = info->renderArea.extent.height;

    std::lock_guard<std::mutex> lock(ds->mu);
    auto fillTarget = [&](const VkRenderingAttachmentInfo& att, uint32_t idx) -> Target {
        Target t;
        auto vit = ds->viewToId.find(att.imageView);
        if (vit != ds->viewToId.end()) {
            t.image = vit->second;
            auto iit = ds->idToImg.find(t.image);
            if (iit != ds->idToImg.end()) {
                t.format = iit->second.format;
                t.samples = iit->second.samples;
            }
        }
        t.load = att.loadOp;
        t.store = att.storeOp;
        t.final = att.imageLayout;
        t.attachment = idx;
        return t;
    };
    for (uint32_t i = 0; i < info->colorAttachmentCount; i++) {
        const auto& ca = info->pColorAttachments[i];
        if (ca.imageView == VK_NULL_HANDLE) continue;
        pass.colors.push_back(fillTarget(ca, i));
        if (ca.resolveImageView != VK_NULL_HANDLE) {
            Target rt;
            auto rvit = ds->viewToId.find(ca.resolveImageView);
            if (rvit != ds->viewToId.end()) {
                rt.image = rvit->second;
                auto iit = ds->idToImg.find(rt.image);
                if (iit != ds->idToImg.end()) {
                    rt.format = iit->second.format;
                    rt.samples = iit->second.samples;
                }
            }
            rt.load = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            rt.store = VK_ATTACHMENT_STORE_OP_STORE;
            rt.final = ca.resolveImageLayout;
            pass.colors.push_back(rt);
        }
    }
    if (info->pDepthAttachment && info->pDepthAttachment->imageView != VK_NULL_HANDLE) {
        pass.hasDepth = true;
        pass.depth = fillTarget(*info->pDepthAttachment, info->colorAttachmentCount);
        if (info->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            pass.clearDepth = info->pDepthAttachment->clearValue.depthStencil.depth;
        }
    }
    rec->activePass = std::move(pass);
    rec->inPass = true;
    rec->hasViewport = false;
}

template <typename Fn>
void handleBeginRendering(VkCommandBuffer commandBuffer, const VkRenderingInfo* pRenderingInfo, Fn fn) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    VkRenderingInfo modInfo = {};
    VkRenderingAttachmentInfo modDepth = {};
    const VkRenderingInfo* useInfo = pRenderingInfo;
    if (ds && pRenderingInfo && pRenderingInfo->pDepthAttachment &&
        pRenderingInfo->pDepthAttachment->imageView != VK_NULL_HANDLE &&
        pRenderingInfo->pDepthAttachment->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
        shouldPromoteDepthStore()) {
        std::lock_guard<std::mutex> lock(ds->mu);
        auto vit = ds->viewToId.find(pRenderingInfo->pDepthAttachment->imageView);
        if (vit != ds->viewToId.end()) {
            auto iit = ds->idToImg.find(vit->second);
            if (iit != ds->idToImg.end() && iit->second.canSampleDepth &&
                iit->second.samples <= VK_SAMPLE_COUNT_4_BIT) {
                modInfo = *pRenderingInfo;
                modDepth = *pRenderingInfo->pDepthAttachment;
                modDepth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                modInfo.pDepthAttachment = &modDepth;
                useInfo = &modInfo;
            }
        }
    }
    recordBeginRendering(rec, ds, useInfo);
    if (fn) fn(commandBuffer, useInfo);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdBeginRendering(
        VkCommandBuffer commandBuffer, const VkRenderingInfo* pRenderingInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    handleBeginRendering(commandBuffer, pRenderingInfo, ds ? ds->fn.CmdBeginRendering : nullptr);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdBeginRenderingKHR(
        VkCommandBuffer commandBuffer, const VkRenderingInfo* pRenderingInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    handleBeginRendering(commandBuffer, pRenderingInfo, ds ? ds->fn.CmdBeginRenderingKHR : nullptr);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdEndRendering(VkCommandBuffer commandBuffer) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    finishActivePass(rec, ds);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdEndRendering) ds->fn.CmdEndRendering(commandBuffer);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdEndRenderingKHR(VkCommandBuffer commandBuffer) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    finishActivePass(rec, ds);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdEndRenderingKHR) ds->fn.CmdEndRenderingKHR(commandBuffer);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdBindPipeline(
        VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipeline pipeline) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (rec && ds && pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        std::lock_guard<std::mutex> lock(ds->mu);
        auto it = ds->pipeDepthWrite.find(pipeline);
        rec->activeDepthWrite = (it != ds->pipeDepthWrite.end()) ? it->second : false;
    }
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdBindPipeline) ds->fn.CmdBindPipeline(commandBuffer, pipelineBindPoint, pipeline);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdBindDescriptorSets(
        VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
        VkPipelineLayout layout, uint32_t firstSet, uint32_t descriptorSetCount,
        const VkDescriptorSet* pDescriptorSets, uint32_t dynamicOffsetCount,
        const uint32_t* pDynamicOffsets) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (rec && ds && (rec->inPass || rec->isSecondary) &&
        pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS && pDescriptorSets) {
        std::lock_guard<std::mutex> lock(ds->mu);
        for (uint32_t i = 0; i < descriptorSetCount; i++) {
            auto it = ds->descReads.find(pDescriptorSets[i]);
            if (it != ds->descReads.end()) {
                for (const auto& kv : it->second) addUniqueRead(rec->activePass.reads, kv.second);
            }
        }
    }
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdBindDescriptorSets) {
        ds->fn.CmdBindDescriptorSets(commandBuffer, pipelineBindPoint, layout, firstSet,
                                     descriptorSetCount, pDescriptorSets,
                                     dynamicOffsetCount, pDynamicOffsets);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdPushDescriptorSetKHR(
        VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
        VkPipelineLayout layout, uint32_t set, uint32_t descriptorWriteCount,
        const VkWriteDescriptorSet* pDescriptorWrites) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (rec && ds && (rec->inPass || rec->isSecondary) &&
        pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS && pDescriptorWrites) {
        std::lock_guard<std::mutex> lock(ds->mu);
        for (uint32_t i = 0; i < descriptorWriteCount; i++) {
            const auto& w = pDescriptorWrites[i];
            if (!w.pImageInfo) continue;
            for (uint32_t j = 0; j < w.descriptorCount; j++) {
                VkImageView iv = w.pImageInfo[j].imageView;
                if (iv == VK_NULL_HANDLE) continue;
                auto vit = ds->viewToId.find(iv);
                if (vit != ds->viewToId.end() && vit->second != 0) {
                    addUniqueRead(rec->activePass.reads, vit->second);
                }
            }
        }
    }
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdPushDescriptorSetKHR) {
        ds->fn.CmdPushDescriptorSetKHR(commandBuffer, pipelineBindPoint, layout, set,
                                       descriptorWriteCount, pDescriptorWrites);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdSetDepthWriteEnable(
        VkCommandBuffer commandBuffer, VkBool32 depthWriteEnable) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (rec) rec->activeDepthWrite = (depthWriteEnable == VK_TRUE);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdSetDepthWriteEnable) {
        ds->fn.CmdSetDepthWriteEnable(commandBuffer, depthWriteEnable);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdSetDepthWriteEnableEXT(
        VkCommandBuffer commandBuffer, VkBool32 depthWriteEnable) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (rec) rec->activeDepthWrite = (depthWriteEnable == VK_TRUE);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdSetDepthWriteEnableEXT) {
        ds->fn.CmdSetDepthWriteEnableEXT(commandBuffer, depthWriteEnable);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdSetViewport(
        VkCommandBuffer commandBuffer, uint32_t firstViewport, uint32_t viewportCount,
        const VkViewport* pViewports) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (rec && (rec->inPass || rec->isSecondary) && !rec->hasViewport &&
        viewportCount > 0 && pViewports) {
        rec->activePass.viewportX = pViewports[0].x;
        rec->activePass.viewportY = pViewports[0].y;
        rec->activePass.viewportWidth = pViewports[0].width;
        rec->activePass.viewportHeight = pViewports[0].height;
        rec->hasViewport = true;
    }
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdSetViewport) {
        ds->fn.CmdSetViewport(commandBuffer, firstViewport, viewportCount, pViewports);
    }
}

inline void noteDraw(CmdBufRecord* rec) {
    if (!rec || (!rec->inPass && !rec->isSecondary)) return;
    rec->activePass.draws++;
    if (rec->activeDepthWrite) rec->activePass.depthWrites++;
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdDraw(
        VkCommandBuffer commandBuffer, uint32_t vertexCount, uint32_t instanceCount,
        uint32_t firstVertex, uint32_t firstInstance) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    noteDraw(rec);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdDraw) {
        ds->fn.CmdDraw(commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdDrawIndexed(
        VkCommandBuffer commandBuffer, uint32_t indexCount, uint32_t instanceCount,
        uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    noteDraw(rec);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdDrawIndexed) {
        ds->fn.CmdDrawIndexed(commandBuffer, indexCount, instanceCount,
                              firstIndex, vertexOffset, firstInstance);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdDrawIndirect(
        VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
        uint32_t drawCount, uint32_t stride) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    noteDraw(rec);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdDrawIndirect) {
        ds->fn.CmdDrawIndirect(commandBuffer, buffer, offset, drawCount, stride);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdDrawIndexedIndirect(
        VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
        uint32_t drawCount, uint32_t stride) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    noteDraw(rec);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdDrawIndexedIndirect) {
        ds->fn.CmdDrawIndexedIndirect(commandBuffer, buffer, offset, drawCount, stride);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdClearAttachments(
        VkCommandBuffer commandBuffer, uint32_t attachmentCount,
        const VkClearAttachment* pAttachments, uint32_t rectCount, const VkClearRect* pRects) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (rec && (rec->inPass || rec->isSecondary) && pAttachments) {
        for (uint32_t i = 0; i < attachmentCount; i++) {
            if (pAttachments[i].aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) {
                rec->activePass.depthClears++;
                rec->activePass.lastClearDraw = rec->activePass.draws;
                break;
            }
        }
    }
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdClearAttachments) {
        ds->fn.CmdClearAttachments(commandBuffer, attachmentCount, pAttachments, rectCount, pRects);
    }
}

void recordTransferOp(CmdBufRecord* rec, DeviceState* ds, OpKind kind,
                      VkImage src, VkImage dst, uint8_t flips = 0) {
    if (!rec || !ds) return;
    ImageId sId = 0, dId = 0;
    {
        std::lock_guard<std::mutex> lock(ds->mu);
        auto sit = ds->imgToId.find(src);
        auto dit = ds->imgToId.find(dst);
        if (sit != ds->imgToId.end()) sId = sit->second;
        if (dit != ds->imgToId.end()) dId = dit->second;
    }
    Step st;
    st.isPass = false;
    st.op.kind = kind;
    st.op.src = sId;
    st.op.dst = dId;
    st.op.flips = flips;
    rec->steps.push_back(std::move(st));
}

template <typename BlitRegion>
uint8_t blitFlips(const BlitRegion* r) {
    if (!r) return 0;
    uint8_t f = 0;
    const int32_t sx = r->srcOffsets[1].x - r->srcOffsets[0].x;
    const int32_t dx = r->dstOffsets[1].x - r->dstOffsets[0].x;
    const int32_t sy = r->srcOffsets[1].y - r->srcOffsets[0].y;
    const int32_t dy = r->dstOffsets[1].y - r->dstOffsets[0].y;
    if ((sx < 0) != (dx < 0)) f |= framefx::lapis::kFlipX;
    if ((sy < 0) != (dy < 0)) f |= framefx::lapis::kFlipY;
    return f;
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdCopyImage(
        VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout,
        VkImage dstImage, VkImageLayout dstImageLayout, uint32_t regionCount,
        const VkImageCopy* pRegions) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    recordTransferOp(rec, ds, OpKind::kCopy, srcImage, dstImage);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdCopyImage) {
        ds->fn.CmdCopyImage(commandBuffer, srcImage, srcImageLayout,
                            dstImage, dstImageLayout, regionCount, pRegions);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdCopyImage2(
        VkCommandBuffer commandBuffer, const VkCopyImageInfo2* pCopyImageInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (pCopyImageInfo) recordTransferOp(rec, ds, OpKind::kCopy, pCopyImageInfo->srcImage, pCopyImageInfo->dstImage);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdCopyImage2) ds->fn.CmdCopyImage2(commandBuffer, pCopyImageInfo);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdCopyImage2KHR(
        VkCommandBuffer commandBuffer, const VkCopyImageInfo2* pCopyImageInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (pCopyImageInfo) recordTransferOp(rec, ds, OpKind::kCopy, pCopyImageInfo->srcImage, pCopyImageInfo->dstImage);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdCopyImage2KHR) ds->fn.CmdCopyImage2KHR(commandBuffer, pCopyImageInfo);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdBlitImage(
        VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout,
        VkImage dstImage, VkImageLayout dstImageLayout, uint32_t regionCount,
        const VkImageBlit* pRegions, VkFilter filter) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    const uint8_t fl = (regionCount > 0 && pRegions) ? blitFlips(&pRegions[0]) : 0;
    recordTransferOp(rec, ds, OpKind::kBlit, srcImage, dstImage, fl);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdBlitImage) {
        ds->fn.CmdBlitImage(commandBuffer, srcImage, srcImageLayout,
                            dstImage, dstImageLayout, regionCount, pRegions, filter);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdBlitImage2(
        VkCommandBuffer commandBuffer, const VkBlitImageInfo2* pBlitImageInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (pBlitImageInfo) {
        const uint8_t fl = (pBlitImageInfo->regionCount > 0 && pBlitImageInfo->pRegions)
                                   ? blitFlips(&pBlitImageInfo->pRegions[0]) : 0;
        recordTransferOp(rec, ds, OpKind::kBlit, pBlitImageInfo->srcImage, pBlitImageInfo->dstImage, fl);
    }
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdBlitImage2) ds->fn.CmdBlitImage2(commandBuffer, pBlitImageInfo);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdBlitImage2KHR(
        VkCommandBuffer commandBuffer, const VkBlitImageInfo2* pBlitImageInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (pBlitImageInfo) {
        const uint8_t fl = (pBlitImageInfo->regionCount > 0 && pBlitImageInfo->pRegions)
                                   ? blitFlips(&pBlitImageInfo->pRegions[0]) : 0;
        recordTransferOp(rec, ds, OpKind::kBlit, pBlitImageInfo->srcImage, pBlitImageInfo->dstImage, fl);
    }
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdBlitImage2KHR) ds->fn.CmdBlitImage2KHR(commandBuffer, pBlitImageInfo);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdResolveImage(
        VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout,
        VkImage dstImage, VkImageLayout dstImageLayout, uint32_t regionCount,
        const VkImageResolve* pRegions) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    recordTransferOp(rec, ds, OpKind::kResolve, srcImage, dstImage);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdResolveImage) {
        ds->fn.CmdResolveImage(commandBuffer, srcImage, srcImageLayout,
                               dstImage, dstImageLayout, regionCount, pRegions);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdClearDepthStencilImage(
        VkCommandBuffer commandBuffer, VkImage image, VkImageLayout imageLayout,
        const VkClearDepthStencilValue* pDepthStencil, uint32_t rangeCount,
        const VkImageSubresourceRange* pRanges) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (rec && ds && pDepthStencil) {
        ImageId id = 0;
        {
            std::lock_guard<std::mutex> lock(ds->mu);
            auto it = ds->imgToId.find(image);
            if (it != ds->imgToId.end()) id = it->second;
        }
        Step st;
        st.isPass = false;
        st.op.kind = OpKind::kClear;
        st.op.dst = id;
        st.op.depth = pDepthStencil->depth;
        rec->steps.push_back(std::move(st));
    }
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdClearDepthStencilImage) {
        ds->fn.CmdClearDepthStencilImage(commandBuffer, image, imageLayout,
                                         pDepthStencil, rangeCount, pRanges);
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdPipelineBarrier(
        VkCommandBuffer commandBuffer, VkPipelineStageFlags srcStageMask,
        VkPipelineStageFlags dstStageMask, VkDependencyFlags dependencyFlags,
        uint32_t memoryBarrierCount, const VkMemoryBarrier* pMemoryBarriers,
        uint32_t bufferMemoryBarrierCount, const VkBufferMemoryBarrier* pBufferMemoryBarriers,
        uint32_t imageMemoryBarrierCount, const VkImageMemoryBarrier* pImageMemoryBarriers) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (rec && pImageMemoryBarriers) {
        for (uint32_t i = 0; i < imageMemoryBarrierCount; i++) {
            const auto& b = pImageMemoryBarriers[i];
            if (b.image != VK_NULL_HANDLE && b.newLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
                rec->layoutEnd[b.image] = b.newLayout;
            }
        }
    }
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdPipelineBarrier) {
        ds->fn.CmdPipelineBarrier(commandBuffer, srcStageMask, dstStageMask, dependencyFlags,
                                  memoryBarrierCount, pMemoryBarriers,
                                  bufferMemoryBarrierCount, pBufferMemoryBarriers,
                                  imageMemoryBarrierCount, pImageMemoryBarriers);
    }
}

template <typename Fn>
void handlePipelineBarrier2(VkCommandBuffer commandBuffer, const VkDependencyInfo* pDependencyInfo, Fn fn) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    if (rec && pDependencyInfo && pDependencyInfo->pImageMemoryBarriers) {
        for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++) {
            const auto& b = pDependencyInfo->pImageMemoryBarriers[i];
            if (b.image != VK_NULL_HANDLE && b.newLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
                rec->layoutEnd[b.image] = b.newLayout;
            }
        }
    }
    if (fn) fn(commandBuffer, pDependencyInfo);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdPipelineBarrier2(
        VkCommandBuffer commandBuffer, const VkDependencyInfo* pDependencyInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    handlePipelineBarrier2(commandBuffer, pDependencyInfo, ds ? ds->fn.CmdPipelineBarrier2 : nullptr);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdPipelineBarrier2KHR(
        VkCommandBuffer commandBuffer, const VkDependencyInfo* pDependencyInfo) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    handlePipelineBarrier2(commandBuffer, pDependencyInfo, ds ? ds->fn.CmdPipelineBarrier2KHR : nullptr);
}

VKAPI_ATTR void VKAPI_CALL hook_vkCmdExecuteCommands(
        VkCommandBuffer commandBuffer, uint32_t commandBufferCount,
        const VkCommandBuffer* pCommandBuffers) {
    CmdBufRecord* rec = cmdRecordOf(commandBuffer, false);
    DeviceState* ds = deviceOfCmd(rec);
    if (rec && pCommandBuffers) {
        for (uint32_t i = 0; i < commandBufferCount; i++) {
            CmdBufRecord* sub = cmdRecordOf(pCommandBuffers[i], false);
            if (!sub) continue;
            if (rec->inPass) {
                // Secondary CB executing inside primary's render pass
                for (const Step& s : sub->steps) {
                    if (s.isPass) {
                        rec->activePass.draws += s.pass.draws;
                        rec->activePass.depthWrites += s.pass.depthWrites;
                        for (ImageId id : s.pass.reads) addUniqueRead(rec->activePass.reads, id);
                    }
                }
                if (sub->activePass.depthClears > 0) {
                    rec->activePass.depthClears += sub->activePass.depthClears;
                    rec->activePass.lastClearDraw = rec->activePass.draws + sub->activePass.lastClearDraw;
                }
                rec->activePass.draws += sub->activePass.draws;
                rec->activePass.depthWrites += sub->activePass.depthWrites;
                for (ImageId id : sub->activePass.reads) addUniqueRead(rec->activePass.reads, id);
                if (!rec->hasViewport && sub->hasViewport) {
                    rec->activePass.viewportX = sub->activePass.viewportX;
                    rec->activePass.viewportY = sub->activePass.viewportY;
                    rec->activePass.viewportWidth = sub->activePass.viewportWidth;
                    rec->activePass.viewportHeight = sub->activePass.viewportHeight;
                    rec->hasViewport = true;
                }
            } else {
                rec->steps.insert(rec->steps.end(), sub->steps.begin(), sub->steps.end());
            }
            for (const auto& kv : sub->layoutEnd) rec->layoutEnd[kv.first] = kv.second;
        }
    }
    if (!ds) { std::lock_guard<std::mutex> l(gGlobalMu); if (!gDevices.empty()) ds = gDevices.begin()->second; }
    if (ds && ds->fn.CmdExecuteCommands) {
        ds->fn.CmdExecuteCommands(commandBuffer, commandBufferCount, pCommandBuffers);
    }
}

void foldSubmittedCmds(DeviceState* ds, const VkCommandBuffer* cbs, uint32_t count) {
    if (!ds || !cbs || count == 0) return;
    std::vector<CmdBufRecord*> recs;
    recs.reserve(count);
    {
        std::lock_guard<std::mutex> lock(gGlobalMu);
        for (uint32_t i = 0; i < count; i++) {
            if (gIgnoredCmds.count(cbs[i])) continue;
            auto it = gCmds.find(cbs[i]);
            if (it != gCmds.end()) recs.push_back(it->second);
        }
    }
    if (recs.empty()) return;

    std::lock_guard<std::mutex> dlock(ds->mu);
    // Bound step growth if an app submits without presenting (e.g. loading screen)
    if (ds->activeFrame.steps.size() > 4096) {
        ds->activeFrame.steps.clear();
    }
    for (CmdBufRecord* rec : recs) {
        ds->activeFrame.steps.insert(ds->activeFrame.steps.end(),
                                     rec->steps.begin(), rec->steps.end());
        for (const auto& kv : rec->layoutEnd) {
            auto it = ds->imgToId.find(kv.first);
            if (it != ds->imgToId.end()) {
                auto iit = ds->idToImg.find(it->second);
                if (iit != ds->idToImg.end()) iit->second.layout = kv.second;
            }
        }
        if (rec->capturedKeepDepthImg != VK_NULL_HANDLE) {
            ds->keepDepth.capturedThisFrame = true;
            ds->keepDepth.lastImg = rec->capturedKeepDepthImg;
            ds->keepDepth.lastSrcId = rec->capturedKeepDepthSrcId;
            ds->keepDepth.lastFmt = rec->capturedKeepDepthFmt;
            ds->keepDepth.lastW = rec->capturedKeepDepthW;
            ds->keepDepth.lastH = rec->capturedKeepDepthH;
            ds->keepDepth.lastSamples = rec->capturedKeepDepthSamples;
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueueSubmit(
        VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits, VkFence fence) {
    DeviceState* ds = deviceOfQueue(queue);
    if (ds && pSubmits) {
        for (uint32_t i = 0; i < submitCount; i++) {
            foldSubmittedCmds(ds, pSubmits[i].pCommandBuffers, pSubmits[i].commandBufferCount);
        }
    }
    return (ds && ds->fn.QueueSubmit)
                   ? ds->fn.QueueSubmit(queue, submitCount, pSubmits, fence)
                   : VK_ERROR_DEVICE_LOST;
}

template <typename Fn>
VkResult handleQueueSubmit2(VkQueue queue, uint32_t submitCount,
                            const VkSubmitInfo2* pSubmits, VkFence fence, Fn fn) {
    DeviceState* ds = deviceOfQueue(queue);
    if (ds && pSubmits) {
        std::vector<VkCommandBuffer> tmp;
        for (uint32_t i = 0; i < submitCount; i++) {
            tmp.clear();
            for (uint32_t j = 0; j < pSubmits[i].commandBufferInfoCount; j++) {
                tmp.push_back(pSubmits[i].pCommandBufferInfos[j].commandBuffer);
            }
            foldSubmittedCmds(ds, tmp.data(), static_cast<uint32_t>(tmp.size()));
        }
    }
    return fn ? fn(queue, submitCount, pSubmits, fence) : VK_ERROR_DEVICE_LOST;
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueueSubmit2(
        VkQueue queue, uint32_t submitCount, const VkSubmitInfo2* pSubmits, VkFence fence) {
    DeviceState* ds = deviceOfQueue(queue);
    return handleQueueSubmit2(queue, submitCount, pSubmits, fence, ds ? ds->fn.QueueSubmit2 : nullptr);
}

VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueueSubmit2KHR(
        VkQueue queue, uint32_t submitCount, const VkSubmitInfo2* pSubmits, VkFence fence) {
    DeviceState* ds = deviceOfQueue(queue);
    return handleQueueSubmit2(queue, submitCount, pSubmits, fence, ds ? ds->fn.QueueSubmit2KHR : nullptr);
}

VKAPI_ATTR void VKAPI_CALL hook_vkGetDeviceQueue(
        VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue* pQueue) {
    DeviceState* ds = deviceOf(device);
    if (ds && ds->fn.GetDeviceQueue) {
        ds->fn.GetDeviceQueue(device, queueFamilyIndex, queueIndex, pQueue);
    }
    if (pQueue && *pQueue != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(gGlobalMu);
        gQueueToDevice[*pQueue] = device;
    }
}

VKAPI_ATTR void VKAPI_CALL hook_vkGetDeviceQueue2(
        VkDevice device, const VkDeviceQueueInfo2* pQueueInfo, VkQueue* pQueue) {
    DeviceState* ds = deviceOf(device);
    if (ds && ds->fn.GetDeviceQueue2) {
        ds->fn.GetDeviceQueue2(device, pQueueInfo, pQueue);
    }
    if (pQueue && *pQueue != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(gGlobalMu);
        gQueueToDevice[*pQueue] = device;
    }
}

const std::unordered_map<std::string, PFN_vkVoidFunction>& hookTable() {
    static const std::unordered_map<std::string, PFN_vkVoidFunction> kTable = {
        {"vkAllocateMemory",            reinterpret_cast<PFN_vkVoidFunction>(&hook_vkAllocateMemory)},
        {"vkCreateImage",               reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCreateImage)},
        {"vkDestroyImage",              reinterpret_cast<PFN_vkVoidFunction>(&hook_vkDestroyImage)},
        {"vkCreateImageView",           reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCreateImageView)},
        {"vkDestroyImageView",          reinterpret_cast<PFN_vkVoidFunction>(&hook_vkDestroyImageView)},
        {"vkCreateRenderPass",          reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCreateRenderPass)},
        {"vkCreateRenderPass2",         reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCreateRenderPass2)},
        {"vkCreateRenderPass2KHR",      reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCreateRenderPass2KHR)},
        {"vkDestroyRenderPass",         reinterpret_cast<PFN_vkVoidFunction>(&hook_vkDestroyRenderPass)},
        {"vkCreateFramebuffer",         reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCreateFramebuffer)},
        {"vkDestroyFramebuffer",        reinterpret_cast<PFN_vkVoidFunction>(&hook_vkDestroyFramebuffer)},
        {"vkCreateGraphicsPipelines",   reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCreateGraphicsPipelines)},
        {"vkDestroyPipeline",           reinterpret_cast<PFN_vkVoidFunction>(&hook_vkDestroyPipeline)},
        {"vkUpdateDescriptorSets",      reinterpret_cast<PFN_vkVoidFunction>(&hook_vkUpdateDescriptorSets)},
        {"vkFreeDescriptorSets",        reinterpret_cast<PFN_vkVoidFunction>(&hook_vkFreeDescriptorSets)},
        {"vkResetDescriptorPool",       reinterpret_cast<PFN_vkVoidFunction>(&hook_vkResetDescriptorPool)},
        {"vkDestroyDescriptorPool",     reinterpret_cast<PFN_vkVoidFunction>(&hook_vkDestroyDescriptorPool)},
        {"vkAllocateCommandBuffers",    reinterpret_cast<PFN_vkVoidFunction>(&hook_vkAllocateCommandBuffers)},
        {"vkFreeCommandBuffers",        reinterpret_cast<PFN_vkVoidFunction>(&hook_vkFreeCommandBuffers)},
        {"vkResetCommandPool",          reinterpret_cast<PFN_vkVoidFunction>(&hook_vkResetCommandPool)},
        {"vkDestroyCommandPool",        reinterpret_cast<PFN_vkVoidFunction>(&hook_vkDestroyCommandPool)},
        {"vkBeginCommandBuffer",        reinterpret_cast<PFN_vkVoidFunction>(&hook_vkBeginCommandBuffer)},
        {"vkResetCommandBuffer",        reinterpret_cast<PFN_vkVoidFunction>(&hook_vkResetCommandBuffer)},
        {"vkCmdBeginRenderPass",        reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdBeginRenderPass)},
        {"vkCmdBeginRenderPass2",       reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdBeginRenderPass2)},
        {"vkCmdBeginRenderPass2KHR",    reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdBeginRenderPass2KHR)},
        {"vkCmdEndRenderPass",          reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdEndRenderPass)},
        {"vkCmdEndRenderPass2",         reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdEndRenderPass2)},
        {"vkCmdEndRenderPass2KHR",      reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdEndRenderPass2KHR)},
        {"vkCmdBeginRendering",         reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdBeginRendering)},
        {"vkCmdBeginRenderingKHR",      reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdBeginRenderingKHR)},
        {"vkCmdEndRendering",           reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdEndRendering)},
        {"vkCmdEndRenderingKHR",        reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdEndRenderingKHR)},
        {"vkCmdBindPipeline",           reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdBindPipeline)},
        {"vkCmdBindDescriptorSets",     reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdBindDescriptorSets)},
        {"vkCmdPushDescriptorSetKHR",   reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdPushDescriptorSetKHR)},
        {"vkCmdSetDepthWriteEnable",    reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdSetDepthWriteEnable)},
        {"vkCmdSetDepthWriteEnableEXT", reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdSetDepthWriteEnableEXT)},
        {"vkCmdSetViewport",            reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdSetViewport)},
        {"vkCmdDraw",                   reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdDraw)},
        {"vkCmdDrawIndexed",            reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdDrawIndexed)},
        {"vkCmdDrawIndirect",           reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdDrawIndirect)},
        {"vkCmdDrawIndexedIndirect",    reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdDrawIndexedIndirect)},
        {"vkCmdClearAttachments",       reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdClearAttachments)},
        {"vkCmdCopyImage",              reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdCopyImage)},
        {"vkCmdCopyImage2",             reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdCopyImage2)},
        {"vkCmdCopyImage2KHR",          reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdCopyImage2KHR)},
        {"vkCmdBlitImage",              reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdBlitImage)},
        {"vkCmdBlitImage2",             reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdBlitImage2)},
        {"vkCmdBlitImage2KHR",          reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdBlitImage2KHR)},
        {"vkCmdResolveImage",           reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdResolveImage)},
        {"vkCmdClearDepthStencilImage", reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdClearDepthStencilImage)},
        {"vkCmdPipelineBarrier",        reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdPipelineBarrier)},
        {"vkCmdPipelineBarrier2",       reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdPipelineBarrier2)},
        {"vkCmdPipelineBarrier2KHR",    reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdPipelineBarrier2KHR)},
        {"vkCmdExecuteCommands",        reinterpret_cast<PFN_vkVoidFunction>(&hook_vkCmdExecuteCommands)},
        {"vkQueueSubmit",               reinterpret_cast<PFN_vkVoidFunction>(&hook_vkQueueSubmit)},
        {"vkQueueSubmit2",              reinterpret_cast<PFN_vkVoidFunction>(&hook_vkQueueSubmit2)},
        {"vkQueueSubmit2KHR",           reinterpret_cast<PFN_vkVoidFunction>(&hook_vkQueueSubmit2KHR)},
        {"vkGetDeviceQueue",            reinterpret_cast<PFN_vkVoidFunction>(&hook_vkGetDeviceQueue)},
        {"vkGetDeviceQueue2",           reinterpret_cast<PFN_vkVoidFunction>(&hook_vkGetDeviceQueue2)},
    };
    return kTable;
}

}  // namespace

bool armForProcess() {
    if (gArmDecided.load(std::memory_order_acquire)) {
        return gArmed.load(std::memory_order_relaxed);
    }
    if (!afme::isProcessArmed()) return false;

    char val[PROPERTY_VALUE_MAX];
    property_get("persist.sys.afme.hud_clean", val, "0");
    const bool want = (val[0] == '1');
    bool armed = false;
    if (want) {
        armed = shark::safety::arm(afme::processName(), shark::safety::Feature::kLapis);
    }
    gArmed.store(armed, std::memory_order_release);
    gArmDecided.store(true, std::memory_order_release);
    if (armed) {
        ALOGI("AFME-LAPIS: armed Vulkan frame recorder for %s (liblapis_rs.a active)",
              afme::processName());
    }
    return armed;
}

bool isArmed() {
    return gArmed.load(std::memory_order_relaxed);
}

void onCreateDevice(VkDevice device, PFN_vkGetDeviceProcAddr nextGipa,
                    const VkPhysicalDeviceMemoryProperties* memProps) {
    if (!armForProcess() || device == VK_NULL_HANDLE || !nextGipa) return;

    auto* ds = new DeviceState();
    ds->device = device;
    ds->fn.nextGipa = nextGipa;
    if (memProps) {
        ds->memProps = *memProps;
        ds->hasMemProps = true;
        ds->deviceLocalMemType = findMemType(*memProps, 0xFFFFFFFFu,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    loadFn(device, nextGipa, "vkAllocateMemory",             ds->fn.AllocateMemory);
    loadFn(device, nextGipa, "vkFreeMemory",                 ds->fn.FreeMemory);
    loadFn(device, nextGipa, "vkGetImageMemoryRequirements", ds->fn.GetImageMemoryRequirements);
    loadFn(device, nextGipa, "vkBindImageMemory",            ds->fn.BindImageMemory);
    loadFn(device, nextGipa, "vkDeviceWaitIdle",             ds->fn.DeviceWaitIdle);
    loadFn(device, nextGipa, "vkCreateImage",               ds->fn.CreateImage);
    loadFn(device, nextGipa, "vkDestroyImage",              ds->fn.DestroyImage);
    loadFn(device, nextGipa, "vkCreateImageView",           ds->fn.CreateImageView);
    loadFn(device, nextGipa, "vkDestroyImageView",          ds->fn.DestroyImageView);
    loadFn(device, nextGipa, "vkCreateRenderPass",          ds->fn.CreateRenderPass);
    loadFn(device, nextGipa, "vkCreateRenderPass2",         ds->fn.CreateRenderPass2);
    loadFn(device, nextGipa, "vkCreateRenderPass2KHR",      ds->fn.CreateRenderPass2KHR);
    loadFn(device, nextGipa, "vkDestroyRenderPass",         ds->fn.DestroyRenderPass);
    loadFn(device, nextGipa, "vkCreateFramebuffer",         ds->fn.CreateFramebuffer);
    loadFn(device, nextGipa, "vkDestroyFramebuffer",        ds->fn.DestroyFramebuffer);
    loadFn(device, nextGipa, "vkCreateGraphicsPipelines",   ds->fn.CreateGraphicsPipelines);
    loadFn(device, nextGipa, "vkDestroyPipeline",           ds->fn.DestroyPipeline);
    loadFn(device, nextGipa, "vkUpdateDescriptorSets",      ds->fn.UpdateDescriptorSets);
    loadFn(device, nextGipa, "vkFreeDescriptorSets",        ds->fn.FreeDescriptorSets);
    loadFn(device, nextGipa, "vkResetDescriptorPool",       ds->fn.ResetDescriptorPool);
    loadFn(device, nextGipa, "vkDestroyDescriptorPool",     ds->fn.DestroyDescriptorPool);
    loadFn(device, nextGipa, "vkAllocateCommandBuffers",    ds->fn.AllocateCommandBuffers);
    loadFn(device, nextGipa, "vkFreeCommandBuffers",        ds->fn.FreeCommandBuffers);
    loadFn(device, nextGipa, "vkResetCommandPool",          ds->fn.ResetCommandPool);
    loadFn(device, nextGipa, "vkDestroyCommandPool",        ds->fn.DestroyCommandPool);
    loadFn(device, nextGipa, "vkBeginCommandBuffer",        ds->fn.BeginCommandBuffer);
    loadFn(device, nextGipa, "vkResetCommandBuffer",        ds->fn.ResetCommandBuffer);
    loadFn(device, nextGipa, "vkCmdBeginRenderPass",        ds->fn.CmdBeginRenderPass);
    loadFn(device, nextGipa, "vkCmdBeginRenderPass2",       ds->fn.CmdBeginRenderPass2);
    loadFn(device, nextGipa, "vkCmdBeginRenderPass2KHR",    ds->fn.CmdBeginRenderPass2KHR);
    loadFn(device, nextGipa, "vkCmdEndRenderPass",          ds->fn.CmdEndRenderPass);
    loadFn(device, nextGipa, "vkCmdEndRenderPass2",         ds->fn.CmdEndRenderPass2);
    loadFn(device, nextGipa, "vkCmdEndRenderPass2KHR",      ds->fn.CmdEndRenderPass2KHR);
    loadFn(device, nextGipa, "vkCmdBeginRendering",         ds->fn.CmdBeginRendering);
    loadFn(device, nextGipa, "vkCmdBeginRenderingKHR",      ds->fn.CmdBeginRenderingKHR);
    loadFn(device, nextGipa, "vkCmdEndRendering",           ds->fn.CmdEndRendering);
    loadFn(device, nextGipa, "vkCmdEndRenderingKHR",        ds->fn.CmdEndRenderingKHR);
    loadFn(device, nextGipa, "vkCmdBindPipeline",           ds->fn.CmdBindPipeline);
    loadFn(device, nextGipa, "vkCmdBindDescriptorSets",     ds->fn.CmdBindDescriptorSets);
    loadFn(device, nextGipa, "vkCmdPushDescriptorSetKHR",   ds->fn.CmdPushDescriptorSetKHR);
    loadFn(device, nextGipa, "vkCmdSetDepthWriteEnable",    ds->fn.CmdSetDepthWriteEnable);
    loadFn(device, nextGipa, "vkCmdSetDepthWriteEnableEXT", ds->fn.CmdSetDepthWriteEnableEXT);
    loadFn(device, nextGipa, "vkCmdSetViewport",            ds->fn.CmdSetViewport);
    loadFn(device, nextGipa, "vkCmdDraw",                   ds->fn.CmdDraw);
    loadFn(device, nextGipa, "vkCmdDrawIndexed",            ds->fn.CmdDrawIndexed);
    loadFn(device, nextGipa, "vkCmdDrawIndirect",           ds->fn.CmdDrawIndirect);
    loadFn(device, nextGipa, "vkCmdDrawIndexedIndirect",    ds->fn.CmdDrawIndexedIndirect);
    loadFn(device, nextGipa, "vkCmdClearAttachments",       ds->fn.CmdClearAttachments);
    loadFn(device, nextGipa, "vkCmdCopyImage",              ds->fn.CmdCopyImage);
    loadFn(device, nextGipa, "vkCmdCopyImage2",             ds->fn.CmdCopyImage2);
    loadFn(device, nextGipa, "vkCmdCopyImage2KHR",          ds->fn.CmdCopyImage2KHR);
    loadFn(device, nextGipa, "vkCmdBlitImage",              ds->fn.CmdBlitImage);
    loadFn(device, nextGipa, "vkCmdBlitImage2",             ds->fn.CmdBlitImage2);
    loadFn(device, nextGipa, "vkCmdBlitImage2KHR",          ds->fn.CmdBlitImage2KHR);
    loadFn(device, nextGipa, "vkCmdResolveImage",           ds->fn.CmdResolveImage);
    loadFn(device, nextGipa, "vkCmdClearDepthStencilImage", ds->fn.CmdClearDepthStencilImage);
    loadFn(device, nextGipa, "vkCmdPipelineBarrier",        ds->fn.CmdPipelineBarrier);
    loadFn(device, nextGipa, "vkCmdPipelineBarrier2",       ds->fn.CmdPipelineBarrier2);
    loadFn(device, nextGipa, "vkCmdPipelineBarrier2KHR",    ds->fn.CmdPipelineBarrier2KHR);
    loadFn(device, nextGipa, "vkCmdExecuteCommands",        ds->fn.CmdExecuteCommands);
    loadFn(device, nextGipa, "vkQueueSubmit",               ds->fn.QueueSubmit);
    loadFn(device, nextGipa, "vkQueueSubmit2",              ds->fn.QueueSubmit2);
    loadFn(device, nextGipa, "vkQueueSubmit2KHR",           ds->fn.QueueSubmit2KHR);
    loadFn(device, nextGipa, "vkGetDeviceQueue",            ds->fn.GetDeviceQueue);
    loadFn(device, nextGipa, "vkGetDeviceQueue2",           ds->fn.GetDeviceQueue2);

    std::lock_guard<std::mutex> lock(gGlobalMu);
    gDevices[device] = ds;
}

void onDestroyDevice(VkDevice device) {
    DeviceState* ds = nullptr;
    {
        std::lock_guard<std::mutex> lock(gGlobalMu);
        auto it = gDevices.find(device);
        if (it != gDevices.end()) {
            ds = it->second;
            gDevices.erase(it);
        }
        for (auto qit = gQueueToDevice.begin(); qit != gQueueToDevice.end(); ) {
            if (qit->second == device) qit = gQueueToDevice.erase(qit);
            else ++qit;
        }
        for (auto cit = gCmds.begin(); cit != gCmds.end(); ) {
            if (cit->second->device == device) {
                delete cit->second;
                cit = gCmds.erase(cit);
            } else {
                ++cit;
            }
        }
    }
    if (ds) {
        for (auto& slot : ds->keepDepth.pool) {
            if (slot.image != VK_NULL_HANDLE) {
                shark::vk_depth::notifyImageDestroyed(device, slot.image);
                if (ds->fn.DestroyImage) ds->fn.DestroyImage(device, slot.image, nullptr);
            }
            if (slot.memory != VK_NULL_HANDLE && ds->fn.FreeMemory) {
                ds->fn.FreeMemory(device, slot.memory, nullptr);
            }
        }
        ds->keepDepth.pool.clear();
    }
    delete ds;
}

void onCreateSwapchain(VkDevice device, VkSwapchainKHR swapchain,
                       uint32_t width, uint32_t height, VkFormat format,
                       const std::vector<VkImage>& images) {
    DeviceState* ds = deviceOf(device);
    if (!ds) return;
    std::lock_guard<std::mutex> lock(ds->mu);
    ds->swapchainImgs[swapchain] = images;
    ds->trackers[swapchain].reset();
    ds->lastValidTap.erase(swapchain);
    ds->wasEngaged.erase(swapchain);
    for (VkImage img : images) {
        if (img == VK_NULL_HANDLE) continue;
        ImageId id = ds->nextId++;
        ImageRecord rec;
        rec.id = id;
        rec.handle = img;
        rec.format = format;
        rec.width = width;
        rec.height = height;
        rec.samples = VK_SAMPLE_COUNT_1_BIT;
        rec.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        rec.swapchain = true;
        rec.canTransferSrc = true;
        rec.layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        ds->imgToId[img] = id;
        ds->idToImg[id] = rec;
    }
}

void onDestroySwapchain(VkSwapchainKHR swapchain) {
    std::lock_guard<std::mutex> glock(gGlobalMu);
    for (auto& kv : gDevices) {
        DeviceState* ds = kv.second;
        std::lock_guard<std::mutex> dlock(ds->mu);
        ds->trackers.erase(swapchain);
        ds->lastValidTap.erase(swapchain);
        ds->wasEngaged.erase(swapchain);
        auto it = ds->swapchainImgs.find(swapchain);
        if (it != ds->swapchainImgs.end()) {
            for (VkImage img : it->second) {
                auto iit = ds->imgToId.find(img);
                if (iit != ds->imgToId.end()) {
                    ds->idToImg.erase(iit->second);
                    ds->imgToId.erase(iit);
                }
            }
            ds->swapchainImgs.erase(it);
        }
    }
}

void ignoreCommandBuffer(VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> lock(gGlobalMu);
    gIgnoredCmds.insert(cmd);
    auto it = gCmds.find(cmd);
    if (it != gCmds.end()) {
        delete it->second;
        gCmds.erase(it);
    }
}

PFN_vkVoidFunction getDeviceProcAddr(VkDevice device, const char* name) {
    if (!isArmed() || !name) return nullptr;
    const auto& tbl = hookTable();
    auto it = tbl.find(name);
    if (it == tbl.end()) return nullptr;
    // Only intercept commands that the underlying device actually implements
    if (device != VK_NULL_HANDLE) {
        DeviceState* ds = deviceOf(device);
        if (ds && ds->fn.nextGipa && !ds->fn.nextGipa(device, name)) {
            return nullptr;
        }
    }
    return it->second;
}

SceneTap onPresent(VkDevice device, VkSwapchainKHR swapchain,
                   VkImage presentedImage, uint32_t width, uint32_t height) {
    SceneTap tap;
    if (!isArmed()) return tap;
    DeviceState* ds = deviceOf(device);
    if (!ds) return tap;

    Frame frame;
    Images images;
    {
        std::lock_guard<std::mutex> lock(ds->mu);
        frame.steps.swap(ds->activeFrame.steps);
        frame.width = width;
        frame.height = height;
        auto pit = ds->imgToId.find(presentedImage);
        frame.presented = (pit != ds->imgToId.end()) ? pit->second : 0;

        images.reserve(ds->idToImg.size());
        for (const auto& kv : ds->idToImg) {
            Image im;
            im.id = kv.second.id;
            im.format = kv.second.format;
            im.width = kv.second.width;
            im.height = kv.second.height;
            im.samples = kv.second.samples;
            im.usage = kv.second.usage;
            im.swapchain = kv.second.swapchain;
            images.emplace(im.id, im);
        }
    }

    tap.stepCount = static_cast<uint32_t>(frame.steps.size());
    if (frame.steps.empty() || frame.presented == 0) {
        return tap;
    }

    // Run IRedDragonICY's compiled Rust classifier (liblapis_rs.a)!
    const Roles roles = framefx::lapis::Classify(frame, images);

    bool engaged = false;
    {
        std::lock_guard<std::mutex> lock(ds->mu);
        Tracker& tracker = ds->trackers[swapchain];
        engaged = tracker.update(roles, width, height);
        ds->presentCount++;

        tap.engaged = engaged;
        tap.gameGenerates = roles.gameGenerates;
        tap.sceneId = roles.scene;
        tap.depthId = roles.depth;
        tap.tier = static_cast<int>(roles.tier);
        tap.miss = static_cast<int>(roles.miss);

        if (engaged && roles.scene != 0 && !roles.gameGenerates && roles.scene != frame.presented) {
            auto sit = ds->idToImg.find(roles.scene);
            if (sit != ds->idToImg.end() &&
                sit->second.handle != VK_NULL_HANDLE &&
                sit->second.handle != presentedImage &&
                sit->second.canTransferSrc &&
                sit->second.samples == VK_SAMPLE_COUNT_1_BIT &&
                sit->second.width > 0 && sit->second.height > 0 &&
                !isDepthFmt(sit->second.format)) {
                tap.valid = true;
                tap.sceneImage = sit->second.handle;
                tap.sceneFormat = sit->second.format;
                tap.sceneWidth = sit->second.width;
                tap.sceneHeight = sit->second.height;
                tap.sceneLayout = (sit->second.layout != VK_IMAGE_LAYOUT_UNDEFINED)
                                          ? sit->second.layout
                                          : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                // [SHARK-PATCH] Phase 16C: Populate Depth Buffer D tap (direct when stored,
                // or mid-frame keepDepth snapshot when a later pass clears/reuses depth).
                bool usedKeepCopy = false;
                if (roles.depth != 0) {
                    auto dit = ds->idToImg.find(roles.depth);
                    if (roles.depthStored &&
                        dit != ds->idToImg.end() &&
                        dit->second.handle != VK_NULL_HANDLE &&
                        dit->second.canSampleDepth &&
                        dit->second.samples <= VK_SAMPLE_COUNT_4_BIT &&
                        dit->second.width > 0 && dit->second.height > 0) {
                        tap.depthValid = true;
                        tap.depthImage = dit->second.handle;
                        tap.depthFormat = dit->second.format;
                        tap.depthWidth = dit->second.width;
                        tap.depthHeight = dit->second.height;
                        tap.depthSamples = dit->second.samples;
                        tap.depthLayout = (dit->second.layout != VK_IMAGE_LAYOUT_UNDEFINED)
                                                  ? dit->second.layout
                                                  : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                        tap.depthReversed = roles.reversed;
                        ds->keepDepth.armed = false;
                    } else if (shouldPromoteDepthStore()) {
                        if (ds->keepDepth.capturedThisFrame &&
                            ds->keepDepth.lastImg != VK_NULL_HANDLE &&
                            ds->keepDepth.lastSrcId == roles.depth &&
                            ds->keepDepth.lastW > 0 && ds->keepDepth.lastH > 0) {
                            tap.depthValid = true;
                            tap.depthImage = ds->keepDepth.lastImg;
                            tap.depthFormat = ds->keepDepth.lastFmt;
                            tap.depthWidth = ds->keepDepth.lastW;
                            tap.depthHeight = ds->keepDepth.lastH;
                            tap.depthSamples = ds->keepDepth.lastSamples;
                            tap.depthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                            tap.depthReversed = roles.reversed;
                            usedKeepCopy = true;
                        }
                        if (roles.geometry >= 0 &&
                            static_cast<size_t>(roles.geometry) < frame.steps.size() &&
                            frame.steps[roles.geometry].isPass) {
                            const Pass& gp = frame.steps[roles.geometry].pass;
                            if (gp.hasDepth && gp.depth.image == roles.depth &&
                                !gp.dynamic && gp.renderPass != 0 &&
                                gp.depth.store == VK_ATTACHMENT_STORE_OP_STORE &&
                                dit != ds->idToImg.end() &&
                                dit->second.samples <= VK_SAMPLE_COUNT_4_BIT &&
                                (dit->second.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
                                ds->keepDepth.armed = true;
                                ds->keepDepth.pass = reinterpret_cast<VkRenderPass>(
                                        static_cast<uintptr_t>(gp.renderPass));
                                ds->keepDepth.srcId = roles.depth;
                            }
                        }
                    }
                }
                if (tap.depthValid && !ds->loggedDepthLock) {
                    ds->loggedDepthLock = true;
                    ALOGI("AFME-LAPIS: DEPTH LOCKED (id=%u %ux%u fmt=%d samp=%u rev=%d via=%s)",
                          tap.depthId, tap.depthWidth, tap.depthHeight, (int)tap.depthFormat,
                          (uint32_t)tap.depthSamples, (int)tap.depthReversed,
                          usedKeepCopy ? "keep-copy" : "direct");
                }
            }
        }
        ds->keepDepth.capturedThisFrame = false;

        if (tap.valid) {
            bool exact = false;
            const int orient = framefx::lapis::SceneOrientation(frame, images, roles, &exact);
            if (orient > 0) {
                tap.flipX = (orient & framefx::lapis::kFlipX) != 0;
                tap.flipY = (orient & framefx::lapis::kFlipY) != 0;
            }
            ds->lastValidTap[swapchain] = tap;
            ds->wasEngaged[swapchain] = true;
            if (!ds->loggedEngage) {
                ds->loggedEngage = true;
                int dFmt = 0, dCan = 0, dGeoStore = -1;
                uint32_t dSamp = 0, dUsage = 0;
                if (tap.depthId != 0) {
                    auto dit = ds->idToImg.find(tap.depthId);
                    if (dit != ds->idToImg.end()) {
                        dFmt = static_cast<int>(dit->second.format);
                        dSamp = static_cast<uint32_t>(dit->second.samples);
                        dUsage = static_cast<uint32_t>(dit->second.usage);
                        dCan = dit->second.canSampleDepth ? 1 : 0;
                    }
                    if (roles.geometry >= 0 &&
                        static_cast<size_t>(roles.geometry) < frame.steps.size() &&
                        frame.steps[roles.geometry].isPass) {
                        dGeoStore = static_cast<int>(frame.steps[roles.geometry].pass.depth.store);
                    }
                }
                ALOGI("AFME-LAPIS: HUD-CLEAN LOCKED onto Scene S (id=%u %ux%u fmt=%d tier=%d steps=%u flip=%d/%d depth=%u valid=%d rev=%d [stored=%d dFmt=%d dSamp=%u dUsage=0x%x canS=%d geoStore=%d keepArm=%d])",
                      tap.sceneId, tap.sceneWidth, tap.sceneHeight, (int)tap.sceneFormat,
                      tap.tier, tap.stepCount, (int)tap.flipX, (int)tap.flipY,
                      tap.depthId, (int)tap.depthValid, (int)tap.depthReversed,
                      (int)roles.depthStored, dFmt, dSamp, dUsage, dCan, dGeoStore,
                      (int)ds->keepDepth.armed);
            }
        } else if (tracker.engaged() && !roles.gameGenerates) {
            // [SHARK-PATCH] Hold the last valid scene tap across Tracker's 1-2 frame grace window
            // so a transient classifier miss never flashes Stage A over the HUD or resets the matte.
            auto lit = ds->lastValidTap.find(swapchain);
            if (lit != ds->lastValidTap.end()) {
                auto sit = ds->idToImg.find(lit->second.sceneId);
                if (sit != ds->idToImg.end() &&
                    sit->second.handle == lit->second.sceneImage &&
                    sit->second.handle != presentedImage &&
                    sit->second.canTransferSrc &&
                    sit->second.width == lit->second.sceneWidth &&
                    sit->second.height == lit->second.sceneHeight) {
                    tap = lit->second;
                    tap.stepCount = static_cast<uint32_t>(frame.steps.size());
                    tap.sceneLayout = (sit->second.layout != VK_IMAGE_LAYOUT_UNDEFINED)
                                              ? sit->second.layout
                                              : lit->second.sceneLayout;
                    if (tap.depthValid) {
                        bool keepOk = false;
                        for (const auto& slot : ds->keepDepth.pool) {
                            if (slot.image == tap.depthImage && slot.hasWritten) {
                                keepOk = true;
                                break;
                            }
                        }
                        if (!keepOk) {
                            auto dit = ds->idToImg.find(tap.depthId);
                            if (dit != ds->idToImg.end() && dit->second.handle == tap.depthImage &&
                                dit->second.canSampleDepth) {
                                tap.depthLayout = (dit->second.layout != VK_IMAGE_LAYOUT_UNDEFINED)
                                                          ? dit->second.layout
                                                          : tap.depthLayout;
                            } else {
                                tap.depthValid = false;
                                tap.depthImage = VK_NULL_HANDLE;
                            }
                        }
                    }
                }
            }
        } else {
            ds->lastValidTap.erase(swapchain);
            if (ds->wasEngaged[swapchain]) {
                ds->wasEngaged[swapchain] = false;
                ds->loggedEngage = false;
                ds->loggedDepthLock = false;
                ALOGI("AFME-LAPIS: HUD-CLEAN released (steps=%u scene=%u depth=%u tier=%d miss=%d)",
                      tap.stepCount, tap.sceneId, tap.depthId, tap.tier, tap.miss);
            } else if ((ds->presentCount % 300) == 1) {
                ALOGI("AFME-LAPIS: scanning (steps=%u scene=%u depth=%u tier=%d miss=%d engaged=%d)",
                      tap.stepCount, tap.sceneId, tap.depthId, tap.tier, tap.miss, (int)engaged);
            }
        }
    }

    return tap;
}

}  // namespace lapis_vk
}  // namespace shark
