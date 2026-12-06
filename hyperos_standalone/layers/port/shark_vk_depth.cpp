/*
 * Copyright (C) 2026 SharkSpace-HyperOS-Port
 * SPDX-License-Identifier: Apache-2.0
 */
#include "shark_vk_depth.h"
#include "shark_vk_depth_spirv.h"

#include <android/log.h>
#include <algorithm>
#include <mutex>
#include <vector>

#ifndef LOG_TAG
#define LOG_TAG "AFME"
#endif
#define ALOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define ALOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)

namespace shark {
namespace vk_depth {
namespace {

std::mutex gBlittersMu;
std::vector<DepthBlitter*> gActiveBlitters;

template <typename T>
bool loadDevFn(VkDevice dev, PFN_vkGetDeviceProcAddr gipa, const char* name, T& out) {
    out = reinterpret_cast<T>(gipa(dev, name));
    return out != nullptr;
}

VkImageAspectFlags depthBarrierAspect(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_D16_UNORM_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        default:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
    }
}

}  // namespace

void notifyImageDestroyed(VkDevice /*device*/, VkImage img) {
    if (img == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> lock(gBlittersMu);
    for (DepthBlitter* b : gActiveBlitters) {
        if (b) b->evictImage(img);
    }
}

bool DepthBlitter::init(VkDevice device, PFN_vkGetDeviceProcAddr nextGipa,
                        VkImage dstAhbImage, uint32_t width, uint32_t height) {
    if (ready_) return true;
    if (failed_) return false;
    if (device == VK_NULL_HANDLE || !nextGipa || dstAhbImage == VK_NULL_HANDLE ||
        width == 0 || height == 0) {
        failed_ = true;
        return false;
    }

    device_ = device;
    width_ = width;
    height_ = height;

    bool ok = true;
    ok &= loadDevFn(device, nextGipa, "vkCreateShaderModule",        CreateShaderModule_);
    ok &= loadDevFn(device, nextGipa, "vkDestroyShaderModule",       DestroyShaderModule_);
    ok &= loadDevFn(device, nextGipa, "vkCreateSampler",             CreateSampler_);
    ok &= loadDevFn(device, nextGipa, "vkDestroySampler",            DestroySampler_);
    ok &= loadDevFn(device, nextGipa, "vkCreateDescriptorSetLayout", CreateDescriptorSetLayout_);
    ok &= loadDevFn(device, nextGipa, "vkDestroyDescriptorSetLayout", DestroyDescriptorSetLayout_);
    ok &= loadDevFn(device, nextGipa, "vkCreateDescriptorPool",      CreateDescriptorPool_);
    ok &= loadDevFn(device, nextGipa, "vkDestroyDescriptorPool",     DestroyDescriptorPool_);
    ok &= loadDevFn(device, nextGipa, "vkAllocateDescriptorSets",    AllocateDescriptorSets_);
    ok &= loadDevFn(device, nextGipa, "vkUpdateDescriptorSets",      UpdateDescriptorSets_);
    ok &= loadDevFn(device, nextGipa, "vkCreatePipelineLayout",      CreatePipelineLayout_);
    ok &= loadDevFn(device, nextGipa, "vkDestroyPipelineLayout",     DestroyPipelineLayout_);
    ok &= loadDevFn(device, nextGipa, "vkCreateRenderPass",          CreateRenderPass_);
    ok &= loadDevFn(device, nextGipa, "vkDestroyRenderPass",         DestroyRenderPass_);
    ok &= loadDevFn(device, nextGipa, "vkCreateGraphicsPipelines",   CreateGraphicsPipelines_);
    ok &= loadDevFn(device, nextGipa, "vkDestroyPipeline",           DestroyPipeline_);
    ok &= loadDevFn(device, nextGipa, "vkCreateImageView",           CreateImageView_);
    ok &= loadDevFn(device, nextGipa, "vkDestroyImageView",          DestroyImageView_);
    ok &= loadDevFn(device, nextGipa, "vkCreateFramebuffer",         CreateFramebuffer_);
    ok &= loadDevFn(device, nextGipa, "vkDestroyFramebuffer",        DestroyFramebuffer_);
    ok &= loadDevFn(device, nextGipa, "vkCmdBeginRenderPass",        CmdBeginRenderPass_);
    ok &= loadDevFn(device, nextGipa, "vkCmdEndRenderPass",          CmdEndRenderPass_);
    ok &= loadDevFn(device, nextGipa, "vkCmdBindPipeline",           CmdBindPipeline_);
    ok &= loadDevFn(device, nextGipa, "vkCmdBindDescriptorSets",     CmdBindDescriptorSets_);
    ok &= loadDevFn(device, nextGipa, "vkCmdPushConstants",          CmdPushConstants_);
    ok &= loadDevFn(device, nextGipa, "vkCmdSetViewport",            CmdSetViewport_);
    ok &= loadDevFn(device, nextGipa, "vkCmdSetScissor",             CmdSetScissor_);
    ok &= loadDevFn(device, nextGipa, "vkCmdDraw",                   CmdDraw_);
    ok &= loadDevFn(device, nextGipa, "vkCmdPipelineBarrier",        CmdPipelineBarrier_);
    if (!ok) {
        ALOGW("AFME-DEPTH: missing Vulkan device entrypoints for depth blit");
        failed_ = true;
        return false;
    }

    // 1. NEAREST sampler (mandatory for unfilterable D32_SFLOAT / D24S8 depth textures)
    VkSamplerCreateInfo sampInfo = {};
    sampInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampInfo.magFilter = VK_FILTER_NEAREST;
    sampInfo.minFilter = VK_FILTER_NEAREST;
    sampInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.maxLod = 0.0f;
    if (CreateSampler_(device_, &sampInfo, nullptr, &sampler_) != VK_SUCCESS) {
        destroy(); failed_ = true; return false;
    }

    // 2. Descriptor set layout & pool (ring of 4 sets)
    VkDescriptorSetLayoutBinding bind = {};
    bind.binding = 0;
    bind.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bind.descriptorCount = 1;
    bind.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo dslInfo = {};
    dslInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslInfo.bindingCount = 1;
    dslInfo.pBindings = &bind;
    if (CreateDescriptorSetLayout_(device_, &dslInfo, nullptr, &descLayout_) != VK_SUCCESS) {
        destroy(); failed_ = true; return false;
    }

    VkDescriptorPoolSize poolSize = {};
    poolSize.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSize.descriptorCount = kDescRingSize;
    VkDescriptorPoolCreateInfo dpInfo = {};
    dpInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpInfo.maxSets = kDescRingSize;
    dpInfo.poolSizeCount = 1;
    dpInfo.pPoolSizes = &poolSize;
    if (CreateDescriptorPool_(device_, &dpInfo, nullptr, &descPool_) != VK_SUCCESS) {
        destroy(); failed_ = true; return false;
    }

    VkDescriptorSetLayout layouts[kDescRingSize];
    for (uint32_t i = 0; i < kDescRingSize; i++) layouts[i] = descLayout_;
    VkDescriptorSetAllocateInfo allocInfo = {};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = descPool_;
    allocInfo.descriptorSetCount = kDescRingSize;
    allocInfo.pSetLayouts = layouts;
    if (AllocateDescriptorSets_(device_, &allocInfo, descSets_) != VK_SUCCESS) {
        destroy(); failed_ = true; return false;
    }

    // 3. Pipeline layout with vec4 push constant
    VkPushConstantRange pcRange = {};
    pcRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pcRange.offset = 0;
    pcRange.size = sizeof(float) * 4;
    VkPipelineLayoutCreateInfo plInfo = {};
    plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &descLayout_;
    plInfo.pushConstantRangeCount = 1;
    plInfo.pPushConstantRanges = &pcRange;
    if (CreatePipelineLayout_(device_, &plInfo, nullptr, &pipeLayout_) != VK_SUCCESS) {
        destroy(); failed_ = true; return false;
    }

    // 4. RenderPass targeting R8G8B8A8_UNORM AHB -> finalLayout GENERAL for GLES
    VkAttachmentDescription att = {};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkAttachmentReference colorRef = {};
    colorRef.attachment = 0;
    colorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass = {};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorRef;

    VkSubpassDependency dep = {};
    dep.srcSubpass = 0;
    dep.dstSubpass = VK_SUBPASS_EXTERNAL;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dep.dstAccessMask = 0;

    VkRenderPassCreateInfo rpInfo = {};
    rpInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpInfo.attachmentCount = 1;
    rpInfo.pAttachments = &att;
    rpInfo.subpassCount = 1;
    rpInfo.pSubpasses = &subpass;
    rpInfo.dependencyCount = 1;
    rpInfo.pDependencies = &dep;
    if (CreateRenderPass_(device_, &rpInfo, nullptr, &renderPass_) != VK_SUCCESS) {
        destroy(); failed_ = true; return false;
    }

    // 5. Shader modules & Graphics Pipeline
    VkShaderModule vertMod = VK_NULL_HANDLE;
    VkShaderModule fragMod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smInfo = {};
    smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smInfo.codeSize = sizeof(kDepthBlitVertSpv);
    smInfo.pCode = kDepthBlitVertSpv;
    if (CreateShaderModule_(device_, &smInfo, nullptr, &vertMod) != VK_SUCCESS) {
        destroy(); failed_ = true; return false;
    }
    smInfo.codeSize = sizeof(kDepthBlitFragSpv);
    smInfo.pCode = kDepthBlitFragSpv;
    if (CreateShaderModule_(device_, &smInfo, nullptr, &fragMod) != VK_SUCCESS) {
        DestroyShaderModule_(device_, vertMod, nullptr);
        destroy(); failed_ = true; return false;
    }

    VkPipelineShaderStageCreateInfo stages[2] = {};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertMod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragMod;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi = {};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia = {};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp = {};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs = {};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms = {};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba = {};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb = {};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    VkDynamicState dynStates[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dyn = {};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dynStates;

    VkGraphicsPipelineCreateInfo gpInfo = {};
    gpInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpInfo.stageCount = 2;
    gpInfo.pStages = stages;
    gpInfo.pVertexInputState = &vi;
    gpInfo.pInputAssemblyState = &ia;
    gpInfo.pViewportState = &vp;
    gpInfo.pRasterizationState = &rs;
    gpInfo.pMultisampleState = &ms;
    gpInfo.pColorBlendState = &cb;
    gpInfo.pDynamicState = &dyn;
    gpInfo.layout = pipeLayout_;
    gpInfo.renderPass = renderPass_;
    gpInfo.subpass = 0;

    VkResult pipeRes = CreateGraphicsPipelines_(device_, VK_NULL_HANDLE, 1, &gpInfo, nullptr, &pipeline_);
    DestroyShaderModule_(device_, fragMod, nullptr);
    if (pipeRes != VK_SUCCESS) {
        DestroyShaderModule_(device_, vertMod, nullptr);
        ALOGW("AFME-DEPTH: CreateGraphicsPipelines (1x) failed (%d)", (int)pipeRes);
        destroy(); failed_ = true; return false;
    }

    // Optional MSAA (2x/4x) depth pipeline sharing exact same descriptor/pipeline layout
    VkShaderModule fragMsMod = VK_NULL_HANDLE;
    smInfo.codeSize = sizeof(kDepthBlitMsFragSpv);
    smInfo.pCode = kDepthBlitMsFragSpv;
    if (CreateShaderModule_(device_, &smInfo, nullptr, &fragMsMod) == VK_SUCCESS) {
        stages[1].module = fragMsMod;
        VkResult msRes = CreateGraphicsPipelines_(device_, VK_NULL_HANDLE, 1, &gpInfo, nullptr, &pipelineMs_);
        DestroyShaderModule_(device_, fragMsMod, nullptr);
        if (msRes != VK_SUCCESS) {
            ALOGW("AFME-DEPTH: CreateGraphicsPipelines (MSAA) failed (%d) — 1x depth still active", (int)msRes);
            pipelineMs_ = VK_NULL_HANDLE;
        }
    }
    DestroyShaderModule_(device_, vertMod, nullptr);

    // 6. Destination ImageView & Framebuffer on dstAhbImage
    VkImageViewCreateInfo ivInfo = {};
    ivInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivInfo.image = dstAhbImage;
    ivInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivInfo.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    if (CreateImageView_(device_, &ivInfo, nullptr, &dstView_) != VK_SUCCESS) {
        destroy(); failed_ = true; return false;
    }

    VkFramebufferCreateInfo fbInfo = {};
    fbInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbInfo.renderPass = renderPass_;
    fbInfo.attachmentCount = 1;
    fbInfo.pAttachments = &dstView_;
    fbInfo.width = width_;
    fbInfo.height = height_;
    fbInfo.layers = 1;
    if (CreateFramebuffer_(device_, &fbInfo, nullptr, &framebuffer_) != VK_SUCCESS) {
        destroy(); failed_ = true; return false;
    }

    {
        std::lock_guard<std::mutex> lock(gBlittersMu);
        if (std::find(gActiveBlitters.begin(), gActiveBlitters.end(), this) == gActiveBlitters.end()) {
            gActiveBlitters.push_back(this);
        }
    }

    ready_ = true;
    ALOGI("AFME-DEPTH: Vulkan SPIR-V depth blitter ready (%ux%u -> 24-bit RGB AHB, msaa=%d)",
          width_, height_, pipelineMs_ != VK_NULL_HANDLE ? 1 : 0);
    return true;
}

void DepthBlitter::evictImage(VkImage img) {
    if (device_ == VK_NULL_HANDLE || !DestroyImageView_) return;
    auto it = srcViews_.find(img);
    if (it != srcViews_.end()) {
        if (it->second.view != VK_NULL_HANDLE) {
            DestroyImageView_(device_, it->second.view, nullptr);
        }
        srcViews_.erase(it);
    }
}

void DepthBlitter::destroy() {
    {
        std::lock_guard<std::mutex> lock(gBlittersMu);
        gActiveBlitters.erase(std::remove(gActiveBlitters.begin(), gActiveBlitters.end(), this),
                              gActiveBlitters.end());
    }
    if (device_ != VK_NULL_HANDLE) {
        for (auto& kv : srcViews_) {
            if (kv.second.view != VK_NULL_HANDLE && DestroyImageView_) {
                DestroyImageView_(device_, kv.second.view, nullptr);
            }
        }
        srcViews_.clear();
        if (framebuffer_ && DestroyFramebuffer_) DestroyFramebuffer_(device_, framebuffer_, nullptr);
        if (dstView_ && DestroyImageView_)       DestroyImageView_(device_, dstView_, nullptr);
        if (pipelineMs_ && DestroyPipeline_)     DestroyPipeline_(device_, pipelineMs_, nullptr);
        if (pipeline_ && DestroyPipeline_)       DestroyPipeline_(device_, pipeline_, nullptr);
        if (renderPass_ && DestroyRenderPass_)   DestroyRenderPass_(device_, renderPass_, nullptr);
        if (pipeLayout_ && DestroyPipelineLayout_) DestroyPipelineLayout_(device_, pipeLayout_, nullptr);
        if (descPool_ && DestroyDescriptorPool_) DestroyDescriptorPool_(device_, descPool_, nullptr);
        if (descLayout_ && DestroyDescriptorSetLayout_) DestroyDescriptorSetLayout_(device_, descLayout_, nullptr);
        if (sampler_ && DestroySampler_)         DestroySampler_(device_, sampler_, nullptr);
    }
    framebuffer_ = VK_NULL_HANDLE;
    dstView_ = VK_NULL_HANDLE;
    pipelineMs_ = VK_NULL_HANDLE;
    pipeline_ = VK_NULL_HANDLE;
    renderPass_ = VK_NULL_HANDLE;
    pipeLayout_ = VK_NULL_HANDLE;
    descPool_ = VK_NULL_HANDLE;
    descLayout_ = VK_NULL_HANDLE;
    sampler_ = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < kDescRingSize; i++) descSets_[i] = VK_NULL_HANDLE;
    ready_ = false;
}

bool DepthBlitter::recordBlit(VkCommandBuffer cmd, const shark::lapis_vk::SceneTap& tap) {
    if (!ready_ || cmd == VK_NULL_HANDLE || !tap.depthValid || tap.depthImage == VK_NULL_HANDLE) {
        return false;
    }
    const bool isMsaa = (tap.depthSamples > VK_SAMPLE_COUNT_1_BIT);
    VkPipeline usePipe = isMsaa ? pipelineMs_ : pipeline_;
    if (usePipe == VK_NULL_HANDLE) {
        return false;
    }

    // Look up or lazily create depth-only VkImageView for tap.depthImage
    VkImageView srcView = VK_NULL_HANDLE;
    auto it = srcViews_.find(tap.depthImage);
    if (it != srcViews_.end() && it->second.format == tap.depthFormat) {
        srcView = it->second.view;
    } else {
        if (it != srcViews_.end() && it->second.view != VK_NULL_HANDLE) {
            DestroyImageView_(device_, it->second.view, nullptr);
            srcViews_.erase(it);
        }
        VkImageViewCreateInfo ivInfo = {};
        ivInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivInfo.image = tap.depthImage;
        ivInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivInfo.format = tap.depthFormat;
        ivInfo.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        if (CreateImageView_(device_, &ivInfo, nullptr, &srcView) != VK_SUCCESS) {
            return false;
        }
        srcViews_[tap.depthImage] = { srcView, tap.depthFormat };
    }

    VkDescriptorSet set = descSets_[descCursor_ % kDescRingSize];
    descCursor_++;

    VkDescriptorImageInfo dii = {};
    dii.sampler = sampler_;
    dii.imageView = srcView;
    dii.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet write = {};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &dii;
    UpdateDescriptorSets_(device_, 1, &write, 0, nullptr);

    const VkImageAspectFlags barrierAspect = depthBarrierAspect(tap.depthFormat);

    // Transition depth image -> DEPTH_STENCIL_READ_ONLY_OPTIMAL
    VkImageMemoryBarrier toRead = {};
    toRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toRead.oldLayout = tap.depthLayout;
    toRead.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    toRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toRead.image = tap.depthImage;
    toRead.subresourceRange = { barrierAspect, 0, 1, 0, 1 };
    toRead.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    toRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    CmdPipelineBarrier_(cmd,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                        0, 0, nullptr, 0, nullptr, 1, &toRead);

    VkRenderPassBeginInfo rpBegin = {};
    rpBegin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpBegin.renderPass = renderPass_;
    rpBegin.framebuffer = framebuffer_;
    rpBegin.renderArea = { {0, 0}, {width_, height_} };
    CmdBeginRenderPass_(cmd, &rpBegin, VK_SUBPASS_CONTENTS_INLINE);

    CmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, usePipe);
    CmdBindDescriptorSets_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout_, 0, 1, &set, 0, nullptr);

    VkViewport viewport = {};
    viewport.width = static_cast<float>(width_);
    viewport.height = static_cast<float>(height_);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    CmdSetViewport_(cmd, 0, 1, &viewport);

    VkRect2D scissor = { {0, 0}, {width_, height_} };
    CmdSetScissor_(cmd, 0, 1, &scissor);

    const float pc[4] = {
        tap.flipX ? 1.0f : 0.0f,
        tap.flipY ? 1.0f : 0.0f,
        tap.depthReversed ? 1.0f : 0.0f,
        0.0f
    };
    CmdPushConstants_(cmd, pipeLayout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
    CmdDraw_(cmd, 3, 1, 0, 0);
    CmdEndRenderPass_(cmd);

    // Restore depth image layout for the game's next frame
    VkImageMemoryBarrier toOrig = {};
    toOrig.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toOrig.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    toOrig.newLayout = tap.depthLayout;
    toOrig.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toOrig.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toOrig.image = tap.depthImage;
    toOrig.subresourceRange = { barrierAspect, 0, 1, 0, 1 };
    toOrig.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toOrig.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_MEMORY_READ_BIT;
    CmdPipelineBarrier_(cmd,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        0, 0, nullptr, 0, nullptr, 1, &toOrig);
    return true;
}

}  // namespace vk_depth
}  // namespace shark
