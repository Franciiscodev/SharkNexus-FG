/*
 * Copyright (C) 2026 SharkSpace-HyperOS-Port
 * SPDX-License-Identifier: Apache-2.0
 *
 * Lightweight Vulkan fullscreen render pass that samples a game's depth image
 * (D32F / D24S8 / D16) and exports linearized 24-bit RGB + sky-alpha depth
 * into an R8G8B8A8_UNORM AHardwareBuffer readable by GLES Depth-Aware Kelir
 * and SGSR 2 Temporal.
 */
#ifndef SHARK_VK_DEPTH_H
#define SHARK_VK_DEPTH_H

#include <vulkan/vulkan.h>
#include <cstdint>
#include <unordered_map>

#include "shark_lapis_vk.h"

namespace shark {
namespace vk_depth {

class DepthBlitter {
public:
    bool init(VkDevice device, PFN_vkGetDeviceProcAddr nextGipa,
              VkImage dstAhbImage, uint32_t width, uint32_t height);
    void destroy();

    bool ready() const { return ready_; }
    bool failed() const { return failed_; }

    /** Record the depth barrier + fullscreen depth_blit render pass into @p cmd. */
    bool recordBlit(VkCommandBuffer cmd, const shark::lapis_vk::SceneTap& tap);

    /** Evict a cached depth VkImageView before the game destroys its VkImage. */
    void evictImage(VkImage img);

private:
    static constexpr uint32_t kDescRingSize = 4;

    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    bool ready_ = false;
    bool failed_ = false;

    // Resolved directly via next_vkGetDeviceProcAddr (never through Lapis hooks)
    PFN_vkCreateShaderModule        CreateShaderModule_ = nullptr;
    PFN_vkDestroyShaderModule       DestroyShaderModule_ = nullptr;
    PFN_vkCreateSampler             CreateSampler_ = nullptr;
    PFN_vkDestroySampler            DestroySampler_ = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout_ = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout_ = nullptr;
    PFN_vkCreateDescriptorPool      CreateDescriptorPool_ = nullptr;
    PFN_vkDestroyDescriptorPool     DestroyDescriptorPool_ = nullptr;
    PFN_vkAllocateDescriptorSets    AllocateDescriptorSets_ = nullptr;
    PFN_vkUpdateDescriptorSets      UpdateDescriptorSets_ = nullptr;
    PFN_vkCreatePipelineLayout      CreatePipelineLayout_ = nullptr;
    PFN_vkDestroyPipelineLayout     DestroyPipelineLayout_ = nullptr;
    PFN_vkCreateRenderPass          CreateRenderPass_ = nullptr;
    PFN_vkDestroyRenderPass         DestroyRenderPass_ = nullptr;
    PFN_vkCreateGraphicsPipelines   CreateGraphicsPipelines_ = nullptr;
    PFN_vkDestroyPipeline           DestroyPipeline_ = nullptr;
    PFN_vkCreateImageView           CreateImageView_ = nullptr;
    PFN_vkDestroyImageView          DestroyImageView_ = nullptr;
    PFN_vkCreateFramebuffer         CreateFramebuffer_ = nullptr;
    PFN_vkDestroyFramebuffer        DestroyFramebuffer_ = nullptr;
    PFN_vkCmdBeginRenderPass        CmdBeginRenderPass_ = nullptr;
    PFN_vkCmdEndRenderPass          CmdEndRenderPass_ = nullptr;
    PFN_vkCmdBindPipeline           CmdBindPipeline_ = nullptr;
    PFN_vkCmdBindDescriptorSets     CmdBindDescriptorSets_ = nullptr;
    PFN_vkCmdPushConstants          CmdPushConstants_ = nullptr;
    PFN_vkCmdSetViewport            CmdSetViewport_ = nullptr;
    PFN_vkCmdSetScissor             CmdSetScissor_ = nullptr;
    PFN_vkCmdDraw                   CmdDraw_ = nullptr;
    PFN_vkCmdPipelineBarrier        CmdPipelineBarrier_ = nullptr;

    VkSampler             sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout descLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool      descPool_ = VK_NULL_HANDLE;
    VkDescriptorSet       descSets_[kDescRingSize] = {};
    uint32_t              descCursor_ = 0;
    VkPipelineLayout      pipeLayout_ = VK_NULL_HANDLE;
    VkRenderPass          renderPass_ = VK_NULL_HANDLE;
    VkPipeline            pipeline_ = VK_NULL_HANDLE;
    VkPipeline            pipelineMs_ = VK_NULL_HANDLE;
    VkImageView           dstView_ = VK_NULL_HANDLE;
    VkFramebuffer         framebuffer_ = VK_NULL_HANDLE;

    struct CachedView {
        VkImageView view = VK_NULL_HANDLE;
        VkFormat    format = VK_FORMAT_UNDEFINED;
    };
    std::unordered_map<VkImage, CachedView> srcViews_;
};

/** Notify active blitters before a game VkImage is destroyed. */
void notifyImageDestroyed(VkDevice device, VkImage img);

}  // namespace vk_depth
}  // namespace shark

#endif  // SHARK_VK_DEPTH_H
