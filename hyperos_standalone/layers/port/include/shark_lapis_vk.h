/*
 * Copyright (C) 2025-2026 IRedDragonICY
 * Copyright (C) 2026 SharkSpace-HyperOS-Port
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 *
 * Lean, NDK-pure Vulkan frame recorder feeding IRedDragonICY's compiled Rust
 * Lapis classifier (liblapis_rs.a + lapis/classifier.cpp) inside libVkLayer_AFME.so.
 *
 * Zero AOSP private dependencies. Only armed when persist.sys.afme.hud_clean=1
 * AND shark::safety::arm(kLapis) succeeds for the current game process.
 */
#ifndef SHARK_LAPIS_VK_H
#define SHARK_LAPIS_VK_H

#include <vulkan/vulkan.h>
#include <cstdint>
#include <vector>

namespace shark {
namespace lapis_vk {

struct SceneTap {
    bool          engaged = false;        // Lapis 8-frame tracker locked onto scene S
    bool          valid = false;          // Scene VkImage is alive & ready to blit this frame
    bool          gameGenerates = false;  // Game runs its own optical flow / FG
    VkImage       sceneImage = VK_NULL_HANDLE;
    VkFormat      sceneFormat = VK_FORMAT_UNDEFINED;
    uint32_t      sceneWidth = 0;
    uint32_t      sceneHeight = 0;
    VkImageLayout sceneLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    bool          flipX = false;
    bool          flipY = false;
    // [SHARK-PATCH] Phase 16C: Pre-HUD 3D Depth Buffer D tap (for Depth AO/Fog/DoF/Outlines + SGSR2)
    bool          depthValid = false;     // Depth VkImage is alive, stored & sampleable this frame
    VkImage       depthImage = VK_NULL_HANDLE;
    VkFormat      depthFormat = VK_FORMAT_UNDEFINED;
    uint32_t              depthWidth = 0;
    uint32_t              depthHeight = 0;
    VkSampleCountFlagBits depthSamples = VK_SAMPLE_COUNT_1_BIT;
    VkImageLayout         depthLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    bool          depthReversed = false;  // True when depth cleared to 0.0 (reversed-Z)
    uint32_t      stepCount = 0;
    uint32_t      sceneId = 0;
    uint32_t      depthId = 0;
    int           tier = 0;               // 0=None, 1=A, 2=B, 3=C
    int           miss = 0;
};

/**
 * Enable Lapis recording for this process if persist.sys.afme.hud_clean=1 and
 * crash-safety sentinel permits. Safe to call repeatedly; latched once per
 * device creation.
 */
bool armForProcess();

/** True if Lapis recording is armed for this process. */
bool isArmed();

/** Register a logical Vulkan device, its real vkGetDeviceProcAddr, and memory properties. */
void onCreateDevice(VkDevice device, PFN_vkGetDeviceProcAddr nextGipa,
                    const VkPhysicalDeviceMemoryProperties* memProps = nullptr);
void onDestroyDevice(VkDevice device);

/** Register swapchain images so Lapis recognizes the presented target. */
void onCreateSwapchain(VkDevice device, VkSwapchainKHR swapchain,
                       uint32_t width, uint32_t height, VkFormat format,
                       const std::vector<VkImage>& images);
void onDestroySwapchain(VkSwapchainKHR swapchain);

/** Mark internal AFME command buffers so Lapis never records our own blits. */
void ignoreCommandBuffer(VkCommandBuffer cmd);

/**
 * Return Lapis's wrapper for a Vulkan device function name, or nullptr if
 * Lapis does not intercept it (or is not armed).
 */
PFN_vkVoidFunction getDeviceProcAddr(VkDevice device, const char* name);

/**
 * Close the recorded frame at vkQueuePresentKHR, run liblapis_rs.a Classify +
 * Tracker + SceneOrientation, and output the pre-HUD Scene tap (if any).
 */
SceneTap onPresent(VkDevice device, VkSwapchainKHR swapchain,
                   VkImage presentedImage, uint32_t width, uint32_t height);

}  // namespace lapis_vk
}  // namespace shark

#endif  // SHARK_LAPIS_VK_H
