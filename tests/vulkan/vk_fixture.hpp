// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Headless Vulkan device for the GPU tests (CYNNL_VK_DEVICE=<name> picks a device, e.g. "AMD").
// Tests are skipped (with a message) when no Vulkan 1.3 device is usable.

#pragma once

#include "cynnl/vk/headless_host.hpp"

namespace cynlmm::test {

// nullptr when no device.
[[nodiscard]] cynnl::vk::HeadlessHost* vkHost();

} // namespace cynlmm::test
