// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "vk_fixture.hpp"

#include <cstdio>
#include <memory>
#include <mutex>

namespace cynlmm::test {

cynnl::vk::HeadlessHost* vkHost() {
    static std::unique_ptr<cynnl::vk::HeadlessHost> host;
    static std::once_flag once;
    std::call_once(once, [] {
        cynnl::vk::HeadlessHostOptions o;
        o.printDeviceSummary = true;
        auto r = cynnl::vk::HeadlessHost::create(o);
        if (r.ok()) {
            host = std::move(r.value());
        } else {
            std::printf("[vk] no usable Vulkan device: %s (GPU tests skipped)\n", r.status().message.c_str());
        }
    });
    return host.get();
}

} // namespace cynlmm::test
