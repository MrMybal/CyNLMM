---
id: troubleshooting
title: Troubleshooting
description: Resolve missing dependencies, invalid assets, coordinate problems and GPU startup delays.
section: Guides
parent: overview
order: 7
revision: 1
previous: performance
next:
---

## CMake cannot find CyNNL {#dependency}

Check that `CYNNL_DIR` points to the unmodified CyNNL 0.4.0 source root and contains `include/cynnl/core/executor.hpp`. With `CYNLMM_USE_INSTALLED_CYNNL=ON`, provide the installed package through `CMAKE_PREFIX_PATH` instead. For Vulkan, the dependency must expose both `cynnl::core` and `cynnl::vk`.

If the preset schema is rejected, use CMake 3.25+ or the explicit [configure command](doc:quickstart#build). If compiler discovery fails on Windows, run from an x64 developer shell. To work without GPU tools, set `CYNLMM_ENABLE_VULKAN=OFF`.

## The asset cannot be loaded {#asset}

Check the `Result` and report its status message to the user. Confirm that the file is a `.cynlmm` asset with format version 1, not a `.cynnl` network. A checksum mismatch indicates damaged or inconsistent bytes: copy or bake the asset again rather than bypassing validation. A valid load must also pass network-shape and normalization checks.

## The character moves in the wrong direction or scale {#coordinates}

Check metres, +Y up, +Z forward, quaternion order `(w,x,y,z)` and the host's world/local transforms. `DesiredMotion` uses world-space planar velocity. BVH import uses `--bvh-scale` and `--bvh-zup`; apply conversion once, not again to already-converted motion. Follow the [coordinate reference](doc:data-format#coordinates).

If motion speed changes with render rate, use CPU `update(dt)` or accumulate fixed 60 Hz ticks for Vulkan. Read the pose after updating. Keep session IDs valid and avoid using stale spans after another update.

## GPU startup is slow or unavailable {#gpu}

First pipeline creation can be much slower than steady-state animation. Reuse a persistent `VkPipelineCache` and compare subsequent creation times. Check actual device capabilities and the selected inference backend rather than relying solely on the reported Vulkan version. Review returned statuses from creation and recorded operations. A CPU-only build cannot satisfy `--backend gpu`.

For pose differences, match CPU parity mode and FP16 emulation to the GPU configuration. Normal CPU mode includes foot locking and different transitions; a direct comparison with that mode is not a GPU parity test.

## Further help {#help}

Consult the [version notes](https://github.com/MrMybal/CyNLMM/blob/main/VERSION.md) and [issue tracker](https://github.com/MrMybal/CyNLMM/issues). Include the CyNLMM/CyNNL versions, relevant build options, backend, a small reproducible motion sample and the returned error. Use demonstration data and portable filenames when sharing an example.
