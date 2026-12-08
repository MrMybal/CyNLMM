---
id: data-format
title: Coordinates and asset format
description: Understand the skeleton, feature vectors, binary sections and validation.
section: Reference
parent: overview
order: 5
revision: 1
previous: gpu-runtime
next: performance
---

## Coordinates and skeleton {#coordinates}

Use metres and seconds, a right-handed coordinate system, +Y up, +Z forward and +X towards the character's left. Convert centimetres or Z-up coordinates at the host boundary. Quaternions are active rotations stored as `(w, x, y, z)`. Simulation ticks run at 60 Hz.

The neutral skeleton contains 21 bones. Bone 0 is the ground-level, yaw-only simulation root; bone 1 is Hips. Bones 2–4 are Spine, Spine1 and Head. Bones 5–12 are left/right Shoulder, Arm, ForeArm and Hand; bones 13–20 are left/right UpLeg, Leg, Foot and Toe.

## Features, state and pose {#vectors}

The 27 matching features are expressed in the current root frame and normalized by group:

| Range | Content | Matching weight |
| --- | --- | --- |
| `[0,6)` | Left/right foot positions | 0.75 |
| `[6,12)` | Foot velocities | 1.0 |
| `[12,15)` | Hip velocity | 1.0 |
| `[15,21)` | Future root x/z positions at +12, +24 and +36 frames | 1.0 |
| `[21,27)` | Future x/z facing directions at those frames | 1.5 |

The normalized motion state is 59 floats: 27 features plus 32 latent values. The decoded pose contains 128 floats:

| Range | Content |
| --- | --- |
| `[0,120)` | Local rotations for bones 1–20, continuous 6D representation with two columns and Gram–Schmidt reconstruction. |
| `[120,123)` | Local hip position. |
| `[123,126)` | Root x/z velocity and angular velocity about +Y. |
| `[126,128)` | Left/right foot-contact probabilities. |

This training/output vector differs from the GPU's 96-float `GpuAgentPose`, which contains decoded quaternions. Do not interchange their strides.

## Binary container {#container}

`.cynlmm` is little-endian, format version 1. Sections are 64-byte aligned. The 64-byte header contains magic `CYNLMM\0\n` in an eight-byte field, format version, flags, section count, header size, total size, payload CRC32, header CRC32 and reserved bytes. The section table starts at offset 64, with 32 bytes per entry: tag, flags, 64-bit offset/size, CRC32 and reserved field.

| Section | Contents |
| --- | --- |
| `SKEL` | Bone names, parents and rest offsets. |
| `FEAT` | Layout constants, tick rate and matching weights. |
| `NORM` | Feature, latent, pose and delta normalization. |
| `NDEC` | CyNNL Decompressor network with EMA weights. |
| `NSTP` | Stepper network. |
| `NPRJ` | Projector network. |
| `INFO` | UTF-8 `key=value` bake information and metrics. |

CRC32 protects the header, payload and sections against accidental corruption; it is not an authenticity signature. `loadAsset` checks the format/size (maximum 256 MiB), checksums, network dimensions and normalization consistency. Handle `ChecksumMismatch`, `InvalidFormat` and other returned statuses in the host.

## Public serialization API {#api}

Include `cynlmm/core/asset.hpp`. `loadAsset(path)` and `deserializeAsset(bytes)` return `Result<LmmAsset>`. `saveAsset(asset, path)` returns `Status` and writes through a temporary file before renaming. `serializeAsset(asset)` returns a byte vector result. Call `LmmAsset::validate()` when constructing or modifying an asset in memory.

The INFO `source` field can record BVH input names. Choose portable demonstration filenames for assets that you distribute.
