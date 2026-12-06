// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <register/tilingdata_base.h>
namespace optiling {
BEGIN_TILING_DATA_DEF(KdaC32NativeTilingData)
TILING_DATA_FIELD_DEF(uint64_t,heads);
TILING_DATA_FIELD_DEF(uint64_t,chunks);
TILING_DATA_FIELD_DEF(uint64_t,dual);
TILING_DATA_FIELD_DEF(uint64_t,hasInitial);
TILING_DATA_FIELD_DEF(uint64_t,exportState);
TILING_DATA_FIELD_DEF(uint64_t,sequences);
TILING_DATA_FIELD_DEF_ARR(int64_t,4,cu);
END_TILING_DATA_DEF;
struct KdaC32NativeCompileInfo {};
} // namespace optiling
