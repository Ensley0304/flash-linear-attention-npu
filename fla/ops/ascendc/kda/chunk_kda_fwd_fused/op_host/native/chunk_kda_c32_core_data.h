// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <register/tilingdata_base.h>
namespace optiling {
BEGIN_TILING_DATA_DEF(KdaC32CoreTilingData)
TILING_DATA_FIELD_DEF(uint64_t,heads);
TILING_DATA_FIELD_DEF(uint64_t,chunks);
TILING_DATA_FIELD_DEF(uint64_t,dual);
TILING_DATA_FIELD_DEF(uint64_t,hasInitial);
TILING_DATA_FIELD_DEF(uint64_t,exportState);
TILING_DATA_FIELD_DEF(uint64_t,sequences);
TILING_DATA_FIELD_DEF_ARR(int64_t,4,cu);
TILING_DATA_FIELD_DEF(uint64_t,version);
TILING_DATA_FIELD_DEF(uint64_t,family);
TILING_DATA_FIELD_DEF(uint64_t,activeAic);
TILING_DATA_FIELD_DEF(uint64_t,scoreAic);
TILING_DATA_FIELD_DEF(uint64_t,consumerAic);
TILING_DATA_FIELD_DEF(uint64_t,prepareAiv);
TILING_DATA_FIELD_DEF(uint64_t,consumerAiv);
TILING_DATA_FIELD_DEF(uint64_t,valueBands);
TILING_DATA_FIELD_DEF(uint64_t,slots);
TILING_DATA_FIELD_DEF(uint64_t,logicalTasks);
TILING_DATA_FIELD_DEF(uint64_t,layoutId);
END_TILING_DATA_DEF;

} // namespace optiling
