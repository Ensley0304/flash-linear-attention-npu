# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# -----------------------------------------------------------------------------------------------------------
add_op_to_compiled_list()

# Internal variants have distinct compile-time pipelines. Include their OpDefs,
# tiling and kernels even for --ops=chunk_kda_fwd filtered packages.
set(_kda_native_variants
    "fla/ops/ascendc/kda/kda_c32_h4_dense_short;fla/ops/ascendc/kda/kda_c32_h4_dense_long;fla/ops/ascendc/kda/kda_c32_h4_cu_short;fla/ops/ascendc/kda/kda_c32_h4_cu_long;fla/ops/ascendc/kda/kda_c32_h8_dense;fla/ops/ascendc/kda/kda_c32_h8_cu_short;fla/ops/ascendc/kda/kda_c32_h8_cu_long;fla/ops/ascendc/kda/kda_c32_h4_dense_short_tail;fla/ops/ascendc/kda/kda_c32_h4_dense_long_tail;fla/ops/ascendc/kda/kda_c32_h4_cu_short_tail;fla/ops/ascendc/kda/kda_c32_h4_cu_long_tail;fla/ops/ascendc/kda/kda_c32_h8_dense_tail;fla/ops/ascendc/kda/kda_c32_h8_cu_short_tail;fla/ops/ascendc/kda/kda_c32_h8_cu_long_tail"
    )
list(APPEND _kda_native_variants
    fla/ops/ascendc/kda/kda_c32_core_h4_dense_short
    fla/ops/ascendc/kda/kda_c32_core_h4_dense_long
    fla/ops/ascendc/kda/kda_c32_core_h4_cu_short
    fla/ops/ascendc/kda/kda_c32_core_h4_cu_long
    fla/ops/ascendc/kda/kda_c32_core_h8_dense
    fla/ops/ascendc/kda/kda_c32_core_h8_cu_short
    fla/ops/ascendc/kda/kda_c32_core_h8_cu_long
    fla/ops/ascendc/kda/kda_c32_core_h4_dense_short_tail
    fla/ops/ascendc/kda/kda_c32_core_h4_dense_long_tail
    fla/ops/ascendc/kda/kda_c32_core_h4_cu_short_tail
    fla/ops/ascendc/kda/kda_c32_core_h4_cu_long_tail
    fla/ops/ascendc/kda/kda_c32_core_h8_dense_tail
    fla/ops/ascendc/kda/kda_c32_core_h8_cu_short_tail
    fla/ops/ascendc/kda/kda_c32_core_h8_cu_long_tail
)
set(_native_build_all FALSE)
if (NOT DEFINED ASCEND_OP_NAME OR "${ASCEND_OP_NAME}" STREQUAL ""
        OR "${ASCEND_OP_NAME}" STREQUAL "all" OR "${ASCEND_OP_NAME}" STREQUAL "ALL")
    set(_native_build_all TRUE)
endif()
if (NOT _native_build_all)
    foreach(_native_dep ${_kda_native_variants})
        get_filename_component(_native_name "${_native_dep}" NAME)
        if (NOT ${_native_name} IN_LIST ASCEND_OP_NAME)
            add_subdirectory("${CMAKE_SOURCE_DIR}/${_native_dep}/op_host"
                "${CMAKE_BINARY_DIR}/kda_c32_native_deps/${_native_name}")
        endif()
    endforeach()
endif()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        chunk_kda_fwd_fused_def.cpp
    )
endif()

add_modules_sources(OPTYPE chunk_kda_fwd_fused ACLNNTYPE aclnn_exclude)
add_ops_compile_options(
    OP_NAME ChunkKdaFwdFused
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
)
