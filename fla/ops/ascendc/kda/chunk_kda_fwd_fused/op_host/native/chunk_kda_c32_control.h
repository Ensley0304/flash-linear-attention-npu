// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
namespace KdaC32Core {
struct Control {
    bool enabled,frozen,valid;
    int64_t requested;
    // L2_DFX_PHASE_1 can return a cached executor before L0 runs. The control
    // must therefore be present in both outer L2 and inner OpType cache keys.
    uint64_t CacheIdentity() const {
        if(!enabled)return 1;
        if(frozen)return 2;
        return valid ? 1024+uint64_t(requested):3;
    }
};
inline Control ReadControl() {
    const char* enabled=std::getenv("KDA_A3_C32_NATIVE");
    const char* mode=std::getenv("KDA_C32_CORE_MODE");
    const char* hint=std::getenv("KDA_C32_ACTIVE_AIC");
    Control c{enabled==nullptr || std::strcmp(enabled,"0")!=0,
        mode!=nullptr && std::strcmp(mode,"frozen")==0,true,0};
    if(hint!=nullptr) {
        if(std::strcmp(hint,"20")==0)c.requested=20;
        else if(std::strcmp(hint,"24")==0)c.requested=24;
        else if(std::strcmp(hint,"0")!=0)c.valid=false;
    }
    return c;
}
} // namespace KdaC32Core
