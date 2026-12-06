// Generated thin host entry; the shared processor owns all validation/geometry.
#include "kda_c32_core_h4_dense_short_tail_tiling.h"
#include "../op_kernel/kda_c32_core_h4_dense_short_tail_tiling_key.h"
#include "../../chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_core_processor.h"
namespace optiling {
using namespace KdaC32Native;
static ge::graphStatus Tiling(gert::TilingContext* context) {
    uint64_t active=0;const auto status=TilingKdaC32Core(context,KdaC32Native::Variant::H4DenseTailShort,active);
    if(status==ge::GRAPH_SUCCESS) {
        const uint64_t key=GET_TPL_TILING_KEY(uint64_t(8),active);context->SetTilingKey(key);
        const char* audit=std::getenv("KDA_C32_CORE_AUDIT");
        if(audit!=nullptr && std::strcmp(audit,"1")==0)
            std::fprintf(stderr,"KDA_CORE_SDK variant=8 active=%llu key=%llu block=%llu mix=%llu\n",
                (unsigned long long)active,(unsigned long long)key,
                (unsigned long long)active,(unsigned long long)(2*active));
    }
    return status;
}
IMPL_OP_OPTILING(KdaC32CoreH4DenseShortTail).Tiling(Tiling)
    .TilingParse<KdaC32NativeCompileInfo>(ParseKdaC32Native);
}
