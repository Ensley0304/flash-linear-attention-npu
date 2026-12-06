// Generated thin host entry; the shared processor owns all validation/geometry.
#include "kda_c32_h8_cu_short_tail_tiling.h"
#include "../op_kernel/kda_c32_h8_cu_short_tail_tiling_key.h"
#include "../../chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_tiling_processor.h"
namespace optiling {
using namespace KdaC32Native;
static ge::graphStatus Tiling(gert::TilingContext* context) {
    const auto status=TilingKdaC32Native(context,KdaC32Native::Variant::H8CuTailShort);
    if(status==ge::GRAPH_SUCCESS) context->SetTilingKey(GET_TPL_TILING_KEY(uint64_t(13)));
    return status;
}
IMPL_OP_OPTILING(KdaC32H8CuShortTail).Tiling(Tiling)
    .TilingParse<KdaC32NativeCompileInfo>(ParseKdaC32Native);
}
