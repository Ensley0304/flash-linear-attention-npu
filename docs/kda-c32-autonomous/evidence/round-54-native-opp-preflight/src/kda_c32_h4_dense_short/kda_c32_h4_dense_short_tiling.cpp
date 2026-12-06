// Generated thin host entry; the shared processor owns all validation/geometry.
#include "kda_c32_h4_dense_short_tiling.h"
#include "../../chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_tiling_processor.h"
namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context) {
    return TilingKdaC32Native(context,KdaC32Native::Variant::H4DenseShort);
}
IMPL_OP_OPTILING(KdaC32H4DenseShort).Tiling(Tiling)
    .TilingParse<KdaC32NativeCompileInfo>(ParseKdaC32Native);
}
