// Generated internal OpDef; public ACLNN signatures are unchanged.
#include "../../chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_definition.h"
namespace ops {
class KdaC32H4DenseLongTail : public OpDef {
public:
    explicit KdaC32H4DenseLongTail(const char* name) : OpDef(name) {KdaC32Native::Define(*this);}
};
OP_ADD(KdaC32H4DenseLongTail);
}
