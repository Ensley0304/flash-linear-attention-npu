// Generated internal OpDef; public ACLNN signatures are unchanged.
#include "../../chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_definition.h"
namespace ops {
class KdaC32CoreH4DenseLongTail : public OpDef {
public:
    explicit KdaC32CoreH4DenseLongTail(const char* name) : OpDef(name) {KdaC32Native::Define(*this);this->Attr("requested_aic").AttrType(OPTIONAL).Int(0);}
};
OP_ADD(KdaC32CoreH4DenseLongTail);
}
