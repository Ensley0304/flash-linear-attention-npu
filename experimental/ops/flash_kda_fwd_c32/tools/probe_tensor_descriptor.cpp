// SDK CPU descriptor semantics only: no aclInit/SetDevice/context/kernel calls.
#include "aclnn/acl_meta.h"
#include "aclnn/opdev/common_types.h"
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>
int main() {
    std::vector<uint16_t> storage(2048);
    const int64_t dims[]={1,1,4,128},strides[]={512,512,128,1},extent[]={2048};
    auto* tensor=aclCreateTensor(dims,4,ACL_BF16,strides,256,ACL_FORMAT_ND,extent,1,storage.data());
    assert(tensor!=nullptr);
    auto* base=static_cast<uint8_t*>(tensor->GetStorageAddr());
    auto* data=static_cast<uint8_t*>(tensor->GetData());
    assert(base==reinterpret_cast<uint8_t*>(storage.data()));
    assert(tensor->GetViewOffset()==256 && tensor->Numel()==512 && tensor->GetStorageShape().GetShapeSize()==2048);
    assert(data==base+256*sizeof(uint16_t));
    std::cout<<"{\"view_offset_elements\":"<<tensor->GetViewOffset()<<",\"storage_offset\":"<<tensor->GetStorageOffset()
        <<",\"storage_elements\":"<<tensor->GetStorageShape().GetShapeSize()<<",\"view_elements\":"<<tensor->Numel()
        <<",\"GetData_minus_storage_bytes\":"<<(data-base)<<",\"no_device_context_API\":true}"<<std::endl;
    return aclDestroyTensor(tensor);
}
