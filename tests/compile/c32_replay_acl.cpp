#include <acl/acl.h>
#include <cstdint>
// Use current torch_npu stream; Python owns every tensor and allocation.
extern "C" int replay_load(const char *path,const char *name,void **bin,void **func) {
    auto e=aclrtBinaryLoadFromFile(path,nullptr,reinterpret_cast<aclrtBinHandle *>(bin));
    if(e) return e;
    return aclrtBinaryGetFunction(reinterpret_cast<aclrtBinHandle>(*bin),
        name,reinterpret_cast<aclrtFuncHandle *>(func));
}
extern "C" int replay_launch(void *func,uint32_t blocks,void *stream,void **args) {
    return aclrtLaunchKernelWithHostArgs(reinterpret_cast<aclrtFuncHandle>(func),
        blocks,reinterpret_cast<aclrtStream>(stream),nullptr,args,13*sizeof(void *),nullptr,0);
}
// Private explicit-sync ABI. The caller obtains the address once, on the same
// current device, via aclrtGetHardwareSyncAddr and appends it after 13 pointers.
extern "C" int replay_launch_sync(void *func,uint32_t blocks,void *stream,void **args) {
    return aclrtLaunchKernelWithHostArgs(reinterpret_cast<aclrtFuncHandle>(func),
        blocks,reinterpret_cast<aclrtStream>(stream),nullptr,args,14*sizeof(void *),nullptr,0);
}
