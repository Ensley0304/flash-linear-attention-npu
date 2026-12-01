// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL numerical test of the S2 inverse substep, not a production launch.
#include <acl/acl.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
constexpr int Width = 32;
constexpr int Count = Width * Width;

#define CHECK(call) do { \
    aclError status = (call); \
    if (status != ACL_SUCCESS) { \
        std::fprintf(stderr, "%s failed: %d %s\n", #call, status, aclGetRecentErrMsg()); \
        return 2; \
    } \
} while (false)
} // namespace

int main(int argc, char **argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s inverse_device.o\n", argv[0]);
        return 2;
    }
    std::vector<float> negativeLowerByColumn(Count, 0.0F);
    std::vector<float> identity(Count, 0.0F), expected(Count, 0.0F), actual(Count);
    for (int row = 0; row < Width; ++row) {
        expected[row * Width + row] = 1.0F;
        identity[row * Width + row] = 1.0F;
        for (int col = 0; col < row; ++col) {
            const float l = 0.003F * static_cast<float>((row + 3 * col) % 7 + 1);
            negativeLowerByColumn[col * Width + row] = -l;
        }
    }
    for (int row = 1; row < Width; ++row) {
        for (int previous = 0; previous < row; ++previous) {
            const float coefficient = negativeLowerByColumn[previous * Width + row];
            for (int col = 0; col < Width; ++col) {
                expected[row * Width + col] += coefficient * expected[previous * Width + col];
            }
        }
    }
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary = nullptr;
    CHECK(aclrtBinaryLoadFromFile(argv[1], nullptr, &binary));
    aclrtFuncHandle function = nullptr;
    CHECK(aclrtBinaryGetFunction(binary, "chunk_kda_fwd_c32_inverse_compile_probe", &function));
    void *deviceOutput = nullptr, *deviceInput = nullptr, *deviceIdentity = nullptr;
    CHECK(aclrtMalloc(&deviceOutput, actual.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&deviceInput, negativeLowerByColumn.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&deviceIdentity, identity.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(deviceInput, negativeLowerByColumn.size() * sizeof(float),
                      negativeLowerByColumn.data(), negativeLowerByColumn.size() * sizeof(float),
                      ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(deviceIdentity, identity.size() * sizeof(float),
                      identity.data(), identity.size() * sizeof(float),
                      ACL_MEMCPY_HOST_TO_DEVICE));
    void *args[] = {deviceOutput, deviceInput, deviceIdentity};
    CHECK(aclrtLaunchKernelWithHostArgs(function, 1, stream, nullptr,
                                        args, sizeof(args), nullptr, 0));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(actual.data(), actual.size() * sizeof(float), deviceOutput,
                      actual.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
    float maxAbs = 0.0F;
    for (int index = 0; index < Count; ++index) {
        if (!std::isfinite(actual[index])) {
            std::fprintf(stderr, "nonfinite at %d\n", index);
            return 1;
        }
        maxAbs = std::max(maxAbs, std::abs(actual[index] - expected[index]));
    }
    std::printf("inverse32 max_abs_error=%g diag=(%g,%g,%g) lower=(%g,%g)\n",
        maxAbs, actual[0], actual[33], actual[Count - 1], actual[Width], actual[2 * Width]);
    CHECK(aclrtFree(deviceOutput));
    CHECK(aclrtFree(deviceInput));
    CHECK(aclrtFree(deviceIdentity));
    CHECK(aclrtBinaryUnLoad(binary));
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
    return maxAbs < 1.0e-5F ? 0 : 1;
}
