// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL numerical test of the S0 factor substep, not a production launch.
#include <acl/acl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int Rows = 16;
constexpr int Width = 128;
constexpr int Count = Rows * Width;
constexpr float Scale = 0.08838834764831845F;

float FromBf16(uint16_t value)
{
    uint32_t bits = static_cast<uint32_t>(value) << 16U;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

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
        std::fprintf(stderr, "usage: %s factors_device.o\n", argv[0]);
        return 2;
    }
    std::vector<float> q(Count), k(Count), prefix(Count), anchor(Width, -80.0F), last(Width, -160.0F);
    for (int row = 0; row < Rows; ++row) {
        for (int col = 0; col < Width; ++col) {
            const int index = row * Width + col;
            q[index] = 0.02F * std::sin(index * 0.013F);
            k[index] = 0.02F * std::cos(index * 0.017F);
            prefix[index] = -5.0F * static_cast<float>(row + 17); // rows 16..31
        }
    }
    std::vector<uint16_t> output(6 * Count);
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary = nullptr;
    CHECK(aclrtBinaryLoadFromFile(argv[1], nullptr, &binary));
    aclrtFuncHandle function = nullptr;
    CHECK(aclrtBinaryGetFunction(binary, "chunk_kda_fwd_c32_factors_compile_probe", &function));
    void *dq = nullptr, *dk = nullptr, *dp = nullptr, *da = nullptr, *dl = nullptr, *dout = nullptr;
    CHECK(aclrtMalloc(&dq, q.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dk, k.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dp, prefix.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&da, anchor.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dl, last.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dout, output.size() * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dq, q.size() * sizeof(float), q.data(), q.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dk, k.size() * sizeof(float), k.data(), k.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dp, prefix.size() * sizeof(float), prefix.data(), prefix.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(da, anchor.size() * sizeof(float), anchor.data(), anchor.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dl, last.size() * sizeof(float), last.data(), last.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    void *args[] = {dq, dk, dp, da, dl, dout};
    CHECK(aclrtLaunchKernelWithHostArgs(function, 1, stream, nullptr,
                                        args, sizeof(args), nullptr, 0));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(output.data(), output.size() * sizeof(uint16_t), dout,
                      output.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST));

    float maxRelative = 0.0F;
    float maxTiny = 0.0F;
    for (int row = 0; row < Rows; ++row) {
        for (int col = 0; col < Width; ++col) {
            const int index = row * Width + col;
            const float g = prefix[index];
            const float a = anchor[col];
            const float values[6] = {
                Scale * q[index] * std::exp(g - a),
                k[index] * std::exp(g - a),
                k[index] * std::exp(a - g),
                Scale * q[index] * std::exp(g),
                k[index] * std::exp(g),
                k[index] * std::exp(last[col] - g),
            };
            for (int field = 0; field < 6; ++field) {
                const float got = FromBf16(output[field * Count + index]);
                if (!std::isfinite(got)) {
                    std::fprintf(stderr, "nonfinite field=%d row=%d col=%d\n", field, row, col);
                    return 1;
                }
                const float want = values[field];
                if (std::abs(want) < 1.0e-30F) {
                    maxTiny = std::max(maxTiny, std::abs(got));
                } else {
                    maxRelative = std::max(maxRelative,
                        std::abs((got - want) / want));
                }
            }
        }
    }
    std::printf("factors16 max_relative=%g max_tiny=%g\n", maxRelative, maxTiny);
    CHECK(aclrtFree(dq)); CHECK(aclrtFree(dk)); CHECK(aclrtFree(dp));
    CHECK(aclrtFree(da)); CHECK(aclrtFree(dl)); CHECK(aclrtFree(dout));
    CHECK(aclrtBinaryUnLoad(binary));
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
    return maxRelative < 0.02F && maxTiny < 1.0e-28F ? 0 : 1;
}
