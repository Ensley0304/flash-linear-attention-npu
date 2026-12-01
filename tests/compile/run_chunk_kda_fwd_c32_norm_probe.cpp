// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL test of the extracted device ELF from norm_probe.o.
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

uint16_t ToBf16(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<uint16_t>(bits >> 16U);
}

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
        std::fprintf(stderr, "usage: %s norm_device.o\n", argv[0]);
        return 2;
    }
    std::vector<uint16_t> input(Count);
    std::vector<float> expected(Count), actual(Count);
    for (int row = 0; row < Rows; ++row) {
        float squareSum = 0.0F;
        for (int col = 0; col < Width; ++col) {
            const float generated = row == 0 ? 0.0F :
                std::sin(static_cast<float>(row * Width + col) * 0.067F) * 0.05F;
            const auto quantized = ToBf16(generated);
            input[row * Width + col] = quantized;
            const float value = FromBf16(quantized);
            expected[row * Width + col] = value;
            squareSum += value * value;
        }
        const float inverseNorm = 1.0F / std::sqrt(squareSum + 1.0e-6F);
        for (int col = 0; col < Width; ++col) {
            expected[row * Width + col] *= inverseNorm;
        }
    }

    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary = nullptr;
    CHECK(aclrtBinaryLoadFromFile(argv[1], nullptr, &binary));
    aclrtFuncHandle function = nullptr;
    CHECK(aclrtBinaryGetFunction(binary, "chunk_kda_fwd_c32_norm_compile_probe", &function));
    void *deviceInput = nullptr, *deviceOutput = nullptr;
    CHECK(aclrtMalloc(&deviceInput, input.size() * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&deviceOutput, actual.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(deviceInput, input.size() * sizeof(uint16_t), input.data(),
                      input.size() * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE));
    void *args[] = {deviceInput, deviceOutput};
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
    std::printf("norm16 max_abs_error=%g zero_row=%g\n", maxAbs, actual[0]);
    CHECK(aclrtFree(deviceInput));
    CHECK(aclrtFree(deviceOutput));
    CHECK(aclrtBinaryUnLoad(binary));
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
    return maxAbs <= 2.0e-4F && actual[0] == 0.0F ? 0 : 1;
}
