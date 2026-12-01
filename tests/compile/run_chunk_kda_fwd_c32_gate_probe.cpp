// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL numerical test of S0 gate prefix, not a production stage launch.
#include <acl/acl.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
constexpr int Rows = 32;
constexpr int Width = 128;
constexpr int Count = Rows * Width;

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
        std::fprintf(stderr, "usage: %s gate_device.o\n", argv[0]);
        return 2;
    }
    std::vector<float> raw(Count), bias(Width), aLog(8, 0.0F), beta(Rows);
    std::vector<float> expected(Count + 3 * Width + Rows), actual(Count + 3 * Width + Rows);
    aLog[0] = 0.1F;
    const float eig = std::exp(aLog[0]);
    for (int col = 0; col < Width; ++col) {
        bias[col] = col == 0 ? 0.0F : -3.0F + 0.01F * static_cast<float>(col);
        float prefix = 0.0F;
        for (int row = 0; row < Rows; ++row) {
            const int index = row * Width + col;
            raw[index] = col == 0 ? 10.0F : std::sin(index * 0.017F);
            const float x = eig * (raw[index] + bias[col]);
            const float step = -5.0F / (1.0F + std::exp(-x));
            prefix += step;
            expected[index] = prefix;
        }
        expected[Count + col] = prefix;
        expected[Count + Width + col] = 0.5F * prefix;
        expected[Count + 2 * Width + col] = std::exp(prefix);
    }
    for (int row = 0; row < Rows; ++row) {
        beta[row] = 1.5F + 0.035F * static_cast<float>(row);
        expected[Count + 3 * Width + row] = 1.0F / (1.0F + std::exp(-beta[row]));
    }

    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary = nullptr;
    CHECK(aclrtBinaryLoadFromFile(argv[1], nullptr, &binary));
    aclrtFuncHandle function = nullptr;
    CHECK(aclrtBinaryGetFunction(binary, "chunk_kda_fwd_c32_gate_probe", &function));
    void *dRaw = nullptr, *dBias = nullptr, *dALog = nullptr, *dBeta = nullptr, *dOut = nullptr;
    CHECK(aclrtMalloc(&dRaw, raw.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dBias, bias.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dALog, aLog.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dBeta, beta.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dOut, actual.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dRaw, raw.size() * sizeof(float), raw.data(), raw.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dBias, bias.size() * sizeof(float), bias.data(), bias.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dALog, aLog.size() * sizeof(float), aLog.data(), aLog.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dBeta, beta.size() * sizeof(float), beta.data(), beta.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    void *args[] = {dRaw, dBias, dALog, dBeta, dOut};
    CHECK(aclrtLaunchKernelWithHostArgs(function, 1, stream, nullptr,
                                        args, sizeof(args), nullptr, 0));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(actual.data(), actual.size() * sizeof(float), dOut,
                      actual.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
    float maxAbs = 0.0F;
    float maxBetaAbs = 0.0F;
    for (int index = 0; index < Count + 3 * Width + Rows; ++index) {
        if (!std::isfinite(actual[index])) {
            std::fprintf(stderr, "nonfinite at %d\n", index);
            return 1;
        }
        maxAbs = std::max(maxAbs, std::abs(actual[index] - expected[index]));
        if (index >= Count + 3 * Width) {
            maxBetaAbs = std::max(maxBetaAbs, std::abs(actual[index] - expected[index]));
        }
    }
    std::printf("gate32 max_abs_error=%g beta_max_abs_error=%g last_strong=%g gamma_strong=%g\n",
                maxAbs, maxBetaAbs, actual[Count], actual[Count + 2 * Width]);
    CHECK(aclrtFree(dRaw)); CHECK(aclrtFree(dBias));
    CHECK(aclrtFree(dALog)); CHECK(aclrtFree(dBeta)); CHECK(aclrtFree(dOut));
    CHECK(aclrtBinaryUnLoad(binary));
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
    return maxAbs < 1.0e-3F && actual[Count] < -159.9F ? 0 : 1;
}
