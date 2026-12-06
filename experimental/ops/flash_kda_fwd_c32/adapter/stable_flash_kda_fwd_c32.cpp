// Stable ABI: one public experimental OpType and one full C32 launch.
#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"
#include "experimental/ops/flash_kda_fwd_c32/op_host/flash_kda_fwd_c32_contract.h"
#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>
namespace {
using torch::stable::Tensor;
using namespace fla_npu_stable::stable;
constexpr const char* kFlashKdaC32LayoutNames[]={"BSND"};
std::vector<int64_t> flash_kda_c32_host_metadata(const std::optional<Tensor>& value) {
    if(!value.has_value())return {};
    const auto m=meta_of(*value);
    if(!m.defined || m.device_type!=0 || m.scalar_type!=4 || m.ndim!=1 || !m.contiguous ||
        m.sizes[0]<0 || m.storage_offset<0 || m.storage_offset>m.storage_numel ||
        m.sizes[0]>m.storage_numel-m.storage_offset || (m.sizes[0]!=0 && m.data==nullptr))
        throw std::runtime_error("FlashKdaFwdC32 metadata must be contiguous rank1 CPU INT64");
    const auto* p=static_cast<const int64_t*>(m.data)+m.storage_offset;
    return m.sizes[0]==0 ? std::vector<int64_t>{}:std::vector<int64_t>(p,p+m.sizes[0]);
}
constexpr const char* kSchema_flash_kda_fwd_c32 =
    "npu_flash_kda_fwd_c32(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
    "Tensor? A_log, Tensor? dt_bias, Tensor? initial_state, "
    "Tensor? cu_seqlens, Tensor? chunk_indices, int layout, float scale, "
    "bool safe_gate, float lower_bound, "
    "bool use_gate_in_kernel, bool state_v_first, float epsilon, "
    "bool use_qk_l2norm_in_kernel, bool use_beta_sigmoid_in_kernel, "
    "bool allow_neg_eigval, bool use_exp2, bool output_final_state, "
    "bool disable_recompute, bool return_intermediate_states, "
    "Tensor? q_hat_out, Tensor? k_hat_out, Tensor? q_rstd_out, "
    "Tensor? k_rstd_out, Tensor? beta_eff_out, int stream) "
    "-> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, "
    "Tensor?, Tensor?, Tensor?)";

std::tuple<Tensor, std::optional<Tensor>, std::optional<Tensor>,
           std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
           std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
           std::optional<Tensor>, std::optional<Tensor>>
run_npu_flash_kda_fwd_c32(
    Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta,
    std::optional<Tensor> A_log, std::optional<Tensor> dt_bias,
    std::optional<Tensor> initial_state,
    std::optional<Tensor> cu_seqlens, std::optional<Tensor> chunk_indices,
    int64_t layout, double scale, bool safe_gate,
    double lower_bound, bool use_gate_in_kernel, bool state_v_first,
    double epsilon, bool use_qk_l2norm_in_kernel,
    bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool use_exp2,
    bool output_final_state, bool disable_recompute,
    bool return_intermediate_states,
    std::optional<Tensor> q_hat_out, std::optional<Tensor> k_hat_out,
    std::optional<Tensor> q_rstd_out, std::optional<Tensor> k_rstd_out,
    std::optional<Tensor> beta_eff_out, int64_t stream) {

    if(layout!=0 || initial_state.has_value() || output_final_state || disable_recompute || return_intermediate_states ||
        q_hat_out.has_value() || k_hat_out.has_value() || q_rstd_out.has_value() || k_rstd_out.has_value() || beta_eff_out.has_value() ||
        !A_log.has_value() || !dt_bias.has_value() ||
        !FlashKdaC32Contract::Scalars(scale,lower_bound,epsilon) ||
        !FlashKdaC32Contract::Flags(safe_gate,use_gate_in_kernel,state_v_first,use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel,allow_neg_eigval,use_exp2))
        throw std::runtime_error("FlashKdaFwdC32 unsupported attribute/state/output request");
    const auto qm=meta_of(q);
    if(qm.ndim!=4 || qm.sizes[0]!=1 || qm.sizes[1]<1 || qm.sizes[1]>131072 ||
        (qm.sizes[2]!=4 && qm.sizes[2]!=8) || qm.sizes[3]!=128)
        throw std::runtime_error("FlashKdaFwdC32 requires B1,T1..131072,H4/8,K128");
    const auto cu=flash_kda_c32_host_metadata(cu_seqlens),ci=flash_kda_c32_host_metadata(chunk_indices);
    if(cu_seqlens.has_value() && cu.size()!=2 && cu.size()!=4)
        throw std::runtime_error("unsupported C32 cu size");
    FlashKdaC32Contract::Variant variant;
    const auto error=FlashKdaC32Contract::Metadata(qm.sizes[1],qm.sizes[2],cu_seqlens.has_value()?cu.data():nullptr,
        cu.size(),chunk_indices.has_value()?ci.data():nullptr,ci.size(),chunk_indices.has_value(),variant);
    if(error!=FlashKdaC32Contract::Error::None)throw std::runtime_error(FlashKdaC32Contract::Reason(error));
    // Empty optional metadata is rejected above, so IntArrayArg cannot erase its presence.
    Tensor output=allocate_sizes(qm.sizes,at_shim::kBFloat16,qm);
    FLA_STABLE_EXEC("aclnnFlashKdaFwdC32",qm,stream,
        TensorArg(qm,kAclFormatNd,false),TensorArg(meta_of(k),kAclFormatNd,false),TensorArg(meta_of(v),kAclFormatNd,false),TensorArg(meta_of(g),kAclFormatNd,false),TensorArg(meta_of(beta),kAclFormatNd,false),
        TensorArg(meta_of(*A_log),kAclFormatNd,false),TensorArg(meta_of(*dt_bias),kAclFormatNd,false),nd_optional_tensor(initial_state),int_array(cu),int_array(ci),
        cstr(kFlashKdaC32LayoutNames,layout),scalar(scale),scalar(safe_gate),scalar(lower_bound),scalar(use_gate_in_kernel),
        scalar(state_v_first),scalar(epsilon),scalar(use_qk_l2norm_in_kernel),scalar(use_beta_sigmoid_in_kernel),
        scalar(allow_neg_eigval),scalar(use_exp2),nd_out_tensor(meta_of(output)),
        out_tensor(TensorMeta()),out_tensor(TensorMeta()),out_tensor(TensorMeta()),out_tensor(TensorMeta()),
        out_tensor(TensorMeta()),out_tensor(TensorMeta()),out_tensor(TensorMeta()),out_tensor(TensorMeta()),
        out_tensor(TensorMeta()),out_tensor(TensorMeta()),out_tensor(TensorMeta()),out_tensor(TensorMeta()),
        out_tensor(TensorMeta()),out_tensor(TensorMeta()),out_tensor(TensorMeta()));
    const std::optional<Tensor> none;
    return std::make_tuple(output,none,none,none,none,none,none,none,none,none,none);
}
} // namespace
