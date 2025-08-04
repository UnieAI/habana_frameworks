import torch
from torch import Tensor
from habana_frameworks.torch.gpu_migration.torch.nn.functional import FunctionalModuleRegister 
from habana_frameworks.torch.hpex.kernels import FusedSDPA
from habana_frameworks.torch.gpu_migration.core.logger import G_LOGGER
import habana_frameworks.torch.hpu as ht

@FunctionalModuleRegister.register_f("scaled_dot_product_attention")
def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None) -> Tensor:
    """
    .. py:gpumgrcall:: scaled_dot_product_attention.hpu_modified

    Uses Intel Gaudi FusedSDPA when any of math_sdp_enabled (if dropout==0.0), mem_efficient_sdp_enabled and flash_sdp_enabled are True and either torch level reference implementation (if dropout >= 0.0) or native torch.nn.scaled_dot_product_attention otherwise. More information available under: https://docs.habana.ai/en/latest/PyTorch/Python_Packages.html#hpex-kernels-fusedsdpa

    """
    # based on: https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
    # torch.scaled_dot_product_attention has following 3 modes:
    # math_sdp_enabled - C++ implementation of attention - mappable directly to Habana FusedSDPA if dropout == 0.0 or pytorch level reference implementation otherwise.
    # mem_efficient_sdp_enabled - optimizations from https://github.com/facebookresearch/xformers - mappable to recompute variant of Habana FusedSDPA.
    # flash_sdp_enabled - FlashAttention2 - same as above, either with or without recompute.
    # if any of the above is True the code will call FusedSDPA with recompute controlled through mem_efficient_sdp_enabled flag.

    math_sdp_enabled = torch.backends.cuda.math_sdp_enabled()
    mem_efficient_sdp_enabled = torch.backends.cuda.mem_efficient_sdp_enabled()
    flash_sdp_enabled = torch.backends.cuda.flash_sdp_enabled()

    G_LOGGER.info(
        api_type="hpu_modified",
        func_prefix="torch.nn.functional",
        new_call="FusedSDPA.apply",
    )
    if math_sdp_enabled and dropout_p >= 0.0:
        return vanilla_attention_impl_for_math_backend(query, key, value, attn_mask, dropout_p, is_causal, scale)
    elif math_sdp_enabled and dropout_p == 0.0:
        return FusedSDPA.apply(query, key, value, attn_mask, dropout_p, is_causal, scale)

    if flash_sdp_enabled or mem_efficient_sdp_enabled:
        return FusedSDPA.apply(query, key, value, attn_mask, dropout_p, is_causal, scale, "None", mem_efficient_sdp_enabled)
    else:
        return FunctionalModuleRegister.call_parent_func("scaled_dot_product_attention", query, key, value, attn_mask, dropout_p, is_causal)


def vanilla_attention_impl_for_math_backend(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        dbg_dropout_mask=None,
    ):
    import torch.nn.functional as F
    def create_dropout_mask(input, shape, p, generator=None):
        assert generator is None
        t = torch.rand(
            shape, dtype=input.dtype, layout=input.layout, device=input.device
        )
        mask = (t < p).to(dtype=torch.uint8)
        return mask

    def dropout_with_mask(input, p, mask):
        if p == 1.0:
            dropout_scaling = 0.0
        else:
            dropout_scaling = 1.0 / (1.0 - p)
        # RTC: should type_as be done ouside to avoid this being done within the loop in BWD
        # because this may have d2d copy. but then it can increase temp. mem if converted
        # upfront to float.
        res = mask.type_as(input) * input * dropout_scaling
        return res

    def dropout_wrapper(x, p, mask=None):
        if mask is not None:
            return dropout_with_mask(x, p, mask)
        else:
            return F.dropout(x, p=p)

    sqrt_dim_head = query.shape[-1] ** 0.5
    scores = torch.matmul(query, key.transpose(-2, -1))
    if scale is None:
        scale = 1 / sqrt_dim_head
    scores = scores * scale

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores.masked_fill_(attn_mask == False, -float("inf"))
        else:
            scores = scores + attn_mask
    elif is_causal:
        seq_len_N_t = query.shape[-2]
        seq_len_N_s = key.shape[-2]
        attn_mask = torch.ones(seq_len_N_t, seq_len_N_s, dtype=torch.bool).tril(
            diagonal=0
        ).to(query.device)
        # scores.masked_fill_(attn_mask == False, -float('inf'))
        scores.masked_fill_(attn_mask == torch.zeros([seq_len_N_t, seq_len_N_s], device=query.device), -1e9)

    weight = F.softmax(scores, dim=-1)
    if dropout_p > 0.0:
        if dbg_dropout_mask is not None:
            weight = dropout_wrapper(weight, dropout_p, mask=dbg_dropout_mask)
        else:
            mask = create_dropout_mask(weight, weight.shape, dropout_p)

            weight = dropout_wrapper(weight, dropout_p, mask=mask)

    res = torch.matmul(weight, value)
    return res