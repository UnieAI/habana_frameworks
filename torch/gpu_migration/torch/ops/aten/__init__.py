###############################################################################
# Copyright (C) 2023 Habana Labs, Ltd. an Intel Company
# All Rights Reserved.
#
# Unauthorized copying of this file or any element(s) within it, via any medium
# is strictly prohibited.
# This file contains Habana Labs, Ltd. proprietary and confidential information
# and is subject to the confidentiality and license agreements under which it
# was provided.
#
###############################################################################
import torch
from habana_frameworks.torch.gpu_migration.core.logger import G_LOGGER
from habana_frameworks.torch.hpex.kernels import FusedSDPA
import habana_frameworks.torch.hpu as ht
from habana_frameworks.torch.utils.internal import is_lazy

dbg_dropout_mask_tensor = None

if is_lazy():
    __all__ = ["_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention", "_scaled_dot_product_attention_math"]

from habana_frameworks.torch.gpu_migration.core.register import \
    BaseModuleRegister


class TorchOpsAtenRegister(BaseModuleRegister):
    @classmethod
    def get_module(cls):
        return torch.ops.aten

#torch.ops.aten._scaled_dot_product_flash_attention(query, key, value, dropout_p=dropout_p, is_causal=is_causal, scale=scale, return_debug_mask=True)
@TorchOpsAtenRegister.register_f("_scaled_dot_product_flash_attention")
def _scaled_dot_product_flash_attention(*args, **kwargs):
    """
    .. py:gpumgrcall:: _scaled_dot_product_flash_attention.hpu_modified

    Uses Habana FusedSDPA with enable_recompute = False.

    """
    G_LOGGER.info(
        api_type="hpu_modified",
        func_prefix="torch.ops.aten",
        new_call="FusedSDPA.apply",
    )

    fused_sdpa_kwargs = {
        "attn_mask" : None,
        "dropout_p" : 0.0,
        "is_causal" : False,
        "scale" : None,
        "softmax_mode" : "None",
        "recompute_mode" : None,
        "valid_seq_len" : None,
        "seq_padding_type" : "left",
        "return_dropout_mask" : False,
    }
    keys = fused_sdpa_kwargs.keys()
    for k, v in kwargs.items():
        if k in keys:
            fused_sdpa_kwargs[k] = v
    if "return_debug_mask" in kwargs.keys():
        fused_sdpa_kwargs["return_dropout_mask"] = kwargs["return_debug_mask"]
    keyword_args = list(fused_sdpa_kwargs.values())
    all_args = list(args)[:3] + keyword_args
    if fused_sdpa_kwargs["dropout_p"] > 0:
        with torch.autocast(device_type="hpu", enabled=True):
            with ht.sdp_kernel(enable_recompute=False):
                out = FusedSDPA.apply(*all_args)
            global dbg_dropout_mask_tensor
            dbg_dropout_mask_tensor = out[-1]
            return out
    else:
        with ht.sdp_kernel(enable_recompute = False):
            return (FusedSDPA.apply(*all_args), )

#torch.ops.aten._scaled_dot_product_efficient_attention(query, key, value, dropout_p=dropout_p, is_causal=is_causal, scale=scale, return_debug_mask=True)
@TorchOpsAtenRegister.register_f("_scaled_dot_product_efficient_attention")
def _scaled_dot_product_efficient_attention(*args, **kwargs):
    """
    .. py:gpumgrcall:: _scaled_dot_product_efficient_attention.hpu_modified

    Uses Habana FusedSDPA with enable_recompute = True. Ignores return_debug_mask and dropout_mask arguments.

    """
    kwargs.pop("return_debug_mask", None)
    kwargs.pop("dropout_mask", None)

    G_LOGGER.info(
        api_type="hpu_modified",
        func_prefix="torch.ops.aten",
        new_call="FusedSDPA.apply",
    )

    keyword_args = list(kwargs.values())
    all_args = list(args) + keyword_args

    with ht.sdp_kernel(enable_recompute = True):
        return (FusedSDPA.apply(*all_args), )

def gaudi_llama_repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Copied from repeat_kv: https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py
    The only differences are:
        - Append num_key_value_heads == 1 check as kv states can be broadcasted during matmuls so need to expand and reshape them.
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1 or num_key_value_heads == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

#torch.ops.aten._scaled_dot_product_attention_math(query_ref_lp, key_ref_lp, value_ref_lp, dropout_p=dropout_p, is_causal=is_causal, scale=scale, dropout_mask=dropout_mask)
@TorchOpsAtenRegister.register_f("_scaled_dot_product_attention_math")
def _scaled_dot_product_attention_math(*args, **kwargs):
    """
    .. py:gpumgrcall:: _scaled_dot_product_attention_math.hpu_modified

    Uses torch level reference implementation.

    """
    G_LOGGER.info(
        api_type="hpu_modified",
        func_prefix="torch.ops.aten",
        new_call="torch.nn.functional.scaled_dot_product_attention",
    )

    query = args[0]
    key = args[1]
    value = args[2]
    attn_mask = None
    dropout_p = kwargs["dropout_p"] if "dropout_p" in kwargs.keys() else 0
    is_causal = kwargs["is_causal"] if "is_causal" in kwargs.keys() else None
    scale = kwargs["scale"] if "scale" in kwargs.keys() else None
    global dbg_dropout_mask_tensor
    dropout_mask_tensor = dbg_dropout_mask_tensor if dbg_dropout_mask_tensor is not None else (kwargs["dropout_mask"] if "dropout_mask" in kwargs.keys() else None)
    from habana_frameworks.torch.gpu_migration.torch.nn.functional.functional import vanilla_attention_impl_for_math_backend
    if query.dim() == 4:
        q_heads = query.shape[1]
        kv_heads = key.shape[1]
        gqa = (q_heads != kv_heads) and kv_heads != 1
        if gqa:
            num_key_value_groups_ = q_heads // kv_heads
            key = gaudi_llama_repeat_kv(key, num_key_value_groups_)
            value = gaudi_llama_repeat_kv(value, num_key_value_groups_)
    return (vanilla_attention_impl_for_math_backend(query, key, value, attn_mask, dropout_p, is_causal, scale, dropout_mask_tensor), )

setattr(_scaled_dot_product_efficient_attention, "default", torch.ops.aten._scaled_dot_product_efficient_attention.default)
setattr(_scaled_dot_product_flash_attention, "default", torch.ops.aten._scaled_dot_product_flash_attention.default)
setattr(_scaled_dot_product_attention_math, "default", torch.ops.aten._scaled_dot_product_attention_math.default)
