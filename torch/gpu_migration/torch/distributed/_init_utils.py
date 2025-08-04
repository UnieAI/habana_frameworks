###############################################################################
# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company
# All Rights Reserved.
#
# Unauthorized copying of this file or any element(s) within it, via any medium
# is strictly prohibited.
# This file contains Habana Labs, Ltd. proprietary and confidential information
# and is subject to the confidentiality and license agreements under which it
# was provided.
#
###############################################################################

from . import DistributedDeviceModuleRegister
from typing import (
    Optional,
    Set,
)
import torch
import torch.nn as nn
from torch.distributed.fsdp._init_utils import _get_orig_params
from torch.distributed.fsdp._common_utils import _FSDPDeviceHandle
from habana_frameworks.torch.gpu_migration.core._enums import Device

from habana_frameworks.torch.gpu_migration.torch import TORCH_VERSION
SET_TYPE = set if TORCH_VERSION.startswith('2.7') else Set

@DistributedDeviceModuleRegister.register_f("_get_compute_device")
def _get_compute_device(
    module: nn.Module,
    ignored_params: SET_TYPE[nn.Parameter],
    device_from_device_id: Optional[torch.device],
    rank: int,
    device_handle: _FSDPDeviceHandle,
) -> torch.device:
    """
    .. py:gpumgrcall:: _get_compute_device.hpu_match

    Adds device type to index.

    """
    param = next(_get_orig_params(module, ignored_params), None)
    if param is not None and param.device.type != "cpu":
        compute_device = param.device  # Determined by model param placement
    else:
        current_device = device_handle.current_device()
        if isinstance(current_device, int):
            d = f"{Device.hpu}:{current_device}"
        else:
            d = current_device
        compute_device = torch.device(d)
    if device_from_device_id is not None and compute_device != device_from_device_id:
        raise ValueError(
            f"Inconsistent compute device and `device_id` on rank {rank}: "
            f"{compute_device} vs {device_from_device_id}"
        )
    return compute_device