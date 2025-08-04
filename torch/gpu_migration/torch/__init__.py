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

import torch

from habana_frameworks.torch.gpu_migration.core.register import \
    BaseModuleRegister


class TorchModuleRegister(BaseModuleRegister):
    @classmethod
    def get_module(cls):
        return torch


# Check Torch Version
from packaging import version
import warnings

TORCH_VERSION = version.Version(torch.__version__).base_version
supported_pt_versions = ['2.6.0', '2.7.0']
if TORCH_VERSION not in supported_pt_versions:
    warnings.warn(f"Installed torch=={torch.__version__} is not supported. Supported base versions: {supported_pt_versions}")

torch.version.cuda = "11.8"

# Disable JIT Since it is not supported on HPU
import os

disable_jit = os.getenv("DISABLE_JIT", "1")
if disable_jit == "1":
    torch.jit._state.disable()

import builtins
import os
from typing import Callable, Dict, Optional, Union, TypeVar
from typing_extensions import ParamSpec
from habana_frameworks.torch.utils.internal import is_lazy
from habana_frameworks.torch.gpu_migration.torch import TORCH_VERSION

_InputT = ParamSpec("_InputT")
_RetT = TypeVar("_RetT")
COMPILE_RETURN = Union[Callable[[Callable[_InputT, _RetT]], Callable[_InputT, _RetT]], Callable[_InputT, _RetT]]
COMPILE_DICT = dict if TORCH_VERSION.startswith('2.7') else Dict

@TorchModuleRegister.register_f("compile")
def compile(model: Optional[Callable] = None, *,
            fullgraph: builtins.bool = False,
            dynamic: Union[builtins.bool, None] = None,
            backend: Union[str, Callable] = "inductor",
            mode: Union[str, None] = None,
            options: Optional[COMPILE_DICT[str, Union[str, builtins.int, builtins.bool]]] = None,
            disable: builtins.bool = False) -> COMPILE_RETURN:
            """
            .. py:gpumgrcall:: compile.hpu_match

            Maps inductor backend to hpu_backend. For further details, refer to `:ref:`pytorch_known_issues``.

            """
            if backend == "inductor":
                backend = "hpu_backend"
            kwargs = {'fullgraph': fullgraph, 'dynamic': dynamic, 'backend': backend, 'mode': mode, 'options': options, 'disable': disable}
            torch.jit._state.enable()
            return TorchModuleRegister.call_parent_func("compile", model,  **kwargs)

import habana_frameworks.torch.gpu_migration.torch.cuda
import habana_frameworks.torch.gpu_migration.torch.distributed
import habana_frameworks.torch.gpu_migration.torch.nn
import habana_frameworks.torch.gpu_migration.torch.ops.aten
import habana_frameworks.torch.gpu_migration.torch.optim
import habana_frameworks.torch.gpu_migration.torch.utils
from habana_frameworks.torch.gpu_migration.torch._C import *
from habana_frameworks.torch.gpu_migration.torch._tensor import Tensor
from habana_frameworks.torch.gpu_migration.torch.amp import *
from habana_frameworks.torch.gpu_migration.torch.serialization import load
