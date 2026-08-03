import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def iter_model_weights(path: str):
    safetensor_files = sorted(glob(os.path.join(path, "*.safetensors")))
    if safetensor_files:
        for file in safetensor_files:
            with safe_open(file, "pt", "cpu") as f:
                for weight_name in f.keys():
                    yield weight_name, f.get_tensor(weight_name)
        return

    checkpoint_files = sorted(glob(os.path.join(path, "*.bin")))
    checkpoint_files += sorted(glob(os.path.join(path, "*.pt")))
    for file in checkpoint_files:
        state_dict = torch.load(file, map_location="cpu", weights_only=True)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        yield from state_dict.items()


def load_model(model: nn.Module, path: str):
    model_weight_loader = getattr(model, "load_weights", None)
    if model_weight_loader is not None:
        model_weight_loader(iter_model_weights(path))
        return

    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for weight_name, loaded_weight in iter_model_weights(path):
        for k in packed_modules_mapping:
            if k in weight_name:
                v, shard_id = packed_modules_mapping[k]
                param_name = weight_name.replace(k, v)
                param = model.get_parameter(param_name)
                weight_loader = getattr(param, "weight_loader")
                weight_loader(param, loaded_weight, shard_id)
                break
        else:
            param = model.get_parameter(weight_name)
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
