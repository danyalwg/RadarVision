import json
from pathlib import Path
import torch


def load_json(path: str) -> dict:
    p = Path(path).resolve()
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: dict, path: str) -> None:
    p = Path(path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def safe_torch_load(path: str, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_state_dict_into_model(net: torch.nn.Module, ckpt_obj):
    if isinstance(ckpt_obj, dict) and "net_state_dict" in ckpt_obj:
        state_dict = ckpt_obj["net_state_dict"]
    else:
        state_dict = ckpt_obj
    net.load_state_dict(state_dict, strict=True)
