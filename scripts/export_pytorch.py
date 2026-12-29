"""Export a PyTorch nn.Sequential MLP to the JSON bundle consumed by MicroBot's importFloatModel().

Usage:
  from export_pytorch import export_mlp_json
  export_mlp_json(model, input_dim=14, out_path="policy.json", input_scale=1.0)
"""
import json
import sys


def export_mlp_json(model, input_dim, out_path, name="pytorch-policy", input_scale=1.0):
    import torch.nn as nn

    layers = []
    mods = list(model.modules())[1:]
    i = 0
    while i < len(mods):
        m = mods[i]
        if isinstance(m, nn.Linear):
            act = "linear"
            if i + 1 < len(mods):
                nxt = mods[i + 1]
                if isinstance(nxt, nn.ReLU):
                    act = "relu"
                    i += 1
                elif isinstance(nxt, (nn.Hardtanh, nn.Tanh)):
                    act = "hardtanh"
                    i += 1
            layers.append({
                "inDim": int(m.in_features),
                "outDim": int(m.out_features),
                "weight": m.weight.detach().cpu().float().tolist(),
                "bias": m.bias.detach().cpu().float().tolist() if m.bias is not None else [0.0] * int(m.out_features),
                "activation": act,
            })
        i += 1

    if not layers:
        raise ValueError("No nn.Linear layers found in model")
    layers[-1]["activation"] = "linear"

    bundle = {
        "name": name,
        "inputDim": int(input_dim),
        "outputDim": int(layers[-1]["outDim"]),
        "inputScale": float(input_scale),
        "layers": layers,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f)
    print(f"Exported {len(layers)} layers -> {out_path}")


if __name__ == "__main__":
    print("Import export_mlp_json(model, input_dim, out_path) in your PyTorch training script.")
    sys.exit(0)
