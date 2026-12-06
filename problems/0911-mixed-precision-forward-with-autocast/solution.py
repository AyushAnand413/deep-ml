import torch

def forward_bf16(model, x):
    # TODO: run model(x) inside torch.amp.autocast with dtype=bfloat16; return float32 output
    #Mixed precision uses lower-precision formats (BF16/FP16) for computationally heavy operations and FP32 where needed for numerical stability, reducing memory usage and accelerating training.
    device = x.device.type

    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
        output=model(x)

    return output.float()