import torch


class FusedRMSNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, data, gamma, epsilon):
        if data.dim() != 3:
            raise RuntimeError(f"rms_norm expects a 3-D input, got {data.dim()}-D")
        if data.dtype != gamma.dtype:
            raise RuntimeError(f"rms_norm expects one dtype, got {data.dtype} and {gamma.dtype}")
        wide = data.float()
        wide = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + epsilon)
        return (wide * gamma.float()).to(data.dtype)
