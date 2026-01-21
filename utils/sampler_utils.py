import numpy as np
import torch
import torch.distributions as dists
from torch.nn import DataParallel
import torch.nn as nn

# from .log_utils import save_latents, log
from models import  AbsorbingDiffusion, Mamba_Transformer
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig, MixedPrecision
from torch.distributed.fsdp.wrap import wrap
from torch.distributed.fsdp.fully_sharded_data_parallel import CPUOffload
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy

def get_sampler_dp(H):
    denoise_fn = Mamba_Transformer(H).cuda()
    denoise_fn = DataParallel(denoise_fn)
    sampler = AbsorbingDiffusion(H, denoise_fn, H.codebook_size)
    return sampler

def get_sampler_single_gpu(H):
    denoise_fn = Mamba_Transformer(H).cuda()
    sampler = AbsorbingDiffusion(H, denoise_fn, H.codebook_size)
    return sampler

@torch.no_grad()
def get_samples(sampler, sample_steps, x_T=None, temp=1.0, b=None, progress_handler=None):
    sampler.eval()

    if x_T is not None and not torch.is_tensor(x_T):
        x_T = torch.tensor(x_T).to(next(sampler.parameters()).device)

    result = sampler.sample(sample_steps=sample_steps, x_T=x_T, temp=temp, B=b, progress_handler=progress_handler)
    return result.cpu().numpy()