import asyncio
import functools
from typing import Callable

import numpy as np
import torch
import os
import torch.distributed as dist

from hparams import get_sampler_hparams
from utils import get_sampler_dp, load_model
from utils.sampler_utils import get_samples, get_sampler_dp, get_sampler_single_gpu

from utils.sampler_utils import get_samples
import copy
from midi_tokenize.remi.vocab import Vocab
myvocab = Vocab()



def sample_nogui_remi(sampler, H):
    sampler.sampling_batch_size = H.batch_size
    generated_seqs = get_samples(sampler, H.sample_steps)
    batch_size = generated_seqs.shape[0]


    for i in range(batch_size):

        rand_seq = generated_seqs[i] 


        output_path = os.path.join('data/out', f"generated_music_{i:02d}.midi")
        

        rand_seq_np = rand_seq.squeeze(-1) 


        myvocab.REMI2MIDI(rand_seq_np, output_path)
        
        print(f"Generated MIDI {i+1}/{batch_size} saved at {output_path}")
        

if __name__ == '__main__':

    H = get_sampler_hparams('sample')
    H.sample_schedule = "rand"
    # sampler = get_sampler_ddp(H,[0]).cuda()
    sampler = get_sampler_single_gpu(H).cuda()
    sampler = load_model(
                sampler, f'{H.sampler}_ema', H.load_step, H.load_dir)
    sample_nogui_remi(sampler, H)