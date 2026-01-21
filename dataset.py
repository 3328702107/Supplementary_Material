import os
import pickle
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from midi_tokenize.remi.vocab import Vocab
from utils.constants import *
from utils.device import cpu_device
from utils.device import cpu_device
from utils.sampler_utils import get_samples
from hparams import get_sampler_hparams


SEQUENCE_START = 0
myvocab = Vocab()
TOKEN_PAD = myvocab.token2id["padding"]

class EPianoDataset(Dataset):
    def __init__(self, root, max_seq, random_seq=True):
        self.root = root
        self.max_seq = max_seq
        self.random_seq = random_seq

        fs = [os.path.join(root, f) for f in os.listdir(self.root)]
        self.data_files = [f for f in fs if os.path.isfile(f) and f.endswith('.pkl')]

        self.data = []
        for file in self.data_files:
            with open(file, "rb") as f:
                self.data.append(pickle.load(f))
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        remi_tokens = torch.tensor(self.data[idx], dtype=torch.long)

        x, tgt = self.process_midi(remi_tokens, self.max_seq, self.random_seq)

        x = x.unsqueeze(-1) 
        tgt = tgt.unsqueeze(-1)

        return x, tgt

    def process_midi(self, remi_tokens, max_seq, random_seq):
        device = torch.device('cpu')
        x = torch.full((max_seq,), TOKEN_PAD, dtype=torch.long, device=device)
        tgt = torch.full((max_seq,), TOKEN_PAD, dtype=torch.long, device=device)

        raw_len = len(remi_tokens)
        full_seq = max_seq + 1

        if raw_len == 0:
            return x, tgt

        if raw_len < full_seq:
            x[:raw_len] = remi_tokens
            tgt[:raw_len - 1] = remi_tokens[1:]
            tgt[raw_len - 1] = TOKEN_PAD
        else:
            if random_seq:
                end_range = raw_len - full_seq
                start = random.randint(SEQUENCE_START, end_range)
            else:
                start = SEQUENCE_START

            end = start + full_seq
            data = remi_tokens[start:end]

            x = data[:max_seq]
            tgt = data[1:full_seq]

        return x, tgt



def create_epiano_datasets(dataset_root, max_seq, random_seq=True):
    train_root = os.path.join(dataset_root, "train")
    val_root = os.path.join(dataset_root, "val")

    train_dataset = EPianoDataset(train_root, max_seq, random_seq)
    val_dataset = EPianoDataset(val_root, max_seq, random_seq)
    return train_dataset, val_dataset


def compute_epiano_accuracy(out, tgt):
    out = torch.argmax(F.softmax(out, dim=-1), dim=-1)

    out = out.flatten()
    tgt = tgt.flatten()

    mask = (tgt != TOKEN_PAD)

    out = out[mask]
    tgt = tgt[mask]

    if(len(tgt) == 0):
        return 1.0

    num_right = (out == tgt)
    num_right = torch.sum(num_right).type(TORCH_FLOAT)

    acc = num_right / len(tgt)

    return acc
from utils import *
def cycle(iterable):
    while True:
        for x in iterable:
            yield x
            
def convert_midi_to_remi_and_save(midi_root, save_root, train_ratio=0.8):
    if not os.path.exists(save_root):
        os.makedirs(save_root)
    
    train_root = os.path.join(save_root, 'train')
    val_root = os.path.join(save_root, 'val')
    os.makedirs(train_root, exist_ok=True)
    os.makedirs(val_root, exist_ok=True)
    
    midi_files = [os.path.join(midi_root, f) for f in os.listdir(midi_root) if f.endswith('.mid')]
    random.shuffle(midi_files)
    
    train_size = int(len(midi_files) * train_ratio)
    train_files = midi_files[:train_size]
    val_files = midi_files[train_size:]
    
    for midi_file in train_files:
        try:
            remi_tokens = myvocab.midi2REMI(midi_file)
            if not remi_tokens:
                print(f"Skipping empty MIDI file: {midi_file}")
                continue
            save_path = os.path.join(train_root, os.path.basename(midi_file).replace('.midi', '.pkl').replace('.mid', '.pkl'))
            with open(save_path, 'wb') as f:
                pickle.dump(remi_tokens, f)
            print(f"Saved {repr(save_path)} to train set")
        except Exception as e:
            print(f"Error processing {repr(midi_file)}: {e}")
    
    for midi_file in val_files:
        try:
            remi_tokens = myvocab.midi2REMI(midi_file)
            if not remi_tokens:
                print(f"Skipping empty MIDI file: {midi_file}")
                continue
            save_path = os.path.join(val_root, os.path.basename(midi_file).replace('.midi', '.pkl').replace('.mid', '.pkl'))
            with open(save_path, 'wb') as f:
                pickle.dump(remi_tokens, f)
            print(f"Saved {repr(save_path)} to val set")
        except Exception as e:
            print(f"Error processing {repr(midi_file)}: {e}")
    


