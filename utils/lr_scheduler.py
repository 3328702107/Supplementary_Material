import math
import torch
import torch.optim as optim

class ManualCosineAnnealingScheduler:
    def __init__(self, optimizer, T_max, initial_lr=0.0005, eta_min=0):
        self.optimizer = optimizer
        self.T_max = T_max
        self.initial_lr = initial_lr
        self.eta_min = eta_min

    def step(self, step):
        lr = self.eta_min + 0.5 * (self.initial_lr - self.eta_min) * (
            1 + math.cos(math.pi * step / self.T_max)
        )
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def get_lr(self, step):
        return self.eta_min + 0.5 * (self.initial_lr - self.eta_min) * (
            1 + math.cos(math.pi * step / self.T_max)
        )
