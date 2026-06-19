import os
import random

import numpy as np
import torch
from sklearn.metrics import f1_score


def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def set_seed(args):
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)

class CustomMultiStepLR:
    def __init__(self, optimizer, milestones, gammas):
        self.optimizer = optimizer
        self.milestones = milestones
        self.gammas = gammas
        self.current_epoch = 0
        self.base_lr = optimizer.param_groups[0]['lr']

    def step(self):
        self.current_epoch += 1
        for i, milestone in enumerate(self.milestones):
            if self.current_epoch == milestone:
                self.optimizer.param_groups[0]['lr'] *= self.gammas[i]

def f1_scores(output, y_true):
    target_pred = torch.argmax(output.data, axis=1)

    y_true = y_true.detach().cpu().numpy()
    y_pred = target_pred.detach().cpu().numpy()

    # 计算F1分数
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_micro = f1_score(y_true, y_pred, average='micro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')

    return f1_macro, f1_weighted, f1_micro

