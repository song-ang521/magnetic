
import torch
import torch.nn.functional as F
import numpy as np
import math

class LossNaive6D(torch.nn.Module):
    def __init__(self, sx=0.0, sq=-5.0, learn_beta=False):
        super(LossNaive6D, self).__init__()
            
        self.sx = torch.nn.Parameter(torch.Tensor([sx]), requires_grad=learn_beta)
        self.sq = torch.nn.Parameter(torch.Tensor([sq]), requires_grad=learn_beta)


    def forward(self, pred_x, pred_q, pred_bt, target_x, target_q, target_bt):
        loss_x = F.l1_loss(pred_x, target_x)

        loss_alpha = F.l1_loss(pred_q[:, 0:2], target_q[:, 0:2])
        loss_beta = F.l1_loss(pred_q[:, 2:4], target_q[:, 2:4])
        loss_gamma = F.l1_loss(pred_q[:, 4:6], target_q[:, 4:6])

        loss_bt = F.l1_loss(pred_bt, target_bt)

        loss = loss_x + 50*(loss_alpha + loss_beta + loss_gamma) + loss_bt

        return loss, loss_x.item(), loss_alpha.item(), loss_beta.item(), loss_gamma.item()

