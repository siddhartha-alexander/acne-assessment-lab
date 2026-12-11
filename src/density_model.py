"""Supervised lesion-density/count branch from supplied generic spot boxes."""
import torch
from torch import nn
class DensityNet(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(3,24,3,2,1),nn.ReLU(),nn.Conv2d(24,32,3,2,1),nn.ReLU(),nn.Conv2d(32,32,3,1,1),nn.ReLU(),nn.Conv2d(32,1,1));nn.init.constant_(self.net[-1].bias,-5)
 def forward(self,x):return torch.nn.functional.softplus(self.net(x))
