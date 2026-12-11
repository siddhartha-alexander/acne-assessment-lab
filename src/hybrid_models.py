"""Trainable capsule branch for the target hybrid architecture."""
import torch
from torch import nn

def squash(x):
    norm=(x*x).sum(-1,keepdim=True)
    return norm/(1+norm)*x/torch.sqrt(norm+1e-8)

class CapsuleEncoder(nn.Module):
    def __init__(self, classes, capsules=8, dimension=16, normalize_head=False):
        super().__init__()
        self.normalize_head=normalize_head
        self.stem=nn.Sequential(nn.Conv2d(3,32,5,2,2),nn.ReLU(),nn.Conv2d(32,64,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)))
        self.primary=nn.Conv2d(64,8*8,1)
        self.transform=nn.Parameter(torch.randn(128,capsules,8,dimension)*.02)
        self.head=nn.Linear(capsules*dimension,classes)
    def forward(self,x,features=False):
        u=self.primary(self.stem(x)).reshape(len(x),8,8,16).permute(0,3,1,2).reshape(len(x),128,8)
        votes=torch.einsum('bid,ijdo->bijo',squash(u),self.transform)
        logits=x.new_zeros(len(x),128,self.transform.shape[1])
        for iteration in range(3):
            coupling=logits.softmax(-1)
            output=squash((coupling[...,None]*votes).sum(1))
            if iteration<2:logits=logits+(votes*output[:,None]).sum(-1)
        f=output.flatten(1)
        return f if features else self.head(torch.nn.functional.normalize(f,dim=1) if self.normalize_head else f)

class MultiScaleSwin(nn.Module):
    """Frozen hierarchical Swin features from two actual input scales."""
    def __init__(self,weights):
        super().__init__()
        from torchvision.models import swin_t
        self.model=swin_t(weights=None)
        self.model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        self.model.head=nn.Identity()
        self.model.requires_grad_(False)
        self.model.eval()
    def forward(self,x):
        small=torch.nn.functional.interpolate(x,size=(112,112),mode='bilinear',align_corners=False)
        return torch.cat([self.model(x),self.model(small)],dim=1)
