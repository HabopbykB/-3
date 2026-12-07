"""PyTorch: подбор архитектуры, оптимизатора и loss по validation MAE."""
import copy
import numpy as np
import torch
from torch import nn
from itertools import product

torch.set_num_threads(1)

class Residual(nn.Module):
    def __init__(self,h,width):
        super().__init__(); self.skip=nn.Linear(5,h); self.start=nn.Linear(5,width)
        self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width)) for _ in range(2)])
        self.out=nn.Sequential(nn.SiLU(),nn.Linear(width,h))
    def forward(self,x):
        z=self.start(x)
        for block in self.blocks:z=z+block(z)
        return self.skip(x)+self.out(z)

def make(kind,h,arch):
    if kind=='Персептрон':
        act={'Identity':nn.Identity,'PReLU':nn.PReLU,'LeakyReLU':nn.LeakyReLU}[arch]
        return nn.Sequential(nn.Linear(5,h),act())
    if kind=='MLP':
        layers=[]; prev=5
        for w in arch:
            layers.extend([nn.Linear(prev,w),nn.SiLU()]);prev=w
        return nn.Sequential(*layers,nn.Linear(prev,h))
    return Residual(h,arch)

def fit_nn(kind,x,y,actual,groups,sy,scaled):
    h=y.shape[1]; tr,va,_=groups
    tx=torch.tensor(x,dtype=torch.float32); ty=torch.tensor(y,dtype=torch.float32)
    arches={'Персептрон':['Identity','PReLU','LeakyReLU'],'MLP':[(32,),(64,32)],'ResNet-MLP':[16,32]}[kind]
    # Две скорости Adam и альтернативный оптимизатор AdamW; MSE/MAE (L1).
    cfgs=list(product(arches,[(0.01 if scaled else 0.003,'Adam','MSE'),(0.003 if scaled else 0.001,'AdamW','MAE')]))
    best=None
    for arch,(lr,optname,lossname) in cfgs:
        torch.manual_seed(42); model=make(kind,h,arch)
        opt=(torch.optim.Adam if optname=='Adam' else torch.optim.AdamW)(model.parameters(),lr=lr)
        loss_fn=nn.MSELoss() if lossname=='MSE' else nn.L1Loss()
        history=[]; score=np.inf; best_state=None; best_ep=0
        for ep in range(180):
            model.train(); opt.zero_grad(); p=model(tx[tr]); loss=loss_fn(p,ty[tr]);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),100.);opt.step()
            model.eval()
            with torch.no_grad():
                pt=model(tx[tr]); pv=model(tx[va]); at=pt.numpy(); av=pv.numpy()
                if scaled:at=sy.inverse_transform(at);av=sy.inverse_transform(av)
                et=at-actual[tr];ev=av-actual[va]; val_mae=float(np.abs(ev).mean())
                history.append([float(loss_fn(pt,ty[tr])),float(loss_fn(pv,ty[va])),float(np.abs(et).mean()),val_mae])
                if np.isfinite(val_mae) and val_mae<score:
                    score=val_mae;best_state=copy.deepcopy(model.state_dict());best_ep=ep+1
        if best_state is not None and (best is None or score<best[0]):
            model.load_state_dict(best_state);model.eval()
            with torch.no_grad():pred=model(tx).numpy()
            params={'architecture':str(arch),'lr':lr,'optimizer':optname,'loss':lossname,'epochs':180,'best_epoch':best_ep,'batch_size':len(tr),'parameters':sum(p.numel() for p in model.parameters())}
            best=(score,pred,params,np.asarray(history))
    return best[1:]
