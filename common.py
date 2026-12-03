import time, json, pathlib, platform
import numpy as np, pandas as pd, torch
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
P=pathlib.Path(__file__).resolve().parent
for d in ['results','figures']: (P/d).mkdir(exist_ok=True)
torch.set_num_threads(1)
p=dict(DB=.02,DI=.04,rB=.6,rA=.4,KB=1.,KA=1.,ka=.7,kd=.25,muB=.4,muA=.3,alpha=.5,KI=.3,delta=.4,gamma=.35,rho=.15)
keys=['B','A','I','H']
def ic(x):
 c=np.cos(np.pi*x);return np.stack([.18+.12*c,.08+.03*c,.12+.02*c,.95-.02*c],axis=-1)
def reaction(u,p):
 B,A,I,H=u.T;a=p['ka']*B*(1-A);d=p['kd']*A
 return np.stack([p['rB']*B*(1-B)-a+d-p['muB']*I*B,a+p['rA']*A*(1-A)-d-p['muA']*I*A,p['alpha']*(B+A)/(p['KI']+B+A)-p['delta']*I,-p['gamma']*A*H+p['rho']*(1-H)],axis=-1)
def ref(n,times,p=p):
 x=(np.arange(n)+.5)/n
 def rhs(t,y):
  u=y.reshape(n,4);r=reaction(u,p);lap=(np.vstack([u[0],u[:-1]])-2*u+np.vstack([u[1:],u[-1]]))*n*n;r[:,0]+=p['DB']*lap[:,0];r[:,2]+=p['DI']*lap[:,2];return r.ravel()
 s=solve_ivp(rhs,(0,1),ic(x).ravel(),t_eval=times,method='DOP853',rtol=1e-8,atol=1e-10);assert s.success
 return x,s.y.T.reshape(-1,n,4)
def ev(x,u,t,xy):return RegularGridInterpolator((t,x),u,bounds_error=False,fill_value=None)(xy[:,[1,0]])
class Net(nn.Module):
 def __init__(self,bounded):
  super().__init__();self.bounded=bounded;self.net=nn.Sequential(nn.Linear(2,24),nn.Tanh(),nn.Linear(24,24),nn.Tanh(),nn.Linear(24,4))
 def forward(self,q):
  c=torch.cos(torch.pi*q[:,0:1]);t=q[:,1:2];ini=torch.cat([.18+.12*c,.08+.03*c,.12+.02*c,.95-.02*c],1);z=t*self.net(torch.cat([c,2*t-1],1))
  if not self.bounded:return ini+z
  return torch.cat([ini[:,0:1]*torch.exp(z[:,0:1]),torch.sigmoid(torch.logit(ini[:,1:2])+z[:,1:2]),ini[:,2:3]*torch.exp(z[:,2:3]),torch.sigmoid(torch.logit(ini[:,3:4])+z[:,3:4])],1)
def grad(v,q):return torch.autograd.grad(v.sum(),q,create_graph=True)[0]
def res(model,q):
 q=q.detach().requires_grad_(True);v=model(q);B,A,I,H=v.unbind(1);g=[grad(v[:,i],q) for i in range(4)];a=p['ka']*B*(1-A);d=p['kd']*A
 r=torch.stack([g[0][:,1]-p['DB']*grad(g[0][:,0],q)[:,0]-p['rB']*B*(1-B)+a-d+p['muB']*I*B,g[1][:,1]-a-p['rA']*A*(1-A)+d+p['muA']*I*A,g[2][:,1]-p['DI']*grad(g[2][:,0],q)[:,0]-p['alpha']*(B+A)/(p['KI']+B+A)+p['delta']*I,g[3][:,1]+p['gamma']*A*H-p['rho']*(1-H)],1);return r,v
