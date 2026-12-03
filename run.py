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
times=np.linspace(0,1,51);x,u=ref(160,times);np.savez_compressed(P/'results/reference.npz',x=x,t=times,u=u)
xx,tt=np.meshgrid(np.linspace(.02,.98,49),times);xy=np.column_stack([xx.ravel(),tt.ravel()]);target=ev(x,u,times,xy)
mesh=[]
for n in [20,40,80]:
 xn,un=ref(n,times);diff=ev(xn,un,times,xy)-target;mesh.append(dict(n=n,**{k:float(np.linalg.norm(diff[:,i])/np.linalg.norm(target[:,i])) for i,k in enumerate(keys)}))
pd.DataFrame(mesh).to_csv(P/'results/mesh.csv',index=False)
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
configs=[('PINN',False,False,False),('Bounded',True,False,False),('RAR',True,True,False),('BAC-PINN',True,True,True)]
rows=[];predictions={};history=[]
for seed in [11,22,33]:
 for name,bounded,adaptive,full in configs:
  torch.manual_seed(seed);model=Net(bounded);opt=torch.optim.Adam(model.parameters(),lr=.003);weights=torch.ones(4);q=torch.rand(96,2);start=time.perf_counter()
  for step in range(450):
   if step%50==0:
    if adaptive and step>0:
     cand=torch.rand(384,2);rr,_=res(model,cand);rr=rr.detach();z=rr/(rr.square().mean(0).sqrt()+1e-6);score=z.square().mean(1)
     if full:score=score+.5*(z[:,0]+z[:,1]).square()+.25*(z[:,1]+z[:,3]).square()
     q=torch.cat([torch.rand(48,2),cand[score.topk(48).indices]])
    else:q=torch.rand(96,2)
   rr,_=res(model,q);losses=rr.square().mean(0)
   if full and step%20==0:
    w=(losses.detach()+1e-6).rsqrt();w=(w/w.mean()).clamp(.2,5);weights=.9*weights+.1*w
   loss=(weights*losses).mean();opt.zero_grad();loss.backward();opt.step()
   if step%50==0 or step==449:history.append(dict(seed=seed,method=name,step=step,residual=float(losses.mean().detach())))
  duration=time.perf_counter()-start
  with torch.no_grad():pred=model(torch.tensor(xy,dtype=torch.float32)).numpy()
  err=np.linalg.norm(pred-target,axis=0)/np.linalg.norm(target,axis=0);rr,_=res(model,torch.tensor(xy[::5],dtype=torch.float32));rr=rr.detach().numpy();violate=((pred[:,0]<0)|(pred[:,1]<0)|(pred[:,1]>1)|(pred[:,2]<0)|(pred[:,3]<0)|(pred[:,3]>1)).mean()
  rows.append(dict(seed=seed,method=name,**dict(zip(keys,err)),mean=err.mean(),seconds=duration,violation=violate,balance_rmse=np.sqrt(np.mean((rr[:,0]+rr[:,1])**2)),residual_rmse=np.sqrt(np.mean(rr**2))))
  predictions[f'{name}_{seed}']=pred;print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(P/'results/forward.csv',index=False);pd.DataFrame(history).to_csv(P/'results/history.csv',index=False);np.savez_compressed(P/'results/predictions.npz',xy=xy,target=target,**predictions)
fig,axs=plt.subplots(2,2,figsize=(8,5.5),layout='constrained')
for j,ax in enumerate(axs.flat):
 ax.plot(xx[-1],target.reshape(51,49,4)[-1,:,j],label='Reference',lw=2);ax.plot(xx[-1],predictions['PINN_11'].reshape(51,49,4)[-1,:,j],'--',label='PINN');ax.plot(xx[-1],predictions['BAC-PINN_11'].reshape(51,49,4)[-1,:,j],':',label='BAC-PINN',lw=2);ax.set(xlabel='Normalized coordinate',ylabel=keys[j]);ax.grid(alpha=.2)
axs[0,0].legend(fontsize=8);fig.savefig(P/'figures/profiles.png',dpi=190);plt.close(fig)
df=pd.DataFrame(rows);m=df.groupby('method',sort=False)['mean'].agg(['mean','std']);fig,ax=plt.subplots(figsize=(6.8,3.4),layout='constrained');ax.bar(m.index,m['mean'],yerr=m['std'],capsize=4);ax.set(ylabel='Mean relative L2 error',yscale='log');ax.grid(axis='y',alpha=.2);fig.savefig(P/'figures/errors.png',dpi=190);plt.close(fig)
json.dump(dict(parameters=p,seeds=[11,22,33],steps=450,batch=96,torch=torch.__version__,numpy=np.__version__,platform=platform.platform()),open(P/'results/config.json','w'),indent=2)
