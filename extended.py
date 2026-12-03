from common import *
from scipy.optimize import least_squares
from itertools import product
true=p.copy(); t=np.linspace(0,1,51); x,u=ref(160,t,true)
obs=pd.read_csv(P/'results/observations.csv'); old=pd.read_csv(P/'results/inverse.csv'); rows=[]
for (seed,noise),g in obs.groupby(['seed','noise']):
 xy=g[['x','t']].to_numpy(); yy=g[['B','A']].to_numpy(); scale=np.sqrt(np.mean(ev(x,u,t,xy)[:,:2]**2,axis=0)); prior=np.array([.5,.4]); truth=np.array([.7,.25])
 def fun(z):
  xr,ur=ref(40,t,dict(true,ka=z[0],kd=z[1])); return ((ev(xr,ur,t,xy)[:,:2]-yy)/scale).ravel()/np.sqrt(yy.size)
 for lam in [0,1e-4,1e-3,1e-2,.1]:
  def reg(z):return np.r_[fun(z),np.sqrt(lam)*(z-prior)]
  start=time.perf_counter(); fit=least_squares(reg,prior,bounds=([.05,.05],[1.5,1.5]),xtol=1e-8); z=fit.x
  rows.append(dict(seed=seed,noise=noise,lambda_=lam,ka=z[0],kd=z[1],error=np.linalg.norm(z-truth)/np.linalg.norm(truth),data_rmse=np.linalg.norm(fun(z)),seconds=time.perf_counter()-start))
pd.DataFrame(rows).to_csv(P/'results/regularization.csv',index=False); print('regularization complete',flush=True)
qdata=np.load(P/'results/predictions.npz'); xy=qdata['xy']; target=qdata['target']; rows=[]
for seed in [11,22,33]:
 for bounded,paired,balanced in product([False,True],repeat=3):
  torch.manual_seed(seed); model=Net(bounded); opt=torch.optim.Adam(model.parameters(),lr=.003); weights=torch.ones(4); start=time.perf_counter()
  for step in range(450):
   if step%50==0:
    if paired and step>0:
     cand=torch.rand(384,2); rr,_=res(model,cand); rr=rr.detach(); e=rr/(rr.square().mean(0).sqrt()+1e-6); score=e.square().mean(1)+.5*(e[:,0]+e[:,1]).square()+.25*(e[:,1]+e[:,3]).square(); q=torch.cat([torch.rand(48,2),cand[score.topk(48).indices]])
    else:q=torch.rand(96,2)
   rr,_=res(model,q); losses=rr.square().mean(0)
   if balanced and step%20==0:
    w=(losses.detach()+1e-6).rsqrt(); w=(w/w.mean()).clamp(.2,5); weights=.9*weights+.1*w
   loss=(weights*losses).mean(); opt.zero_grad(); loss.backward(); opt.step()
  with torch.no_grad(): pred=model(torch.tensor(xy,dtype=torch.float32)).numpy()
  er=np.linalg.norm(pred-target,axis=0)/np.linalg.norm(target,axis=0); qerr=np.linalg.norm(pred[:,3]-target[:,3])/np.linalg.norm(1-target[:,3]); rows.append(dict(seed=seed,bounded=int(bounded),paired=int(paired),balanced=int(balanced),**dict(zip(keys,er)),mean=er.mean(),damage=qerr,seconds=time.perf_counter()-start)); print(rows[-1],flush=True); pd.DataFrame(rows).to_csv(P/'results/factorial.csv',index=False)
r=pd.read_csv(P/'results/regularization.csv'); fig,ax=plt.subplots(figsize=(7,3.6),layout='constrained')
for lam,g in r.groupby('lambda_'):
 m=g.groupby('noise').error.mean(); ax.plot(m.index*100,m.values*100,'o-',label=f'FV lambda={lam:g}')
m=old[old.method=='BAC inverse'].groupby('noise').error.mean(); ax.plot(m.index*100,m.values*100,'ks--',label='BAC inverse'); ax.set(xlabel='Noise level (%)',ylabel='Mean parameter error (%)');ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.2);fig.savefig(P/'figures/regularization.png',dpi=190);plt.close(fig)
f=pd.DataFrame(rows); m=f.groupby(['bounded','paired','balanced'])[['mean','damage']].mean()*100; fig,ax=plt.subplots(figsize=(7,3.5),layout='constrained'); labels=[''.join(map(str,k)) for k in m.index]; xx=np.arange(len(m));ax.bar(xx-.18,m['mean'],.36,label='Mean field error');ax.bar(xx+.18,m.damage,.36,label='Damage error');ax.set(xticks=xx,xticklabels=labels,ylabel='Relative L2 error (%)',xlabel='Flags: bounded / paired / balanced');ax.legend();ax.grid(axis='y',alpha=.2);fig.savefig(P/'figures/factorial.png',dpi=190);plt.close(fig)
