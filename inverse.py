from common import *
from scipy.optimize import least_squares
import common
true=p.copy(); t=np.linspace(0,1,51); x,u=ref(160,t,true)
rows=[]; obsrows=[]
for seed in [11,22,33]:
 rng=np.random.default_rng(seed);xy=rng.uniform(.05,.95,(60,2));y=ev(x,u,t,xy)[:,:2];scale=np.sqrt(np.mean(y*y,axis=0)); noise=rng.normal(size=y.shape)
 for sigma in [0,.02,.05]:
  yy=y+sigma*scale*noise;qt=torch.tensor(xy,dtype=torch.float32);yt=torch.tensor(yy,dtype=torch.float32);st=torch.tensor(scale,dtype=torch.float32)
  for i in range(len(xy)):obsrows.append([seed,sigma,*xy[i],*yy[i]])
  def fun(z):
   pp=dict(true,ka=z[0],kd=z[1]);xr,ur=ref(40,t,pp);return ((ev(xr,ur,t,xy)[:,:2]-yy)/scale).ravel()
  start=time.perf_counter(); ls=least_squares(fun,[.5,.4],bounds=([.05,.05],[1.5,1.5]),xtol=1e-7);dt=time.perf_counter()-start;sv=np.linalg.svd(ls.jac,compute_uv=False)
  rows.append(dict(seed=seed,noise=sigma,method='FV-NLS',ka=ls.x[0],kd=ls.x[1],error=np.linalg.norm(ls.x-[true['ka'],true['kd']])/np.linalg.norm([true['ka'],true['kd']]),seconds=dt,condition=sv[0]/sv[-1]))
  torch.manual_seed(seed);model=Net(True);raw=nn.Parameter(torch.logit(torch.tensor([.5,.4])/1.5));opt=torch.optim.Adam([*model.parameters(),raw],lr=.003);start=time.perf_counter();q=torch.rand(96,2);weights=torch.ones(4)
  for step in range(650):
   z=1.5*torch.sigmoid(raw);common.p=dict(true,ka=z[0],kd=z[1])
   if step%50==0:
    if step>0:
     cand=torch.rand(384,2);rr,_=res(model,cand);rr=rr.detach();a=rr/(rr.square().mean(0).sqrt()+1e-6);score=a.square().mean(1)+.5*(a[:,0]+a[:,1]).square()+.25*(a[:,1]+a[:,3]).square();q=torch.cat([torch.rand(48,2),cand[score.topk(48).indices]])
    else:q=torch.rand(96,2)
   rr,_=res(model,q);losses=rr.square().mean(0)
   if step%20==0:
    w=(losses.detach()+1e-6).rsqrt();w=(w/w.mean()).clamp(.2,5);weights=.9*weights+.1*w
   data=((model(qt)[:,:2]-yt)/st).square().mean();loss=(weights*losses).mean()+.1*data+1e-5*(z-torch.tensor([.5,.4])).square().sum();opt.zero_grad();loss.backward();opt.step()
  zz=(1.5*torch.sigmoid(raw)).detach().numpy();rows.append(dict(seed=seed,noise=sigma,method='BAC inverse',ka=zz[0],kd=zz[1],error=np.linalg.norm(zz-[true['ka'],true['kd']])/np.linalg.norm([true['ka'],true['kd']]),seconds=time.perf_counter()-start,condition=np.nan));print(rows[-2:],flush=True)
  common.p=true.copy()
pd.DataFrame(rows).to_csv(P/'results/inverse.csv',index=False);pd.DataFrame(obsrows,columns=['seed','noise','x','t','B','A']).to_csv(P/'results/observations.csv',index=False)
