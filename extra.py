import pathlib,numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
P=pathlib.Path(__file__).parent
z=np.load(P/'results/predictions.npz');q=1-z['target'][:,3];rows=[]
for key in z.files:
 if key in ['xy','target']:continue
 rows.append({'method':key.rsplit('_',1)[0],'seed':int(key.rsplit('_',1)[1]),'damage_error':np.linalg.norm(1-z[key][:,3]-q)/np.linalg.norm(q)})
pd.DataFrame(rows).to_csv(P/'results/damage.csv',index=False)
fig,ax=plt.subplots(figsize=(9,3.3));ax.set(xlim=(0,10),ylim=(0,4));ax.axis('off')
def box(x,y,w,h,t,c='#e8eff5'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05',facecolor=c,edgecolor='#30465b'));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=10)
def arrow(x,y,X,Y):ax.annotate('',xy=(X,Y),xytext=(x,y),arrowprops=dict(arrowstyle='->',color='#30465b',lw=1.5))
box(.15,1.65,1.5,.8,'x, t\ncosine input');box(2.05,1.65,1.7,.8,'Shared MLP\n2 × 24 tanh');box(4.15,1.65,2.0,.8,'Constrained heads\nB, A, I, H');box(6.65,1.65,1.55,.8,'AD residuals\nRᴮ, Rᴬ, Rᴵ, Rᴴ');box(8.6,1.65,1.2,.8,'Weighted\nloss');box(6.4,.15,2.0,.85,'Coupled residual\nresampling','#f2e9d7');box(8.55,2.95,1.3,.65,'Adam update','#f2e9d7')
for x,X in [(1.65,2.05),(3.75,4.15),(6.15,6.65),(8.2,8.6)]:arrow(x,2.05,X,2.05)
arrow(7.4,1.65,7.4,1);arrow(9.2,2.45,9.2,2.95);ax.annotate('',xy=(2.9,2.45),xytext=(8.55,3.28),arrowprops=dict(arrowstyle='->',connectionstyle='angle,angleA=180,angleB=90,rad=6',color='#30465b'));ax.text(4.9,3.4,'Parameter update',ha='center',fontsize=9);ax.text(4.3,.78,'Refresh collocation set',ha='center',fontsize=9);ax.plot([6.4,.9,.9],[.58,.58,1.38],color='#30465b',lw=1.4);arrow(.9,1.38,.9,1.65)
fig.savefig(P/'figures/architecture.png',dpi=200,bbox_inches='tight');plt.close(fig)
