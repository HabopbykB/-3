import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import plot_tree
from .data_loader import ROOT,FEATURES
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2,'figure.dpi':120})
def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT/name,bbox_inches='tight'); plt.close(fig)
def initial(a,corr):
    fig,ax=plt.subplots(figsize=(11,4));
    for i,k in enumerate(FEATURES+['y']):ax.plot(a[:,i],label=k,lw=.9)
    ax.set_yscale('symlog',linthresh=20);ax.set(xlabel='Отсчёт t',ylabel='Значение (symlog)',title='Вариант 2: исходные признаки и целевая переменная');ax.legend(ncol=6);save(fig,'01_features.png')
    fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r');names=FEATURES+['y(t+1)'];ax.set_xticks(range(6),names);ax.set_yticks(range(6),names)
    for i in range(6):
        for j in range(6):ax.text(j,i,f'{corr[i,j]:.3f}',ha='center',va='center',color='white' if abs(corr[i,j])>.65 else 'black')
    ax.set_title('Корреляции Пирсона на Train');fig.colorbar(im,ax=ax);save(fig,'02_correlation.png')
def series(ax,y,p,g,res=False,legend=False):
    for i,(ix,col) in enumerate(zip(g,['#1674a8','#d58d16','#9d3e64'])):
        lab=['Train','Validation','Test'][i]
        if res:ax.plot(ix+1,(y-p)[ix],color=col,lw=.8,label=lab)
        else:
            ax.plot(ix+1,y[ix],color=col,lw=.9,label=lab+' факт');ax.plot(ix+1,p[ix],color=col,ls='--',lw=.9,alpha=.85,label=lab+' прогноз')
    for ix in g[1:]:ax.axvline(ix[0]+1,color='gray',ls=':',lw=.9)
    ax.set_yscale('symlog',linthresh=15);ax.set_xlabel('Отсчёт t+1');ax.set_ylabel('Ошибка' if res else 'y');
    if legend:ax.legend(fontsize=7,ncol=3,loc='upper left')
def individual(name,mode,h,y,p,g):
    fig,axs=plt.subplots(2,1,figsize=(10,6));series(axs[0],y[:,0],p[:,0],g,legend=True);series(axs[1],y[:,0],p[:,0],g,True,True);axs[0].set_title(f'{name} | {mode} | h={h} (первый шаг)');axs[1].set_title('Остатки: факт − прогноз');folder=OUT/'plots_5_1';folder.mkdir(exist_ok=True);save(fig,f'plots_5_1/{name.replace(" ","_")}_{mode}_{h}.png')
def overview(records,mode,res=False):
    selected=[r for r in records if r['mode']==mode and r['h']==1];fig,axs=plt.subplots(4,3,figsize=(15,12));
    for ax,r in zip(axs.flat,selected):series(ax,r['actual'][:,0],r['pred'][:,0],r['groups'],res);ax.set_title(r['name'])
    save(fig,f'{"08_residuals" if res else "07_predictions"}_{mode}.png')
def approx(records,a,best):
    selected=[r for r in records if r['mode']=='scaled' and r['h']==1][:3];fig,axs=plt.subplots(1,3,figsize=(13,4));
    for i,(ax,r) in enumerate(zip(axs,selected)):
        y=r['actual'][:,0];p=r['pred'][:,0];g=r['groups'];x=a[:-1,best] if i==0 else np.arange(1,len(y)+1)
        ax.scatter(x,y,s=5,alpha=.35,label='Исходные данные');ix=g[0][np.argsort(x[g[0]])];ax.plot(x[ix],p[ix],color='darkorange',label='Аппроксимация Train');ix=np.r_[g[1],g[2]];ix=ix[np.argsort(x[ix])];ax.plot(x[ix],p[ix],color='green',label='Прогноз Val/Test');ax.set_yscale('symlog',linthresh=15);ax.set_title(r['name']);ax.legend(fontsize=7);ax.set_xlabel(FEATURES[best] if i==0 else 'Отсчёт t+1')
    save(fig,'03_approximation.png')
def tree(name,model):
    fig,ax=plt.subplots(figsize=(16,7));plot_tree(model,max_depth=2,feature_names=FEATURES,filled=True,rounded=True,fontsize=9,ax=ax);ax.set_title(name+' — верхние три уровня (scaled)');save(fig,'04_'+name.replace(' ','_')+'.png')
def learning(records,h,mode):
    fig,axs=plt.subplots(2,3,figsize=(13,7));selected=[r for r in records if r['mode']==mode and r['h']==h and r['history'] is not None]
    for i,r in enumerate(selected):
        hist=r['history'];ep=np.arange(1,len(hist)+1)
        for j,off in enumerate([0,2]):
            ax=axs[j,i];ax.plot(ep,hist[:,off],label='Train');ax.plot(ep,hist[:,off+1],label='Validation');ax.axvline(r['params']['best_epoch'],color='gray',ls=':');ax.set_yscale('log');ax.set_title(r['name']+' / '+(r['params']['loss'] if j==0 else 'MAE (исх. шкала)'));ax.set_xlabel('Эпоха');ax.legend(fontsize=8)
    save(fig,f'05_learning_{h}_{mode}.png')
def multi(records,mode):
    selected=[r for r in records if r['mode']==mode and r['h']==7];fig,axs=plt.subplots(1,3,figsize=(12,3.8));g=selected[0]['groups'][2];
    for ax,ix in zip(axs,[g[0],g[len(g)//2],g[-1]]):
        ax.plot(range(1,8),selected[0]['actual'][ix],marker='o',label='Факт')
        for r in selected:ax.plot(range(1,8),r['pred'][ix],marker='.',label=r['name'])
        ax.set_yscale('symlog',linthresh=20);ax.set_title(f'Отсчёт t={ix}');ax.set_xlabel('Горизонт');ax.legend(fontsize=7)
    save(fig,f'09_multistep_{mode}.png')
