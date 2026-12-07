"""Лабораторная №3, вариант 2. Запуск: python main.py."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import json,csv
import numpy as np
from sklearn.model_selection import ParameterGrid
from src.data_loader import load_data,prepare,ROOT,FEATURES
from src.base_models import fit_base
from src import single_models,ensemble_models,neural_nets,visualization as vis
from src.evaluation import metrics,export_xlsx

def main():
    a=load_data();x,y,_,g,_,_=prepare(a,1,False);corr=np.corrcoef(np.column_stack([x[g[0]],y[g[0]]]).T);best=int(np.argmax(np.abs(corr[:-1,-1])));print('Train correlation:',corr, '\nBest feature:',FEATURES[best],flush=True);vis.initial(a,corr)
    records=[];rows=[];details=[]
    for mode in ['raw','scaled']:
        scaled=mode=='scaled'
        for h in [1,7]:
            x,y,actual,groups,sy,sx=prepare(a,h,scaled);tr,va,te=groups;print(mode,h,[len(i) for i in groups],flush=True)
            def add(name,p,params,history=None):
                pred=sy.inverse_transform(p) if scaled else p
                m=metrics(actual[te],pred[te]); val=metrics(actual[va],pred[va]);row={'method':name,'horizon':h,'mode':mode,**m,'val_MAE':val['MAE'],'parameters':params.get('parameters',None)};rows.append(row);details.append({**row,'settings':params});records.append(dict(name=name,h=h,mode=mode,actual=actual,pred=pred,groups=groups,params=params,history=history));print(name, {k:round(v,5) for k,v in m.items()},params,flush=True)
            if h==1:
                for name,p,params,_ in fit_base(x,y,tr,va,best):add(name,p,params)
                for name,cls,grid in list(single_models.candidates())+list(ensemble_models.candidates()):
                    best_score=np.inf;best_model=None;best_params=None
                    for params in ParameterGrid(grid):
                        model=cls(**params).fit(x[tr],y[tr,0]);p=model.predict(x[va])[:,None];p=sy.inverse_transform(p) if scaled else p;score=np.abs(p-actual[va]).mean()
                        if score<best_score:best_score=score;best_model=model;best_params=params
                    add(name,best_model.predict(x)[:,None],best_params)
                    if scaled and name in ['Decision Tree','Random Forest','Bagging','Gradient Boosting']:
                        model=best_model if name=='Decision Tree' else (best_model.estimators_[0,0] if name=='Gradient Boosting' else best_model.estimators_[0]);vis.tree(name,model)
            for kind in ['Персептрон','MLP','ResNet-MLP']:
                p,params,history=neural_nets.fit_nn(kind,x,y,actual,groups,sy,scaled);add(kind,p,params,history)
    out=ROOT/'results'; (out/'metrics.json').write_text(json.dumps({'correlation':corr.tolist(),'best_feature':FEATURES[best],'runs':details},ensure_ascii=False,indent=2),encoding='utf-8');
    export_xlsx(rows,details,corr,records)
    for r in records:vis.individual(r['name'],r['mode'],r['h'],r['actual'],r['pred'],r['groups'])
    for mode in ['raw','scaled']:
        vis.overview(records,mode);vis.overview(records,mode,True);vis.multi(records,mode)
        for h in [1,7]:vis.learning(records,h,mode)
    vis.approx(records,a,best)
    for r in records:
        name=f"{r['name'].replace(' ','_')}_{r['mode']}_{r['h']}";folder=out/'predictions';folder.mkdir(exist_ok=True);ix=np.concatenate(r['groups']);labels=np.concatenate([[n]*len(g) for n,g in zip(['train','val','test'],r['groups'])]);h=r['h'];
        with (folder/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['t','split']+[f'actual_{i}' for i in range(1,h+1)]+[f'pred_{i}' for i in range(1,h+1)]);w.writerows([[int(j),s,*r['actual'][j],*r['pred'][j]] for j,s in zip(ix,labels)])
        if r['history'] is not None:
            folder=out/'learning';folder.mkdir(exist_ok=True);np.savetxt(folder/(name+'.csv'),r['history'],delimiter=',',header='train_loss,val_loss,train_MAE,val_MAE',comments='')
    print('Готово: results/results_Comparison.xlsx',flush=True)
if __name__=='__main__':main()
