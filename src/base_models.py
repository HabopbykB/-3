"""Базовые регрессии, включая нелинейную аппроксимацию SciPy."""
import numpy as np
from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression

def basis(x):
    a,b,c,d,e=x.T
    return np.column_stack([np.ones(len(x)),a,b,c,d,e,a*a,b*b,c*c,d*d,e*e,a*b])

def fit_base(x,y,train,val,best):
    yy=y[:,0]
    for name,xx in [('Парная регрессия',x[:,[best]]),('Множественная регрессия',x)]:
        model=LinearRegression().fit(xx[train],yy[train]); yield name,model.predict(xx)[:,None],{'intercept':float(model.intercept_),'coef':model.coef_.tolist()},None
    # Полином второй степени: кривизна тренда; все пять признаков.
    def f(z,*p): return basis(z.T)@np.asarray(p)
    mat=basis(x[train]); p0=np.linalg.lstsq(mat,yy[train],rcond=None)[0]
    p,_=curve_fit(f,x[train].T,yy[train],p0=p0,jac=lambda z,*p:basis(z.T),maxfev=10000)
    yield 'Нелинейная регрессия',f(x.T,*p)[:,None],{'basis':'1,a,b,c,d,e,a²,b²,c²,d²,e²,a*b','coef':p.tolist()},None
