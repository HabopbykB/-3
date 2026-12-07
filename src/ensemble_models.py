from sklearn.ensemble import RandomForestRegressor,BaggingRegressor,GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

def bagging(depth,n_estimators,max_samples,random_state):
    return BaggingRegressor(estimator=DecisionTreeRegressor(max_depth=depth,random_state=random_state),n_estimators=n_estimators,max_samples=max_samples,random_state=random_state,n_jobs=1)

def candidates():
    yield 'Random Forest',RandomForestRegressor,{'n_estimators':[40,80],'max_depth':[4,8,None],'max_features':[1.0,0.8],'random_state':[42],'n_jobs':[1]}
    yield 'Bagging',bagging,{'depth':[4,8,None],'n_estimators':[40,80],'max_samples':[0.8,1.0],'random_state':[42]}
    yield 'Gradient Boosting',GradientBoostingRegressor,{'n_estimators':[50,100],'max_depth':[2,3,5],'learning_rate':[0.05,0.1],'random_state':[42]}
