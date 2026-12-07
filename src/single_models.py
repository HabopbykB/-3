from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

def candidates():
    yield 'KNN',KNeighborsRegressor,{'n_neighbors':[3,5,10,20],'weights':['uniform','distance']}
    yield 'SVR',SVR,{'C':[1,10,100,1000],'gamma':['scale',0.01,0.1],'epsilon':[0.01,0.1],'kernel':['rbf']}
    yield 'Decision Tree',DecisionTreeRegressor,{'max_depth':[3,6,10,None],'min_samples_leaf':[1,4,10],'random_state':[42]}
