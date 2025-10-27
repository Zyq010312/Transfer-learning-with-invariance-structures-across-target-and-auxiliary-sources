# -*- coding: utf-8 -*-
"""
Created on Sun Oct 26 23:30:49 2025

@author: zhangyq
"""

import numpy as np
import pandas as pd
import sympy
from sympy import symbols, diff, Eq, solve, Poly, Abs
from scipy.optimize import fsolve
from scipy import linalg
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import KFold
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import random
import time

def data1(p,n1,n2,sigma_eps,seed):
    
    mu = [0 for _ in range(p)]
    sigma = np.zeros((p,p))
    
    for i in range(p):
        for j in range(p):
            sigma[i,j] = 0.5**abs(j-i)
            
    beta_1 = np.hstack((0.5*np.ones(5), np.zeros(p-5)))
    beta_2 = np.hstack((0.5*np.ones(5),2*np.ones(20),np.zeros(p-25)))
    
    np.random.seed(seed)
    X1 = np.random.multivariate_normal(mu, sigma, n1)
    X2 = np.random.multivariate_normal(mu, sigma, n2)
    np.random.seed(seed)
    epsilon1 = np.random.normal(0, sigma_eps, n1)
    epsilon2 = np.random.normal(0, sigma_eps, n2)
    
    y1 = X1@beta_1 + epsilon1
    y2 = X2@beta_2 + epsilon2
    
    X1_y1 = np.append(np.array(X1), y1.reshape(X1.shape[0],1), axis=1)
    X2_y2 = np.append(np.array(X2), y2.reshape(X2.shape[0],1), axis=1)
    
    X = np.append(X1,X2,axis=0)
    y = np.append(y1,y2,axis=0)
    
    #划分训练集和测试集
    np.random.seed(seed)
    train_X1_y1, test_X1_y1 = train_test_split(X1_y1, test_size=0.3)#, random_state=42
    train_X2_y2, test_X2_y2 = train_test_split(X2_y2, test_size=0.3)#, random_state=42
    
    train_X1 = train_X1_y1[:,range(p)]
    test_X1 = test_X1_y1[:,range(p)]
    train_y1 = train_X1_y1[:,p]
    test_y1 = test_X1_y1[:,p]
    
    train_X2 = train_X2_y2[:,range(p)]
    test_X2 = test_X2_y2[:,range(p)]
    train_y2 = train_X2_y2[:,p]
    test_y2 = test_X2_y2[:,p]
    
    n1_train = train_X1.shape[0]
    n2_train = train_X2.shape[0]
    
    return beta_1, beta_2, p, train_X1, test_X1, train_y1, test_y1, train_X2, test_X2, train_y2, test_y2, n1_train, n2_train

def data4(p,n1,n2,sigma_eps,seed):
    
    mu = [0 for _ in range(p)]
    sigma1 = np.zeros((p,p))
    sigma2 = np.zeros((p,p))
    
    for i in range(p):
        for j in range(p):
            sigma1[i,j] = 0.5**abs(j-i)
            sigma2[i,j] = 0.3**abs(j-i)
            
    beta_1 = np.hstack((0.5*np.ones(5), np.zeros(p-5)))
    beta_2 = np.hstack((0.5*np.ones(5),2*np.ones(20),np.zeros(p-25)))
    
    np.random.seed(seed)
    X1 = np.random.multivariate_normal(mu, sigma1, n1)
    X2 = np.random.multivariate_normal(mu, sigma2, n2)
    np.random.seed(seed)
    epsilon1 = np.random.normal(0, sigma_eps, n1)
    epsilon2 = np.random.normal(0, sigma_eps, n2)
    
    y1 = X1@beta_1 + epsilon1
    y2 = X2@beta_2 + epsilon2
    
    X1_y1 = np.append(np.array(X1), y1.reshape(X1.shape[0],1), axis=1)
    X2_y2 = np.append(np.array(X2), y2.reshape(X2.shape[0],1), axis=1)
    
    X = np.append(X1,X2,axis=0)
    y = np.append(y1,y2,axis=0)
    
    #划分训练集和测试集
    np.random.seed(seed)
    train_X1_y1, test_X1_y1 = train_test_split(X1_y1, test_size=0.3)#, random_state=42
    train_X2_y2, test_X2_y2 = train_test_split(X2_y2, test_size=0.3)#, random_state=42
    
    train_X1 = train_X1_y1[:,range(p)]
    test_X1 = test_X1_y1[:,range(p)]
    train_y1 = train_X1_y1[:,p]
    test_y1 = test_X1_y1[:,p]
    
    train_X2 = train_X2_y2[:,range(p)]
    test_X2 = test_X2_y2[:,range(p)]
    train_y2 = train_X2_y2[:,p]
    test_y2 = test_X2_y2[:,p]
    
    n1_train = train_X1.shape[0]
    n2_train = train_X2.shape[0]
    
    return beta_1, beta_2, p, train_X1, test_X1, train_y1, test_y1, train_X2, test_X2, train_y2, test_y2, n1_train, n2_train

#计算测试集lmse和lbeta2norm
def mse_y_beta(beta, beta_real, test_X, test_y, intercept = 0, intercept_real = 0):
    y_pred = np.dot(test_X, beta) + intercept
    lmse = np.log((sum([(test_y[k]-y_pred[k])**2 for k in range(len(test_y))]))/len(test_y))
    lbeta2norm = np.log(sum([(beta_real[k]-beta[k])**2 for k in range(len(beta_real))]))
    return lmse, lbeta2norm

def fprtpr(beta, beta_real):
    fp = np.sum((beta != 0) & (beta_real == 0))
    fn = np.sum((beta == 0) & (beta_real != 0))
    tn = np.sum((beta == 0) & (beta_real == 0))
    tp = np.sum((beta != 0) & (beta_real != 0))
    fpr = fp/(fp+tn)
    tpr = tp/(fn+tp)
    return fpr, tpr

#########################  JIATE  #########################
def p_imp(train_X1, train_X2, train_y1, train_y2, imp_num):
    n1_train = train_X1.shape[0]
    n2_train = train_X2.shape[0]
    p = train_X1.shape[1]
    p_imp = list(range(p))
    imp = len(p_imp)
    while imp > imp_num:
        X = np.concatenate((train_X1,train_X2),axis=0)
        y = np.concatenate((train_y1,train_y2),axis=0)
        X_y = np.append(np.array(X), y.reshape(X.shape[0],1), axis=1)
        X1_y1 = np.append(np.array(train_X1), train_y1.reshape(train_X1.shape[0],1), axis=1)
        X2_y2 = np.append(np.array(train_X2), train_y2.reshape(train_X2.shape[0],1), axis=1)
        
        np.random.seed(123)
        X1_y1_ttrain, X1_y1_ttest = train_test_split(X1_y1, test_size=0.3, random_state=42)
        np.random.seed(123)
        X2_y2_ttrain, X2_y2_ttest = train_test_split(X2_y2, test_size=0.3, random_state=42)
        
        X1_ttrain = X1_y1_ttrain[:,range(p)]
        X1_ttest = X1_y1_ttest[:,range(p)]
        y1_ttrain = X1_y1_ttrain[:,p]
        y1_ttest = X1_y1_ttest[:,p]
        
        X2_ttrain = X2_y2_ttrain[:,range(p)]
        X2_ttest = X2_y2_ttest[:,range(p)]
        y2_ttrain = X2_y2_ttrain[:,p]
        y2_ttest = X2_y2_ttest[:,p]
        
        n1_test = X1_ttest.shape[0]
        n2_test = X2_ttest.shape[0]
        
        X_ttrain = np.concatenate((X1_ttrain,X2_ttrain),axis=0)
        y_ttrain = np.concatenate((y1_ttrain,y2_ttrain),axis=0)
        X_ttest = np.concatenate((X1_ttest,X2_ttest),axis=0)
        y_ttest = np.concatenate((y1_ttest,y2_ttest),axis=0)
        
        model = LinearRegression()    
        model.fit(X_ttrain, y_ttrain)
        y1_ttest_pred = model.predict(X1_ttest)
        y2_ttest_pred = model.predict(X2_ttest)
        epsilon1 = y1_ttest - y1_ttest_pred
        epsilon2 = y2_ttest - y2_ttest_pred
        
        J = []
        for j in range(len(p_imp)):
            E_X1_eps = 1/n1_test*(X1_ttest[:,j]@epsilon1)
            E_X2_eps = 1/n2_test*(X2_ttest[:,j]@epsilon2)
            omg1 = n1_test/(n1_test+n2_test)
            omg2 = n2_test/(n1_test+n2_test)
            J_i = omg1*(E_X1_eps)**2+omg2*(E_X2_eps)**2
            J.append(J_i)
        del p_imp[J.index(max(J))]
        imp = len(p_imp)
    return p_imp

#选择JIATE估计的最优lambda（k折交叉验证）
def adaptive_lasso_lambda_best(p, beta_imp_isnotnull, X1, X2, y1, y2, n1, n2, n_split):

    lambda1_vec = np.linspace(0.0001,0.005,21)
    lambda2_vec = np.linspace(0.0001,0.005,21)
    mse_lambda12 = []
    for i in range(len(lambda1_vec)):
        for j in range(len(lambda2_vec)):
            lambda1 = lambda1_vec[i]
            lambda2 = lambda2_vec[j]
            skfolds = StratifiedKFold(n_splits=n_split,shuffle=False)  # 初始化KFold
            mse_fold_vec = []
            
            y = np.append(y1/np.sqrt(n1),y2/np.sqrt(n2))
            X_up = np.concatenate((X1/np.sqrt(n1), np.zeros((n1,p))), axis=1)
            X_down = np.concatenate((X2/np.sqrt(n2), X2/(np.sqrt(n2)*(lambda2/lambda1))), axis=1)
            idx_up = np.zeros(X_up.shape[0])
            idx_down = np.ones(X_down.shape[0])
            idx = np.concatenate((idx_up,idx_down), axis=0)
            X = np.concatenate((X_up, X_down), axis=0)
            for train_index , test_index in skfolds.split(X,idx):# 调用split方法切分数据
                fold1_train_X, fold1_train_y = X[train_index], y[train_index]
                test_index_up = []
                for k in range(len(test_index)):
                    if idx[test_index[k]] == 0:
                        test_index_up.append(test_index[k])
                fold1_test_X, fold1_test_y = X1[test_index_up], y1[test_index_up]
                n_features_up = X1.shape[1]
                n_features_down = X2.shape[1]
                weights_up = np.ones(n_features_up)
                weights_down = 0.5*np.ones(n_features_down)
                weights_down[beta_imp_isnotnull] = np.ones(len(beta_imp_isnotnull))
                weights = np.concatenate((weights_up,weights_down), axis=0)
                fold1_train_X = fold1_train_X/weights
                lasso = Lasso(random_state = 42)
                lasso.set_params(alpha = lambda1, fit_intercept=False)
                beta = lasso.fit(fold1_train_X, fold1_train_y).coef_[:p,]
                gama = lasso.fit(fold1_train_X, fold1_train_y).coef_[p:,]
                intercept = lasso.fit(fold1_train_X, fold1_train_y).intercept_
                #计算测试集的MSE
                y_pred = np.dot(fold1_test_X, beta) + intercept
                mse_fold = sum([(fold1_test_y[k]-y_pred[k])**2 for k in range(len(fold1_test_y))])
                mse_fold_vec.append(mse_fold)
            mse = np.mean(mse_fold_vec)
            mse_dict = {'mse':mse, 'lambda1':lambda1, 'lambda2':lambda2}
            mse_lambda12.append(mse_dict)
    mse = [mse_lambda12[i]['mse'] for i in range(len(mse_lambda12))]
    index = mse.index(min(mse))
    lambda1 = mse_lambda12[index]['lambda1']
    lambda2 = mse_lambda12[index]['lambda2']
    return lambda1, lambda2

def two_adaptive_lasso2(p, beta_imp_isnotnull, w, train_X1, test_X1, train_y1, test_y1, train_X2, test_X2, train_y2, test_y2, n1_train, n2_train, simulation = True):
    
    #确定最优lambda1、lambda2
    lambda1, lambda2 = adaptive_lasso_lambda_best(p, beta_imp_isnotnull, train_X1, train_X2, train_y1, train_y2, n1_train, n2_train, n_split = 5)
    
    #两阶段adaptive lasso估计
    two_train_y = np.append(train_y1/np.sqrt(n1_train),train_y2/np.sqrt(n2_train))
    two_train_X_up = np.concatenate((train_X1/np.sqrt(n1_train), np.zeros((n1_train,p))), axis=1)
    two_train_X_down = np.concatenate((train_X2/np.sqrt(n2_train), train_X2/(np.sqrt(n2_train)*(lambda2/lambda1))), axis=1)
    two_train_X = np.concatenate((two_train_X_up, two_train_X_down), axis=0)

    n_features_up = train_X1.shape[1]
    n_features_down = train_X2.shape[1]
    weights_up = np.ones(n_features_up)
    weights_down = w * np.ones(n_features_down)
    weights_down[beta_imp_isnotnull] = np.ones(len(beta_imp_isnotnull))
    weights = np.concatenate((weights_up,weights_down), axis=0)
    two_train_X = two_train_X/weights

    lasso = Lasso(random_state = 42)
    lasso.set_params(alpha = lambda1, fit_intercept=False)
    beta_two_lasso = lasso.fit(two_train_X, two_train_y).coef_[:p,]/weights_up
    beta_two_gama = lasso.fit(two_train_X, two_train_y).coef_[p:,]/weights_down
    intercept_two_lasso = lasso.fit(two_train_X, two_train_y).intercept_

    lmse_two_lasso, lbeta2norm_two_lasso = mse_y_beta(beta = beta_two_lasso, beta_real = beta_1, test_X = test_X1, test_y = test_y1)
    fpr_two_lasso, tpr_two_lasso = fprtpr(beta = beta_two_lasso, beta_real = beta_1)
    return lambda1, lambda2, lmse_two_lasso, lbeta2norm_two_lasso, fpr_two_lasso, tpr_two_lasso

for i in range(20):
    n = i+1
    #数据生成
    #senerio1数据
    beta_1, beta_2, p, train_X1, test_X1, train_y1, test_y1, train_X2, test_X2, train_y2, test_y2, n1_train, n2_train = data1(p=200, n1=50, n2=100, sigma_eps=0.5, seed = n)
    #senerio4数据
    #beta_1, beta_2, p, train_X1, test_X1, train_y1, test_y1, train_X2, test_X2, train_y2, test_y2, n1_train, n2_train = data4(p=200, n1=100, n2=200, sigma_eps=2, seed = n)
    
    
    #JIATE结果
    start_time_AL1 = time.time()
    #第一阶段
    beta_imp_isnotnull = p_imp(train_X1, train_X2, train_y1, train_y2, 5)
    end_time_AL1 = time.time()
    time_AL1 = end_time_AL1 - start_time_AL1
    
    #第二阶段
    w_array = np.linspace(0.1,1,10)
    two_w_result = pd.DataFrame({}, columns=['w', 'lambda1_two', 'lambda2_two', 'lmse_two_lasso', 'lbeta2norm_two_lasso','fpr','tpr','time'])
    for i in w_array:
        w = i
        start_time_AL2 = time.time()
        lambda1_two, lambda2_two, lmse_two_lasso, lbeta2norm_two_lasso, fpr_two_lasso, tpr_two_lasso = two_adaptive_lasso2(p, beta_imp_isnotnull, w, train_X1, test_X1, train_y1, test_y1, train_X2, test_X2, train_y2, test_y2, n1_train, n2_train)
        end_time_AL2 = time.time()
        time_AL2 = end_time_AL2 - start_time_AL2
        new_row = pd.Series([w, lambda1_two, lambda2_two, lmse_two_lasso, lbeta2norm_two_lasso,fpr_two_lasso, tpr_two_lasso, time_AL2], index=two_w_result.columns)
        two_w_result.loc[len(two_w_result)] = new_row
    lbeta2norm_min_index = two_w_result['lbeta2norm_two_lasso'].idxmin()
    best_two_result = list(two_w_result.iloc[lbeta2norm_min_index,1:8])
    best_time_AL2 = two_w_result['time'].iloc[lbeta2norm_min_index]
    time_AL = time_AL1 + best_time_AL2

    lmse_w = two_w_result['lmse_two_lasso']
    lbeta2norm_w = two_w_result['lbeta2norm_two_lasso']
    lmse_l2norm_w = pd.DataFrame({'w':w_array,'lmse_two_lasso':lmse_w,'lbeta2norm_two_lasso':lbeta2norm_w})