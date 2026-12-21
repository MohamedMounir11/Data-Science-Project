from pathlib import Path
import json, time, warnings
import numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_validate, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_recall_fscore_support, confusion_matrix, f1_score, silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import AdaBoostRegressor, AdaBoostClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from scipy import sparse
warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/autos.csv'; PROC=ROOT/'data/processed'; ART=ROOT/'artifacts'; RES=ROOT/'results'
for p in [PROC,ART,RES]: p.mkdir(parents=True,exist_ok=True)
SEED=42

def clean_data():
    d=pd.read_csv(RAW,encoding='latin1')
    audit={'raw_rows':len(d),'raw_columns':len(d.columns),'raw_duplicates':int(d.duplicated().sum())}
    d=d.drop_duplicates().copy()
    d['price']=pd.to_numeric(d['price'].astype(str).str.replace(r'[^0-9]','',regex=True),errors='coerce')
    d['odometer']=pd.to_numeric(d['odometer'].astype(str).str.replace(r'[^0-9]','',regex=True),errors='coerce')
    d.loc[d.price<=0,'price']=np.nan
    d.loc[d.powerPS<=0,'powerPS']=np.nan
    d.loc[d.powerPS>900,'powerPS']=np.nan
    d.loc[d.monthOfRegistration.eq(0),'monthOfRegistration']=np.nan
    d.loc[~d.yearOfRegistration.between(1911,2016),'yearOfRegistration']=np.nan
    # Listing text that indicates wanted/trade/parts rather than an ordinary sale.
    non_sale=d.name.fillna('').str.lower().str.contains(r'(^|_)(suche|kaufe|tausch|tausche|schlachte|leasinguebernahme)(_|$)',regex=True)
    d.loc[non_sale,'price']=np.nan
    # Remove constant/uninformative and identifier/date/free-text fields from modelling, retain in cleaned file for audit.
    d.to_csv(PROC/'autos_cleaned.csv',index=False)
    d.to_csv(PROC/'autos_initial_clean.csv',index=False)
    audit.update({'clean_rows':len(d),'clean_columns':len(d.columns),'duplicate_rows_removed':audit['raw_duplicates'],'non_sale_or_invalid_price_rows':int(d.price.isna().sum()),'missing_after_cleaning':{k:int(v) for k,v in d.isna().sum().items() if v}})
    (RES/'cleaning_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return d

def make_preprocessor(X, scaler='standard', numeric_strategy='median', categorical_strategy='most_frequent'):
    nums=X.select_dtypes(include='number').columns.tolist(); cats=X.select_dtypes(exclude='number').columns.tolist()
    sc={'standard':StandardScaler(),'minmax':MinMaxScaler(),'none':'passthrough'}[scaler]
    num=Pipeline([('imputer',SimpleImputer(strategy=numeric_strategy,add_indicator=True)),('scaler',sc)])
    cat=Pipeline([('imputer',SimpleImputer(strategy=categorical_strategy)),('encoder',OneHotEncoder(handle_unknown='ignore',min_frequency=10))])
    return ColumnTransformer([('num',num,nums),('cat',cat,cats)]),nums,cats

def main():
    d=clean_data()
    # Use only information available about the car; price/name/dates/postal code excluded from predictors.
    excluded=['price','name','dateCrawled','dateCreated','lastSeen','postalCode','seller','offerType','nrOfPictures']
    valid=d[d.price.notna()].copy()
    # Retain plausible rare high-value cars; cap only the clearly corrupted extreme listing prices.
    valid=valid[valid.price<=5_000_000].copy()
    if len(valid)>15000:
        valid=valid.sample(n=15000, random_state=SEED).copy()
    X=valid.drop(columns=[c for c in excluded if c in valid.columns])
    y=np.log1p(valid.price)
    y_band=pd.qcut(valid.price,3,labels=['Low','Medium','High'])
    Xtr,Xte,yrtr,yrte,yctr,ycte=train_test_split(X,y,y_band,test_size=.2,random_state=SEED,stratify=y_band)
    ytrue=np.expm1(yrte)
    results=[]; fitted={}
    for label,est in [('Linear Regression',LinearRegression()),('Decision Tree',DecisionTreeRegressor(max_depth=15,min_samples_split=10,min_samples_leaf=5,random_state=SEED)),('AdaBoost',AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=8,min_samples_leaf=10,random_state=SEED),n_estimators=50,learning_rate=.5,random_state=SEED))]:
        prep,_,_=make_preprocessor(Xtr)
        pipe=Pipeline([('prep',prep),('model',est)])
        t=time.perf_counter(); pipe.fit(Xtr,yrtr); train=time.perf_counter()-t
        t=time.perf_counter(); pred=np.maximum(0,np.expm1(pipe.predict(Xte))); infer=time.perf_counter()-t
        results.append({'Model':label,'MAE':mean_absolute_error(ytrue,pred),'MSE':mean_squared_error(ytrue,pred),'RMSE':mean_squared_error(ytrue,pred)**.5,'R2':r2_score(ytrue,pred),'Training_sec':train,'Inference_sec':infer})
        fitted[label]=pipe
    pd.DataFrame(results).to_csv(RES/'regression_comparison.csv',index=False)
    cls=[]; clfitted={}
    for label,est in [('Logistic Regression',LogisticRegression(max_iter=1200,random_state=SEED)),('Decision Tree',DecisionTreeClassifier(max_depth=15,min_samples_split=10,min_samples_leaf=5,random_state=SEED)),('AdaBoost',AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3,min_samples_leaf=10,random_state=SEED),n_estimators=50,learning_rate=.5,random_state=SEED))]:
        prep,_,_=make_preprocessor(Xtr)
        pipe=Pipeline([('prep',prep),('model',est)])
        t=time.perf_counter(); pipe.fit(Xtr,yctr); train=time.perf_counter()-t
        t=time.perf_counter(); pred=pipe.predict(Xte); infer=time.perf_counter()-t
        pr,re,f1,_=precision_recall_fscore_support(ycte,pred,average='macro',zero_division=0)
        cls.append({'Model':label,'Accuracy':accuracy_score(ycte,pred),'Precision_macro':pr,'Recall_macro':re,'F1_macro':f1,'Training_sec':train,'Inference_sec':infer})
        clfitted[label]=pipe
    pd.DataFrame(cls).to_csv(RES/'classification_comparison.csv',index=False)
    # E01: mean vs median numeric imputation; most-frequent categorical strategy fixed.
    e01=[]
    for strategy in ['mean','median']:
        prep,_,_=make_preprocessor(Xtr,numeric_strategy=strategy)
        p=Pipeline([('prep',prep),('model',DecisionTreeClassifier(max_depth=15,min_samples_leaf=5,random_state=SEED))]); p.fit(Xtr,yctr); pr=p.predict(Xte)
        e01.append({'Numeric_imputation':strategy,'Accuracy':accuracy_score(ycte,pr),'Macro_F1':f1_score(ycte,pr,average='macro')})
    pd.DataFrame(e01).to_csv(RES/'E01_missing_values.csv',index=False)
    # E02: retain valid extremes vs winsorize numeric predictor tails (fit bounds on training only).
    # Robust quantile clipping is applied only to numeric predictors; target prices remain unchanged.
    e02=[]
    for clip in [False,True]:
        Xt=Xtr.copy(); Xv=Xte.copy()
        if clip:
            ncols=Xtr.select_dtypes(include='number').columns
            lo=Xtr[ncols].quantile(.01); hi=Xtr[ncols].quantile(.99)
            Xt[ncols]=Xt[ncols].clip(lo,hi,axis=1); Xv[ncols]=Xv[ncols].clip(lo,hi,axis=1)
        prep,_,_=make_preprocessor(Xt)
        p=Pipeline([('prep',prep),('model',DecisionTreeRegressor(max_depth=15,min_samples_leaf=5,random_state=SEED))]); p.fit(Xt,yrtr); pr=np.maximum(0,np.expm1(p.predict(Xv)))
        e02.append({'Outlier_treatment':'1%-99% predictor clipping' if clip else 'Retain valid extremes','MAE':mean_absolute_error(ytrue,pr),'RMSE':mean_squared_error(ytrue,pr)**.5,'R2':r2_score(ytrue,pr)})
    pd.DataFrame(e02).to_csv(RES/'E02_outliers.csv',index=False)
    # E03 scaling comparison
    e03=[]
    for sc in ['none','standard','minmax']:
        prep,_,_=make_preprocessor(Xtr,scaler=sc); p=Pipeline([('prep',prep),('model',LogisticRegression(max_iter=1200,random_state=SEED))]); p.fit(Xtr,yctr); pr=p.predict(Xte)
        e03.append({'Scaling':sc,'Accuracy':accuracy_score(ycte,pr),'Macro_F1':f1_score(ycte,pr,average='macro')})
    pd.DataFrame(e03).to_csv(RES/'E03_scaling.csv',index=False)
    # E04 original features vs selected features + engineered age proxy
    e04=[]
    for mode in ['original','selected_engineered']:
        A=Xtr.copy(); B=Xte.copy()
        if mode=='selected_engineered':
            for frame in [A,B]:
                frame['vehicle_age']=2016-frame['yearOfRegistration']
            keep=[c for c in ['vehicleType','vehicle_age','gearbox','powerPS','odometer','fuelType','brand','notRepairedDamage','model'] if c in A]
            A=A[keep]; B=B[keep]
        prep,_,_=make_preprocessor(A); p=Pipeline([('prep',prep),('model',DecisionTreeClassifier(max_depth=15,min_samples_leaf=5,random_state=SEED))]); p.fit(A,yctr); pr=p.predict(B)
        e04.append({'Feature_set':mode,'Accuracy':accuracy_score(ycte,pr),'Macro_F1':f1_score(ycte,pr,average='macro')})
    pd.DataFrame(e04).to_csv(RES/'E04_features.csv',index=False)
    # E05 PCA vs no PCA using bounded sample to avoid memory blow-up
    n=min(1000,len(Xtr)); A=Xtr.iloc[:n]; yy=yctr.iloc[:n]
    e05=[]
    for usepca in [False,True]:
        prep,_,_=make_preprocessor(A)
        steps=[('prep',prep)]
        if usepca: steps.extend([('to_dense', __import__('sklearn').preprocessing.FunctionTransformer(lambda z: z.toarray() if sparse.issparse(z) else z)), ('pca',PCA(n_components=.95,svd_solver='full',random_state=SEED))])
        steps.append(('model',LogisticRegression(max_iter=1000,random_state=SEED)))
        p=Pipeline(steps); t=time.perf_counter(); p.fit(A,yy); elapsed=time.perf_counter()-t
        e05.append({'Method':'PCA 95%' if usepca else 'No PCA','Training_sec':elapsed,'Components':int(p.named_steps['pca'].n_components_) if usepca else np.nan})
    pd.DataFrame(e05).to_csv(RES/'E05_pca.csv',index=False)
    # E06 modest tuning on development data
    prep,_,_=make_preprocessor(Xtr)
    gs=GridSearchCV(Pipeline([('prep',prep),('model',DecisionTreeClassifier(random_state=SEED))]),{'model__max_depth':[10,15],'model__min_samples_leaf':[5,10]},scoring='f1_macro',cv=3,n_jobs=2)
    t=time.perf_counter(); gs.fit(Xtr,yctr); tune_time=time.perf_counter()-t
    tunep=gs.best_estimator_; tpred=tunep.predict(Xte)
    pd.DataFrame([{'Best_params':str(gs.best_params_),'CV_macro_F1':gs.best_score_,'Test_accuracy':accuracy_score(ycte,tpred),'Test_macro_F1':f1_score(ycte,tpred,average='macro'),'Search_sec':tune_time}]).to_csv(RES/'E06_tuning.csv',index=False)
    # E07 same test split comparison
    pd.DataFrame([r for r in cls if r['Model'] in ['Decision Tree','AdaBoost']]).to_csv(RES/'E07_tree_vs_adaboost.csv',index=False)
    # 5-fold CV for representative tree models
    prep,_,_=make_preprocessor(Xtr)
    cvp=Pipeline([('prep',prep),('model',DecisionTreeClassifier(max_depth=15,min_samples_leaf=5,random_state=SEED))])
    cv=cross_validate(cvp,Xtr,yctr,cv=StratifiedKFold(5,shuffle=True,random_state=SEED),scoring=['accuracy','f1_macro'],n_jobs=2)
    pd.DataFrame([{'CV_accuracy_mean':cv['test_accuracy'].mean(),'CV_accuracy_std':cv['test_accuracy'].std(),'CV_macro_F1_mean':cv['test_f1_macro'].mean(),'CV_macro_F1_std':cv['test_f1_macro'].std()}]).to_csv(RES/'classification_5fold_cv.csv',index=False)
    # Clustering: same sparse encoded representation and reproducible sample
    clusterX=d.drop(columns=[c for c in excluded if c in d.columns]+['price'],errors='ignore')
    cp,_,_=make_preprocessor(clusterX)
    Z=cp.fit_transform(clusterX); rng=np.random.default_rng(SEED); idx=rng.choice(Z.shape[0],min(2500,Z.shape[0]),replace=False); Zs=Z[idx]
    # k sweep
    elbow=[]
    for k in range(2,9):
        km=KMeans(n_clusters=k,init='k-means++',n_init=10,random_state=SEED); lab=km.fit_predict(Zs)
        elbow.append({'k':k,'inertia':km.inertia_,'silhouette':silhouette_score(Zs,lab,sample_size=min(2500,len(lab)),random_state=SEED)})
    pd.DataFrame(elbow).to_csv(RES/'clustering_k_sweep.csv',index=False)
    initres=[]
    for init in ['random','k-means++']:
        vals=[]
        for seed in [11,22,33,44,55]:
            km=KMeans(n_clusters=2,init=init,n_init=1,random_state=seed); t=time.perf_counter(); lab=km.fit_predict(Zs); elapsed=time.perf_counter()-t
            vals.append((km.inertia_,silhouette_score(Zs,lab,sample_size=1200,random_state=SEED),elapsed))
        initres.append({'Initialization':init,'Inertia_mean':np.mean([v[0] for v in vals]),'Silhouette_mean':np.mean([v[1] for v in vals]),'Time_mean_sec':np.mean([v[2] for v in vals])})
    pd.DataFrame(initres).to_csv(RES/'E08_kmeans_initialization.csv',index=False)
    # E09 sample 1500 rows; same representation
    Zh=Zs[:800]; comp=[]
    for name,model in [('K-Means++',KMeans(n_clusters=2,init='k-means++',n_init=10,random_state=SEED)),('Hierarchical',AgglomerativeClustering(n_clusters=2,linkage='ward'))]:
        dense=Zh.toarray() if sparse.issparse(Zh) else Zh
        t=time.perf_counter(); labels=model.fit_predict(dense); elapsed=time.perf_counter()-t
        comp.append({'Algorithm':name,'Silhouette':silhouette_score(dense,labels),'Davies_Bouldin':davies_bouldin_score(dense,labels),'Calinski_Harabasz':calinski_harabasz_score(dense,labels),'Time_sec':elapsed})
    pd.DataFrame(comp).to_csv(RES/'E09_clustering_comparison.csv',index=False)
    # Save deployable models; classification uses tuned tree, regression uses best MAE baseline.
    bestreg=min(results,key=lambda z:z['MAE'])['Model']; joblib.dump(fitted[bestreg],ART/'regression_pipeline.joblib'); joblib.dump(tunep,ART/'classification_pipeline.joblib'); joblib.dump(cp,ART/'clustering_preprocessor.joblib')
    # Fit KMeans on full transformed sample for app cluster assignment
    km=KMeans(n_clusters=2,init='k-means++',n_init=10,random_state=SEED).fit(Zs); joblib.dump(km,ART/'kmeans_model.joblib')
    meta={'rows_raw':50000,'rows_modelled':len(valid),'features':X.columns.tolist(),'regression_target':'price (log1p transformed during fit)','classification_target':'tertiles of asking price (Low/Medium/High); price excluded from inputs','best_regression':bestreg,'best_classification':'Tuned Decision Tree','random_state':SEED,'cluster_sample_size':len(idx)}
    (ART/'model_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('PIPELINE FINISHED')
    print('Regression:\n',pd.DataFrame(results).to_string(index=False))
    print('Classification:\n',pd.DataFrame(cls).to_string(index=False))
    print('Saved results to',RES,'and models to',ART)
if __name__=='__main__': main()
