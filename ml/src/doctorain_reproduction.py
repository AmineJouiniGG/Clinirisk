"""DoctorAin -- reproduction dans la structure originale des tableaux de Mahajan et al. (2024).

ATTENTION: Le papier ne publie pas tous les splits, grilles et composants des ensembles;
ce script documente explicitement les hypotheses et les modeles proxy.
Ce programme NE selectionne JAMAIS une seed ni des features selon l'ecart a l'article.

Depuis la racine du projet :
    python src/reproduction_v3.py --audit-only
    python src/reproduction_v3.py --models "Decision Tree,Random Forest"
    python src/reproduction_v3.py --models all
    python src/reproduction_v3.py --protocol group_safe --models "Random Forest,CatBoost"
"""
from __future__ import annotations
import argparse
import json
import platform
import sys
import time
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn import __version__ as sklearn_version
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, StratifiedGroupKFold,
    GroupShuffleSplit, GridSearchCV,
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_curve, auc, confusion_matrix,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, BaggingClassifier,
    AdaBoostClassifier, GradientBoostingClassifier, StackingClassifier,
)
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'reproduction'
SEED = 42
CONFIG = {
    'D8': {'target':'class','numeric':['Age'], 'paper_n':520},
    'D9': {'target':'Outcome','numeric':['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','Pedigree','Age'],'paper_n':768},
    'D10': {'target':'Diabetic','numeric':['BMI','Pregancies','Sleep','SoundSleep'],'paper_n':952},
    'D11': {'target':'class','numeric':[str(i) for i in range(19)],'paper_n':1151},
}
PAPER = {
    'D8': [96,96,96,96,96,94,87,93,99,97,98,97,98,97,99],
    'D9': [73,73,76,76,76,73,74,77,75,72,72,78,71,80,72],
    'D10':[85,85,85,85,85,85,80,85,85,85,85,85,97,85,85],
    'D11':[69,69,72,72,72,71,66,68,69,72,69,70,72,67,72],
}
MODEL_NAMES = [
 'Classical Bagging','Decision Tree','Dagging','Random Forest','Extra Trees',
 'Random Subspace','Classical Boosting','AdaBoost','CatBoost','XGBoost',
 'LightGBM','LogitBoost','Classical Stacking','Two-Level Stacking','Multi-Level Stacking',
]
PAPER_ACC = {d:dict(zip(MODEL_NAMES,scores)) for d,scores in PAPER.items()}
D9_ZERO_COLS = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']

class CatBoostAdapter(ClassifierMixin, BaseEstimator):
    """CatBoost classifier wrapped for compatibility with scikit-learn 1.8+ tags."""
    def __init__(self, iterations=100, depth=5, learning_rate=0.1, random_seed=42):
        self.iterations=iterations
        self.depth=depth
        self.learning_rate=learning_rate
        self.random_seed=random_seed
    def fit(self, X, y):
        from catboost import CatBoostClassifier
        self.classes_=np.unique(y)
        self.estimator_=CatBoostClassifier(
            iterations=self.iterations,depth=self.depth,
            learning_rate=self.learning_rate,random_seed=self.random_seed,
            verbose=False,thread_count=1,allow_writing_files=False,
        )
        self.estimator_.fit(np.asarray(X),np.asarray(y))
        return self
    def predict_proba(self, X):
        return np.asarray(self.estimator_.predict_proba(np.asarray(X)))
    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X),axis=1)]

class DaggingProxy(ClassifierMixin, BaseEstimator):
    """Disjoint, stratified subsets + probability averaging; NOT verified paper implementation."""
    def __init__(self,n_estimators=5,max_depth=3,random_state=42):
        self.n_estimators=n_estimators
        self.max_depth=max_depth
        self.random_state=random_state
    def fit(self,X,y):
        X=np.asarray(X);y=np.asarray(y)
        self.classes_=np.unique(y)
        skf=StratifiedKFold(n_splits=self.n_estimators,shuffle=True,random_state=self.random_state)
        self.estimators_=[]
        for i,(_,idx) in enumerate(skf.split(X,y)):
            m=DecisionTreeClassifier(max_depth=self.max_depth,random_state=self.random_state+i)
            m.fit(X[idx],y[idx]);self.estimators_.append(m)
        return self
    def predict_proba(self,X):
        X=np.asarray(X)
        return np.mean([m.predict_proba(X) for m in self.estimators_],axis=0)
    def predict(self,X):
        return self.classes_[np.argmax(self.predict_proba(X),axis=1)]

class LogitBoostProxy(ClassifierMixin, BaseEstimator):
    """Simplified weighted additive logistic trees; NOT a certified implementation of authors' LogitBoost."""
    def __init__(self,n_estimators=40,learning_rate=0.1,max_depth=1,min_samples_leaf=10,random_state=42):
        self.n_estimators=n_estimators;self.learning_rate=learning_rate
        self.max_depth=max_depth;self.min_samples_leaf=min_samples_leaf
        self.random_state=random_state
    def fit(self,X,y):
        X=np.asarray(X,dtype=float);y=np.asarray(y)
        self.classes_=np.unique(y)
        if len(self.classes_)!=2:raise ValueError('Requires binary target')
        label=(y==self.classes_[1]).astype(float)
        prior=float(np.clip(label.mean(),1e-4,1-1e-4))
        self.intercept_=np.log(prior/(1-prior))
        score=np.full(len(y),self.intercept_,dtype=float);self.learners_=[]
        for j in range(self.n_estimators):
            p=np.clip(expit(score),1e-4,1-1e-4)
            w=np.maximum(p*(1-p),1e-4)
            z=np.clip((label-p)/w,-4,4)
            tree=DecisionTreeRegressor(max_depth=self.max_depth,min_samples_leaf=self.min_samples_leaf,random_state=self.random_state+j)
            tree.fit(X,z,sample_weight=w);score+=self.learning_rate*tree.predict(X);self.learners_.append(tree)
        return self
    def predict_proba(self,X):
        X=np.asarray(X,dtype=float);s=np.full(len(X),self.intercept_,dtype=float)
        for t in self.learners_:s+=self.learning_rate*t.predict(X)
        p=expit(s);return np.column_stack([1-p,p])
    def predict(self,X):return self.classes_[np.argmax(self.predict_proba(X),axis=1)]


def load_data(dataset: str, d9_zeros: str):
    cfg=CONFIG[dataset]
    df=pd.read_csv(ROOT/'data'/f'{dataset}_clean.csv')
    y_raw=df[cfg['target']]
    if dataset in ('D8','D10'):
        cleaned=y_raw.astype('string').str.strip().str.lower()
        allowed={'positive','negative'} if dataset=='D8' else {'yes','no'}
        if not cleaned.dropna().isin(allowed).all():
            raise ValueError(f'{dataset}: labels inconnus: {sorted(cleaned.dropna().unique())}')
        y=cleaned.eq('positive' if dataset=='D8' else 'yes').astype(int)
    else:
        y=pd.to_numeric(y_raw,errors='raise').astype(int)
        if not y.isin([0,1]).all():raise ValueError(f'{dataset}: target non binaire')
    X=df.drop(columns=[cfg['target']]).copy()
    num=cfg['numeric'];cat=[c for c in X if c not in num]
    missing_num=set(num)-set(X.columns)
    if missing_num:raise ValueError(f'Features manquantes: {missing_num}')
    for c in num:X[c]=pd.to_numeric(X[c],errors='coerce')
    for c in cat:
        X[c]=X[c].astype('string').str.strip().str.lower().replace('',pd.NA)
        X[c]=X[c].astype(object).where(X[c].notna(),np.nan)
    if dataset=='D9' and d9_zeros=='missing':
        for c in D9_ZERO_COLS:X[c]=X[c].replace(0,np.nan)
    # group keys are derived ONLY from X; never include the target in a group id.
    groups=pd.util.hash_pandas_object(X,index=False).to_numpy().astype('uint64')
    # Target conflicts: two classes for identical features.
    conflicts=int((pd.DataFrame({'g':groups,'y':y}).groupby('g')['y'].nunique()>1).sum())
    report={
      'Dataset':dataset,'N_rows':len(X),'N_features':X.shape[1],
      'N_positive':int(y.sum()),'N_negative':int((y==0).sum()),
      'N_unique_feature_profiles':len(np.unique(groups)),
      'N_duplicate_feature_rows':len(X)-len(np.unique(groups)),
      'N_feature_groups_with_conflicting_targets':conflicts,
      'Article_N':cfg['paper_n'],
      'N_missing_features_after_explicit_normalization':int(X.isna().sum().sum()),
    }
    return X,y.to_numpy(),groups,num,cat,report


def make_preprocessor(num,cat):
    transformations=[]
    if num:
        transformations.append(('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num))
    if cat:
        transformations.append(('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat))
    return ColumnTransformer(transformers=transformations,remainder='drop')


def choose_model(name):
    # Two deliberately modest hyperparameter values per variant; selection based on TRAIN CV only.
    # Base learners are proxies where full paper details are unavailable.
    tree=lambda n=24:RandomForestClassifier(n_estimators=n,max_depth=7,n_jobs=1,random_state=SEED)
    et=lambda n=24:ExtraTreesClassifier(n_estimators=n,max_depth=7,n_jobs=1,random_state=SEED)
    inner=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    if name=='Classical Bagging':
        model=BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED),n_estimators=50,random_state=SEED,n_jobs=1)
        params={'model__estimator__max_depth':[5,None]}
    elif name=='Decision Tree':
        model=DecisionTreeClassifier(random_state=SEED);params={'model__max_depth':[5,None]}
    elif name=='Dagging':
        model=DaggingProxy(n_estimators=5,random_state=SEED);params={'model__max_depth':[3,None]}
    elif name=='Random Forest':
        model=RandomForestClassifier(n_estimators=100,n_jobs=1,random_state=SEED)
        params={'model__max_depth':[5,None]}
    elif name=='Extra Trees':
        model=ExtraTreesClassifier(n_estimators=100,n_jobs=1,random_state=SEED)
        params={'model__max_depth':[5,None]}
    elif name=='Random Subspace':
        model=BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED),n_estimators=50,max_features=0.6,bootstrap=False,bootstrap_features=True,random_state=SEED,n_jobs=1)
        params={'model__estimator__max_depth':[5,None]}
    elif name=='Classical Boosting':
        model=GradientBoostingClassifier(n_estimators=80,random_state=SEED)
        params={'model__max_depth':[1,3]}
    elif name=='AdaBoost':
        model=AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1,random_state=SEED),n_estimators=80,random_state=SEED)
        params={'model__learning_rate':[0.1,1.0]}
    elif name=='CatBoost':
        try:from catboost import CatBoostClassifier
        except ImportError:raise RuntimeError('pip install catboost')
        model=CatBoostAdapter(iterations=100,depth=5,learning_rate=0.1,random_seed=SEED)
        params={'model__depth':[4,6]}
    elif name=='XGBoost':
        try:from xgboost import XGBClassifier
        except ImportError:raise RuntimeError('pip install xgboost')
        model=XGBClassifier(n_estimators=100,max_depth=3,learning_rate=0.1,random_state=SEED,n_jobs=1,eval_metric='logloss',tree_method='hist')
        params={'model__max_depth':[2,4]}
    elif name=='LightGBM':
        try:from lightgbm import LGBMClassifier
        except ImportError:raise RuntimeError('pip install lightgbm')
        model=LGBMClassifier(n_estimators=100,learning_rate=0.1,max_depth=-1,num_leaves=15,random_state=SEED,n_jobs=1,verbosity=-1)
        params={'model__num_leaves':[7,15]}
    elif name=='LogitBoost':
        model=LogitBoostProxy(n_estimators=40,random_state=SEED)
        params={'model__learning_rate':[0.05,0.1]}
    elif name=='Classical Stacking':
        model=StackingClassifier(estimators=[('rf',tree()),('extra',et())],final_estimator=LogisticRegression(max_iter=1000,random_state=SEED),cv=inner,stack_method='predict_proba',n_jobs=1)
        params={'model__final_estimator__C':[0.1,1.0]}
    elif name=='Two-Level Stacking':
        model=StackingClassifier(estimators=[('rf',tree()),('extra',et()),('gb',GradientBoostingClassifier(n_estimators=30,max_depth=2,random_state=SEED))],final_estimator=LogisticRegression(max_iter=1000,random_state=SEED),cv=inner,stack_method='predict_proba',n_jobs=1)
        params={'model__final_estimator__C':[0.1,1.0]}
    elif name=='Multi-Level Stacking':
        # Reduced nested model for tractable end-to-end 5-fold experiment.
        small_inner=StratifiedKFold(n_splits=2,shuffle=True,random_state=SEED)
        level1=StackingClassifier(estimators=[('rf',tree(8)),('extra',et(8))],final_estimator=LogisticRegression(max_iter=300,random_state=SEED),cv=small_inner,stack_method='predict_proba',n_jobs=1)
        model=StackingClassifier(estimators=[('level1',level1),('gb',GradientBoostingClassifier(n_estimators=12,max_depth=2,random_state=SEED))],final_estimator=LogisticRegression(max_iter=300,random_state=SEED),cv=small_inner,stack_method='predict_proba',n_jobs=1)
        params={'model__final_estimator__C':[0.1,1.0]}
    else:raise ValueError('Unknown model: '+name)
    return model, params


def get_split(X,y,groups,protocol):
    if protocol=='paper_like':
        tr,te=train_test_split(np.arange(len(y)),test_size=0.2,random_state=SEED,stratify=y)
        splitter=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    elif protocol=='group_safe':
        sp=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED)
        tr,te=next(sp.split(X,y,groups))
        splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    else:raise ValueError(protocol)
    return tr,te,splitter


def measure(y,pred,proba):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    precision_curve, recall_curve, _=precision_recall_curve(y,proba)
    return {
      'Accuracy':float(accuracy_score(y,pred)*100),
      'Precision':float(precision_score(y,pred,zero_division=0)*100),
      'Recall':float(recall_score(y,pred,zero_division=0)*100),
      'F1':float(f1_score(y,pred,zero_division=0)*100),
      'ROC_AUC':float(roc_auc_score(y,proba)*100) if len(np.unique(y))==2 else np.nan,
      'AUPRC_trapezoid':float(auc(recall_curve,precision_curve)*100),
      'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp),
    }




# Mappage vers les mêmes fichiers CSV de l'ancien projet (structure conservée).
MODEL_RESULT_FILES = {
 'Decision Tree':'decision_tree_results.csv',
 'Random Forest':'random_forest_results.csv',
 'Classical Bagging':'classical_bagging_results.csv',
 'Extra Trees':'extra_trees_results.csv',
 'Random Subspace':'random_subspace_results.csv',
 'Dagging':'dagging_results.csv',
 'AdaBoost':'adaboost_results.csv',
 'XGBoost':'xgboost_results.csv',
 'LightGBM':'lightgbm_results.csv',
 'CatBoost':'catboost_results.csv',
 'Classical Stacking':'classical_stacking_results.csv',
 'Two-Level Stacking':'two_level_stacking_results.csv',
 'Multi-Level Stacking':'multi_level_stacking_results.csv',
 'Classical Boosting':'classical_boosting_results.csv',
 'LogitBoost':'logitboost_results.csv',
}

def export_original_style(rows):
    """Créer les résultats comme le projet initial (un CSV par modèle).
    SEULE comparaison dans ces fichiers : article vs nouvelle reproduction.
    """
    from pathlib import Path
    ok = pd.DataFrame([r for r in rows if r.get('Status')=='OK'])
    if ok.empty:
        return
    for model_name,filename in MODEL_RESULT_FILES.items():
        sub = ok[ok.Model==model_name].copy()
        if len(sub)==0:continue
        out = pd.DataFrame({
            'Dataset':sub['Dataset'].values,
            'Model':model_name,
            'CV_Accuracy':sub['CV_Accuracy'].values/100,
            'Accuracy':sub['Accuracy'].values/100,
            'Precision':sub['Precision'].values/100,
            'Recall':sub['Recall'].values/100,
            'F1':sub['F1'].values/100,
            'AUC':sub['ROC_AUC'].values/100,
            'AUPRC':sub['AUPRC_trapezoid'].values/100,
            'Best_Params':sub['Best_Params'].values,
            'Article_Accuracy':sub['Paper_Accuracy'].values/100,
            'Ecart_points':sub['Signed_Delta_Points'].values,
        })
        out.to_csv(ROOT/'results'/filename,index=False)
    c=ok[['Dataset','Model','Paper_Accuracy','Accuracy','Signed_Delta_Points',
          'CV_Accuracy','Precision','Recall','F1','ROC_AUC','AUPRC_trapezoid',
          'Best_Params','N_train','N_test','Test_rows_with_features_also_in_train']].copy()
    c.columns=['Dataset','Algorithme','Chercheurs_Accuracy_%','Notre_reproduction_Accuracy_%',
       'Ecart_points','Accuracy_CV_%','Precision_%','Recall_%','F1_%','ROC_AUC_%',
       'AUPRC_%','Meilleurs_hyperparametres','N_train','N_test','Test_profiles_overlap']
    c.to_csv(ROOT/'results'/'comparaison_chercheurs_reproduction.csv',index=False)


def main(argv=None):
    import warnings
    warnings.filterwarnings('ignore',message='X does not have valid feature names, but LGBMClassifier.*')
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--force',action='store_true',help='recalculer les lignes deja enregistrees')
    parser.add_argument('--datasets',default='all',help='ex: D8,D9,D10,D11')
    parser.add_argument('--models',default='Decision Tree,Random Forest',help='all, ou liste separee par virgules')
    parser.add_argument('--protocol',default='paper_like',choices=['paper_like','group_safe'])
    parser.add_argument('--d9-zeros',default='missing',choices=['missing','keep'])
    args=parser.parse_args(argv)
    ds=list(CONFIG) if args.datasets.lower()=='all' else [s.strip().upper() for s in args.datasets.split(',')]
    mnames=MODEL_NAMES if args.models.lower()=='all' else [s.strip() for s in args.models.split(',')]
    for d in ds:
        if d not in CONFIG:parser.error(f'Unknown dataset {d}')
    for m in mnames:
        if m not in MODEL_NAMES:parser.error(f'Unknown model {m}, available: {MODEL_NAMES}')
    OUT.mkdir(parents=True,exist_ok=True)
    raw=[];summary=[];rows=[]
    suffix='' if args.d9_zeros=='missing' else '_d9zeros-keep'
    result_file=OUT/f'results_{args.protocol}{suffix}.csv'
    if result_file.exists():
        old=pd.read_csv(result_file)
        rows=old.to_dict('records')
        print(f'Reprise des resultats existants: {len(rows)} lignes',flush=True)
    for d in ds:
        X,y,groups,numeric,categorical,rep=load_data(d,args.d9_zeros)
        raw.append(rep)
        if args.audit_only:
            print(f'AUDIT {d}: {rep}',flush=True)
            continue
        tr,te,cv=get_split(X,y,groups,args.protocol)
        overlaps=int(np.isin(groups[te],groups[tr]).sum())
        if args.protocol=='group_safe': assert overlaps==0,'Group split failed'
        share={
          'Dataset':d,'Protocol':args.protocol,'N_train':len(tr),'N_test':len(te),
          'Train_positive_rate':round(float(y[tr].mean()),6),
          'Test_positive_rate':round(float(y[te].mean()),6),
          'Test_rows_with_features_also_in_train':overlaps,
        }
        summary.append(share)
        print(f'\n===== {d} ===== {share}',flush=True)
        for modelname in mnames:
            found=any(r.get('Dataset')==d and r.get('Model')==modelname and r.get('Status')=='OK' for r in rows)
            if found and not args.force:
                print(f'{modelname:22s} deja calcule; on conserve le resultat.',flush=True)
                continue
            rows=[r for r in rows if not (r.get('Dataset')==d and r.get('Model')==modelname)]
            t0=time.monotonic()
            try:
                estimator,grid=choose_model(modelname)
                pipe=Pipeline([('preprocess',make_preprocessor(numeric,categorical)),('model',estimator)])
                search=GridSearchCV(pipe,grid,cv=cv,n_jobs=1,scoring='accuracy',refit=True,error_score='raise')
                fitkw={'groups':groups[tr]} if args.protocol=='group_safe' else {}
                search.fit(X.iloc[tr],y[tr],**fitkw)
                predicted=search.predict(X.iloc[te]);probabilities=search.predict_proba(X.iloc[te])[:,1]
                metrics=measure(y[te],predicted,probabilities)
                article=PAPER_ACC[d][modelname]
                row={'Dataset':d,'Model':modelname,'Protocol':args.protocol,'Status':'OK',
                     'Paper_Accuracy':article,'CV_Accuracy':float(search.best_score_*100),
                     **metrics,'Signed_Delta_Points':round(metrics['Accuracy']-article,4),
                     'Abs_Delta_Points':round(abs(metrics['Accuracy']-article),4),
                     'N_train':len(tr),'N_test':len(te),'Test_rows_with_features_also_in_train':overlaps,
                     'Best_Params':str(search.best_params_),
                     'Runtime_sec':round(time.monotonic()-t0,1),'Error':''}
                print(f"{modelname:22s} paper={article:5.1f}% ours={metrics['Accuracy']:6.2f}% delta={row['Signed_Delta_Points']:+6.2f} pt; CV={row['CV_Accuracy']:.2f}%",flush=True)
            except Exception as ex:
                row={'Dataset':d,'Model':modelname,'Protocol':args.protocol,'Status':'ERROR',
                     'Paper_Accuracy':PAPER_ACC[d][modelname], 'Error':str(ex),
                     'Runtime_sec':round(time.monotonic()-t0,1)}
                print(f'ERROR {d} {modelname}: {ex}',file=sys.stderr,flush=True)
            rows.append(row)
            pd.DataFrame(rows).to_csv(result_file,index=False)
            if args.protocol=="paper_like" and args.d9_zeros=="missing": export_original_style(rows)
        pd.DataFrame(summary).to_csv(OUT/f'split_audit_{args.protocol}.csv',index=False)
    pd.DataFrame(raw).to_csv(OUT/'dataset_audit.csv',index=False)
    metadata={
      'UTC':datetime.now(timezone.utc).isoformat(),'Python':platform.python_version(),
      'scikit_learn':sklearn_version,'pandas':pd.__version__,'protocol':args.protocol,
      'd9_zeros':args.d9_zeros,'seed':SEED,'selection_metric':'CV Accuracy',
      'models':mnames,'datasets':ds,'project_structure':'DoctorAin_Diabetes originals (00..21 + shared module)',
      'caution':'The paper leaves parameters and architectural details unspecified. Results are approximate reproduction, not exact replication. All hyperparameters chosen by training CV, never by paper score.',
    }
    (OUT/f'run_metadata_{args.protocol}.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf8')
    if args.protocol=='paper_like' and args.d9_zeros=='missing': export_original_style(rows)
    print('\nTermine. Resultats dans :',OUT,flush=True)

if __name__=='__main__':main()
