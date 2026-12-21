from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.preprocessing import label_binarize
from sklearn.tree import plot_tree
ROOT=Path(__file__).resolve().parents[1]; RES=ROOT/'results'; ART=ROOT/'artifacts'; IMG=ROOT/'docs/figures'; IMG.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(ROOT/'data/processed/autos_cleaned.csv')
d=d[d.price.notna() & (d.price<=5_000_000)].copy(); d=d.sample(n=min(15000,len(d)),random_state=42)
excluded=['price','name','dateCrawled','dateCreated','lastSeen','postalCode','seller','offerType','nrOfPictures']
X=d.drop(columns=[c for c in excluded if c in d]); y=np.log1p(d.price); yc=pd.qcut(d.price,3,labels=['Low','Medium','High'])
Xtr,Xte,yrtr,yrte,yctr,ycte=train_test_split(X,y,yc,test_size=.2,random_state=42,stratify=yc)
reg=joblib.load(ART/'regression_pipeline.joblib'); clf=joblib.load(ART/'classification_pipeline.joblib')
ytrue=np.expm1(yrte); pred=np.maximum(0,np.expm1(reg.predict(Xte)))
fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(ytrue,pred,s=10,alpha=.35); lim=max(np.quantile(ytrue,.98),np.quantile(pred,.98)); ax.plot([0,lim],[0,lim],linestyle='--'); ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='Actual asking price',ylabel='Predicted asking price',title='Regression: predicted vs actual (98th percentile view)'); fig.tight_layout(); fig.savefig(IMG/'regression_actual_vs_predicted.png',dpi=160); plt.close(fig)
res=ytrue-pred
fig,ax=plt.subplots(figsize=(6,4)); ax.scatter(pred,res,s=10,alpha=.35); ax.axhline(0,linestyle='--'); ax.set(xlabel='Predicted asking price',ylabel='Residual (actual - predicted)',title='Regression residual plot'); fig.tight_layout(); fig.savefig(IMG/'regression_residuals.png',dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay.from_predictions(ycte,clf.predict(Xte),display_labels=clf.classes_,ax=ax,cmap='Blues'); ax.set_title('Classification confusion matrix'); fig.tight_layout(); fig.savefig(IMG/'classification_confusion_matrix.png',dpi=160); plt.close(fig)
# multiclass one-vs-rest ROC
proba=clf.predict_proba(Xte); classes=list(clf.classes_); ybin=label_binarize(ycte,classes=classes)
fig,ax=plt.subplots(figsize=(6,5))
for i,c in enumerate(classes): RocCurveDisplay.from_predictions(ybin[:,i],proba[:,i],name=str(c),ax=ax)
ax.set_title('Multiclass ROC (one-vs-rest)'); fig.tight_layout(); fig.savefig(IMG/'classification_roc.png',dpi=160); plt.close(fig)
# top feature importance from final classifier pipeline
model=clf.named_steps['model']; prep=clf.named_steps['prep']
if hasattr(model,'feature_importances_'):
    names=prep.get_feature_names_out(); imp=pd.Series(model.feature_importances_,index=names).sort_values(ascending=False).head(15).sort_values()
    fig,ax=plt.subplots(figsize=(7,5)); imp.plot.barh(ax=ax); ax.set_title('Top decision-tree feature importances'); ax.set_xlabel('Importance'); fig.tight_layout(); fig.savefig(IMG/'classification_feature_importance.png',dpi=160); plt.close(fig)
print('Figures saved:',len(list(IMG.glob('*.png'))))
