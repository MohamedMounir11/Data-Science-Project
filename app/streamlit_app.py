from pathlib import Path
import sys, json, io
import numpy as np, pandas as pd, streamlit as st, joblib
ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts'; RES=ROOT/'results'
@st.cache_resource
def load_assets():
    return (joblib.load(ART/'regression_pipeline.joblib'),joblib.load(ART/'classification_pipeline.joblib'),joblib.load(ART/'clustering_preprocessor.joblib'),joblib.load(ART/'kmeans_model.joblib'),json.loads((ART/'model_metadata.json').read_text()))
reg,clf,cluster_prep,kmeans,meta=load_assets()
FEATURES=meta['features']
st.set_page_config(page_title='Used Cars ML System',page_icon='🚗',layout='wide')
st.title('🚗 Used Cars — End-to-End Machine Learning System')
st.caption('Benha University | Regression • Classification • Clustering')
with st.sidebar:
    st.header('Project')
    st.write('Predict used-car asking prices, classify price segments, and explore vehicle groups.')
    st.write(f"Model development sample: {meta['rows_modelled']:,} records")
    st.write('Dataset: eBay Germany used-car listings (50,000 original rows).')
tabs=st.tabs(['Overview & Results','Single Prediction','Batch CSV Prediction','Dataset Analysis'])
with tabs[0]:
    st.subheader('Model comparison')
    a,b=st.columns(2)
    with a:
        st.markdown('**Regression**'); st.dataframe(pd.read_csv(RES/'regression_comparison.csv'),use_container_width=True)
    with b:
        st.markdown('**Classification**'); st.dataframe(pd.read_csv(RES/'classification_comparison.csv'),use_container_width=True)
    st.markdown('**Clustering experiments**')
    st.dataframe(pd.read_csv(RES/'E09_clustering_comparison.csv'),use_container_width=True)
    st.info('Classification price bands are derived from historical asking-price tertiles. The price column is never used as an input feature.')
with tabs[1]:
    st.subheader('Enter vehicle details')
    with st.form('single'):
        vals={}
        for c in FEATURES:
            if c in ['yearOfRegistration','powerPS','monthOfRegistration','odometer']:
                defaults={'yearOfRegistration':2008,'powerPS':110,'monthOfRegistration':6,'odometer':125000}
                vals[c]=st.number_input(c,value=int(defaults.get(c,0)),step=1)
            else:
                opts={'abtest':['control','test'],'vehicleType':['limousine','kleinwagen','kombi','bus','coupe','suv','cabrio','andere'],'gearbox':['manuell','automatik'],'model':['golf','3er','corsa','andere'],'fuelType':['benzin','diesel','lpg','cng','hybrid','elektro','andere'],'brand':['volkswagen','bmw','opel','mercedes_benz','audi','ford','renault','sonstige_autos'],'notRepairedDamage':['nein','ja']}[c]
                vals[c]=st.selectbox(c,opts)
        submitted=st.form_submit_button('Predict')
    if submitted:
        row=pd.DataFrame([vals],columns=FEATURES)
        price=max(0,float(np.expm1(reg.predict(row)[0])))
        probs=clf.predict_proba(row)[0]; label=clf.classes_[int(np.argmax(probs))]
        z=cluster_prep.transform(row); cluster=int(kmeans.predict(z)[0])
        x,y,zcol=st.columns(3)
        x.metric('Estimated asking price',f'${price:,.0f}')
        y.metric('Price segment',str(label),f'{probs.max():.1%} probability')
        zcol.metric('Vehicle cluster',str(cluster))
with tabs[2]:
    st.subheader('Upload CSV for batch predictions')
    f=st.file_uploader('CSV file containing vehicle features',type=['csv'])
    if f:
        batch=pd.read_csv(f)
        missing=[c for c in FEATURES if c not in batch.columns]
        if missing: st.error('Missing required columns: '+', '.join(missing))
        else:
            data=batch[FEATURES].copy()
            try:
                data['Predicted_Price']=np.maximum(0,np.expm1(reg.predict(data)))
                data['Predicted_Price_Segment']=clf.predict(data)
                data['Segment_Probability']=clf.predict_proba(data).max(axis=1)
                data['Cluster']=kmeans.predict(cluster_prep.transform(data))
                st.dataframe(data.head(100),use_container_width=True)
                st.download_button('Download predictions CSV',data.to_csv(index=False).encode('utf-8'),file_name='used_car_predictions.csv',mime='text/csv')
            except Exception as e: st.error(f'Could not process this file: {e}')
with tabs[3]:
    st.subheader('Dataset profile')
    p=ROOT/'data/processed/autos_cleaned.csv'
    d=pd.read_csv(p)
    x,y,z=st.columns(3); x.metric('Rows',f'{len(d):,}'); y.metric('Columns',len(d.columns)); z.metric('Duplicate rows',int(d.duplicated().sum()))
    st.markdown('**Missing values after initial cleaning**')
    miss=d.isna().sum().sort_values(ascending=False); st.bar_chart(miss[miss>0])
    st.markdown('**Price distribution (valid positive prices)**')
    st.bar_chart(np.log1p(d.loc[d.price>0,'price']).value_counts(bins=30).sort_index())
    st.markdown('**Cleaning audit**'); st.json(json.loads((RES/'cleaning_audit.json').read_text()))
st.divider(); st.caption('Models are loaded from saved pipelines; the app does not retrain them at startup.')
