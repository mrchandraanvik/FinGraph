from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='FinGraph | AML research', page_icon='◈', layout='wide')
st.markdown('''<style>.block-container{padding-top:2rem;max-width:1350px} [data-testid="stMetric"]{background:#142337;border:1px solid #25384b;border-radius:12px;padding:16px} h1,h2,h3{letter-spacing:-.025em}</style>''',unsafe_allow_html=True)
@st.cache_data
def csv(name):
    return pd.read_csv(ROOT/'results'/name)
@st.cache_data
def summary():
    return json.loads((ROOT/'deployment/project_summary.json').read_text())
s=summary(); m=s['test_metrics']; test=csv('final_test_results.csv'); budgets=csv('aml_investigation_budgets.csv'); temporal=csv('temporal_robustness.csv')
colors={'XGBoost':'#F2A46B','GraphSAGE':'#76A7E8','Hybrid Ensemble':'#42D9BC'}
page=st.sidebar.radio('WORKSPACE',['Overview','Transaction Explorer','Graph Intelligence','Model Analytics','AML Simulator'])
st.sidebar.markdown('---\n**FinGraph** · Research edition')
st.sidebar.caption('Elliptic Bitcoin benchmark · retrospective analysis · scores are not calibrated probabilities or evidence of guilt.')
def chart(fig):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',margin=dict(l=15,r=15,t=45,b=15),legend_title_text='')
    st.plotly_chart(fig,use_container_width=True)
def pct(v):return f'{v:.2%}'
def metrics(items):
    for col,(label,value) in zip(st.columns(len(items)),items):col.metric(label,value)
st.caption('FINGRAPH / FINANCIAL CRIME INTELLIGENCE')
st.title(page)
if page=='Overview':
    st.write('Hybrid XGBoost–GraphSAGE transaction classification on unseen chronological snapshots.')
    metrics([('Transactions',f"{s['total_transactions']:,}"),('Directed edges',f"{s['directed_edges']:,}"),('Test ROC-AUC',pct(m['ROC_AUC'])),('Test AP',pct(m['AP']))])
    metrics([('Precision',pct(m['Precision'])),('Recall',pct(m['Recall'])),('F1',pct(m['F1'])),('False alerts avoided','107')])
    a,b=st.columns([1,2]);
    with a:
        chart(go.Figure(go.Pie(labels=['XGBoost','GraphSAGE'],values=[81,19],hole=.65,marker_colors=['#F2A46B','#76A7E8'])))
        st.caption('Frozen fusion weights · threshold 0.728327')
    with b:
        chart(px.bar(test,x='AP',y='Model',orientation='h',title='Held-out ranking performance',range_x=[0,1]).update_yaxes(autorange='reversed'))
    st.info('Random Forest had the highest observed test AP. The hybrid was selected before testing; its AP advantage over tuned XGBoost is not statistically established.')
    st.markdown('**Evaluation:** train 1–29 · validation 30–34 · test 35–49. Only known labels enter metrics. Performance deteriorates sharply from snapshot 43.')
elif page=='Transaction Explorer':
    st.write('Inspect saved scores for labelled test transactions. No new inference or training is performed.')
    local=ROOT/'results/test_transaction_predictions.parquet'
    upload=st.file_uploader('Optional: your authorized predictions export (.parquet or .csv)',type=['parquet','csv'])
    if upload is None and not local.exists():
        st.info('Public mode omits transaction-level data. Load your own authorized export to enable search. For a score-fusion demonstration use the controls below.')
        x=st.slider('Illustrative XGBoost score',0.,1.,.8); g=st.slider('Illustrative GraphSAGE score',0.,1.,.6); score=.81*x+.19*g
        metrics([('Illustrative hybrid score',f'{score:.4f}'),('Alert decision','Flag' if score>=s['ensemble']['threshold'] else 'No flag')])
    else:
        try:
            df=(pd.read_csv(upload) if upload.name.endswith('.csv') else pd.read_parquet(upload)) if upload is not None else pd.read_parquet(local)
            required={'txId','time_step','label','XGBoost_Score','GraphSAGE_Score','Hybrid_Score'}
            if not required.issubset(df.columns):raise ValueError('Missing columns: '+str(required-set(df.columns)))
            q=st.text_input('Transaction ID'); times=st.multiselect('Snapshots',sorted(df.time_step.unique()),default=[]); low=st.slider('Minimum hybrid score',0.,1.,0.)
            view=df[df.Hybrid_Score>=low];view=view[view.time_step.isin(times)] if times else view
            if q.strip():view=view[view.txId.astype(str)==q.strip()]
            st.dataframe(view.sort_values('Hybrid_Score',ascending=False).head(1000),hide_index=True,use_container_width=True)
            st.caption(f'{len(view):,} matching rows; displaying up to 1,000.')
            if len(view):
                r=view.sort_values('Hybrid_Score',ascending=False).iloc[0];metrics([('Selected ID',str(r.txId)),('XGBoost',f'{r.XGBoost_Score:.4f}'),('GraphSAGE',f'{r.GraphSAGE_Score:.4f}'),('Hybrid',f'{r.Hybrid_Score:.4f}')])
        except Exception as e:st.error(f'Could not read export: {e}')
elif page=='Graph Intelligence':
    st.write('Model interpretability: global TreeSHAP and optional locally supplied graph explanations.')
    imp=csv('explainability/xgboost_shap_importance.csv');group=csv('explainability/shap_feature_group_summary.csv')
    a,b=st.columns([2,1]);
    with a:chart(px.bar(imp.head(20),x='Mean_Absolute_SHAP',y='Feature',color='Feature_Type',orientation='h',title='Global feature attribution').update_yaxes(autorange='reversed'))
    with b:chart(px.pie(group,names='Feature_Type',values='Total_Absolute_SHAP',hole=.6,title='Attribution magnitude'))
    st.caption('SHAP is measured in raw-margin space. Attribution is not causation.')
    local=ROOT/'results/explainability/gnn_edge_importance.csv';up=st.file_uploader('Optional authorized GNNExplainer edge export',type=['csv'])
    if up or local.exists():
        import networkx as nx
        edges=pd.read_csv(up if up else local);case=st.selectbox('Explanation case',edges.Case.unique());sub=edges[edges.Case==case]; G=nx.Graph()
        for r in sub.itertuples():G.add_edge(str(r.Source_Local_ID),str(r.Target_Local_ID),weight=float(r.Importance))
        pos=nx.spring_layout(G,seed=42);fig=go.Figure()
        for u,v,d in G.edges(data=True):fig.add_trace(go.Scatter(x=[pos[u][0],pos[v][0]],y=[pos[u][1],pos[v][1]],mode='lines',line=dict(width=1+5*d['weight'],color='#42D9BC'),hoverinfo='skip',showlegend=False))
        fig.add_trace(go.Scatter(x=[pos[v][0] for v in G],y=[pos[v][1] for v in G],text=list(G),mode='markers',marker=dict(size=12,color='#76A7E8'),showlegend=False));fig.update_xaxes(visible=False);fig.update_yaxes(visible=False);chart(fig)
        st.caption('Selected explanation edges, not the complete neighbourhood. Node labels are snapshot-local indices; edge thickness represents mask importance.')
    else:st.info('Graph-level case data is omitted from the public release. Load a local authorized explanation export to explore a real subgraph.')
    st.caption('Hybrid score decomposition: 0.81 × XGBoost score + 0.19 × GraphSAGE score.')
elif page=='Model Analytics':
    tab1,tab2,tab3=st.tabs(['Leaderboard','Temporal drift','Uncertainty'])
    with tab1:
        st.dataframe(test[['Model','Validation_AP','AP','ROC_AUC','F1','Precision','Recall','MCC']].style.format(precision=4,subset=['Validation_AP','AP','ROC_AUC','F1','Precision','Recall','MCC']),hide_index=True,use_container_width=True)
        name=st.selectbox('Confusion matrix model',test.Model.tolist());r=test[test.Model==name].iloc[0];chart(px.imshow([[r.True_Negatives,r.False_Positives],[r.False_Negatives,r.True_Positives]],x=['Licit','Illicit'],y=['Licit','Illicit'],text_auto=True,labels={'x':'Predicted','y':'Actual'},color_continuous_scale='Teal'))
        init=csv('all_model_validation_results.csv');chart(px.imshow(init.pivot(index='Model',columns='Feature_Set',values='AP'),text_auto='.3f',title='24 initial validation experiments',color_continuous_scale='Teal'))
    with tab2:
        metric=st.selectbox('Snapshot metric',['AP','ROC_AUC','Recall','F1']);chart(px.line(temporal,x='Time_Step',y=metric,color='Model',markers=True,color_discrete_map=colors));st.dataframe(csv('temporal_robustness_summary.csv'),hide_index=True)
    with tab3:
        st.dataframe(csv('test_bootstrap_summary.csv'),hide_index=True);st.warning('The paired AP difference interval includes zero; only 15 snapshots are available.')
elif page=='AML Simulator':
    st.write('Ranked retrospective investigations on the same 16,670 labelled transactions. Unknown labels are excluded.')
    budget=st.select_slider('Investigation budget (%)',options=sorted(budgets.Budget_Pct.unique()),value=5.0);b=budgets[budgets.Budget_Pct==budget];r=b[b.Model=='Hybrid Ensemble'].iloc[0]
    metrics([('Investigations',f'{int(r.Investigation_Budget):,}'),('Illicit detected',str(int(r.Illicit_Detected))),('Precision@K',pct(r.Precision_at_K)),('Lift',f'{r.Lift_at_K:.2f}×')])
    chart(px.bar(b,x='Model',y=['Illicit_Detected','False_Alerts'],barmode='stack',color_discrete_sequence=['#42D9BC','#F07178'],title='Identical investigation budget'))
    chart(px.line(budgets,x='Budget_Pct',y='Recall_at_K',color='Model',markers=True,color_discrete_map=colors,title='Recall vs investigation budget'))
    st.dataframe(b[['Model','Investigation_Budget','Illicit_Detected','False_Alerts','Precision_at_K','Recall_at_K','Lift_at_K']],hide_index=True,use_container_width=True)
    st.caption('Budget choices correspond to measured benchmark points; no interpolated results.')
