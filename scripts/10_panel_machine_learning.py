# Machine learning on the 8-cycle panel: forward validation and stability of explanations
import pandas as pd, numpy as np, json, warnings, sys; warnings.filterwarnings('ignore')
import xgboost as xgb, shap, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, roc_auc_score
from scipy import stats
FAST='--fast' in sys.argv
PANEL_CSV=globals().get('PANEL_CSV','readmission_panel_dataset.csv')
P=pd.read_csv(PANEL_CSV,dtype={'ccn':str})
if 'ed' not in P:   # attributes from Hospital General Information (already included in readmission_panel_dataset.csv)
    g=pd.read_csv('Hospital_General_Information.csv',dtype=str)
    g['ccn']=g['Facility ID'].str.zfill(6); g['ed']=(g['Emergency Services']=='Yes').astype(int)
    g['own_ForProfit']=g['Hospital Ownership'].str.contains('Proprietary',na=False).astype(int); g['own_Government']=g['Hospital Ownership'].str.contains('Government',na=False).astype(int)
    P=P.merge(g[['ccn','ed','own_ForProfit','own_Government']],on='ccn',how='left')
NE='CT ME MA NH RI VT NJ NY PA'.split(); MW='IL IN MI OH WI IA KS MN MO NE ND SD'.split(); W='AZ CO ID MT NV NM UT WY AK CA HI OR WA'.split()
P['reg_NE']=P.State.isin(NE).astype(int); P['reg_MW']=P.State.isin(MW).astype(int); P['reg_W']=P.State.isin(W).astype(int)
FIN=['op_margin','nonop_share','charity_pct','baddebt_pct','mcaid_short','mcaid_rev','ccr','outpt_share','log_epad']
STR=['log_beds','occupancy','mcare_share','mcaid_share','log_dis','ir_bed','rural','ed','own_ForProfit','own_Government','reg_NE','reg_MW','reg_W',
     'log_cmi','wage_index','dual','dsh_pct','rtb']   # structure + patient risk and local costs
NAMES={'op_margin':'Operating margin','nonop_share':'Non-operating income share','charity_pct':'Charity care','baddebt_pct':'Bad debt','mcaid_short':'Medicaid shortfall','mcaid_rev':'Medicaid revenue share','ccr':'Cost-to-charge ratio','outpt_share':'Outpatient revenue share','log_epad':'Expense per adj. day (log)'}
def model(): return xgb.XGBRegressor(n_estimators=300,learning_rate=.03,max_depth=3,subsample=.8,colsample_bytree=.8,min_child_weight=10,reg_lambda=5,n_jobs=4,verbosity=0)
R={}
# ---------- 1. per-cycle cross-sectional models: performance, finance gain, SHAP ----------
per={}; imp={}
for fy,d in P.groupby('fy'):
    d=d.dropna(subset=['mean_ERR']).reset_index(drop=True); y=d.mean_ERR
    kf=KFold(5,shuffle=True,random_state=0)
    r_s=r2_score(y,cross_val_predict(model(),d[STR],y,cv=kf)); r_f=r2_score(y,cross_val_predict(model(),d[STR+FIN],y,cv=kf))
    m=model().fit(d[STR+FIN],y); sv=shap.TreeExplainer(m).shap_values(d[STR+FIN])
    imp[int(fy)]=dict(zip(STR+FIN,np.abs(sv).mean(0)))
    per[int(fy)]={'n':int(len(d)),'r2_structure':float(r_s),'r2_structure_finance':float(r_f),'gain':float(r_f-r_s)}
    print(fy,per[int(fy)])
R['per_cycle']=per
I=pd.DataFrame(imp)  # features x FY
rk=I.rank(ascending=False); FY=list(I.columns)
I27=I.copy(); FY7=list(I.columns)
rho=[stats.spearmanr(I[a],I[b])[0] for i,a in enumerate(FY7) for b in FY7[i+1:]]
rhoF=[stats.spearmanr(I.loc[FIN,a],I.loc[FIN,b])[0] for i,a in enumerate(FY7) for b in FY7[i+1:]]
R['shap_rank_stability']={'all_features_mean_rho':float(np.mean(rho)),'min_rho':float(np.min(rho)),'finance_only_mean_rho':float(np.mean(rhoF)),'finance_only_min_rho':float(np.min(rhoF))}
NO=[f for f in [2019,2022,2025,2027] if f in I.columns]   # cycles whose performance periods do not overlap
R['shap_rank_stability']['finance_only_nonoverlap_mean_rho']=float(np.mean([stats.spearmanr(I.loc[FIN,a],I.loc[FIN,b])[0] for i,a in enumerate(NO) for b in NO[i+1:]]))
R['shap_top_finance_by_fy']={int(f):I.loc[FIN,f].sort_values(ascending=False).index[:3].tolist() for f in FY}
R['shap_fin_share']={int(f):float(I.loc[FIN,f].sum()/I[f].sum()) for f in FY}
# heatmap: finance feature importance (share of total) by cycle
H=(I.loc[FIN]/I.sum()).rename(index=NAMES); H=H.loc[H.mean(1).sort_values(ascending=False).index]
fig,ax=plt.subplots(figsize=(7.5,3.8)); im=ax.imshow(H.values,cmap='Blues',aspect='auto')
ax.set_xticks(range(len(FY))); ax.set_xticklabels([f'FY{f}' for f in FY],fontsize=8); ax.set_yticks(range(len(H))); ax.set_yticklabels(H.index,fontsize=8)
S10=[NAMES[v] for v in ['charity_pct','baddebt_pct','mcaid_rev','ccr','mcaid_short']]
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        ax.text(j,i,f'{100*H.values[i,j]:.1f}',ha='center',va='center',fontsize=6.5,color='white' if H.values[i,j]>H.values.max()*.6 else 'black')
plt.colorbar(im,ax=ax,label='Share of total mean |SHAP|'); ax.set_title('Financial feature importance across eight HRRP cycles',fontsize=10)
plt.tight_layout(); plt.savefig('fig_shap_stability.png',dpi=200); plt.close()
fig,ax=plt.subplots(figsize=(6.5,3.2))
ax.plot(FY,[per[f]['r2_structure'] for f in FY],'o-',label='Structure only',color='#7f7f7f'); ax.plot(FY,[per[f]['r2_structure_finance'] for f in FY],'o-',label='Structure + finance',color='#1f4e79')
ax.set_xlabel('HRRP fiscal year'); ax.set_ylabel('Cross-validated $R^2$'); ax.legend(fontsize=8); ax.set_xticks(FY); plt.tight_layout(); plt.savefig('fig_cycle_performance.png',dpi=200); plt.close()
# ---------- 2. forward (out-of-time) validation on non-overlapping windows ----------
def prior(fy_now,fy_prev,cols):
    a=P[P.fy==fy_now].copy(); b=P[P.fy==fy_prev][['ccn','mean_ERR']+FIN].rename(columns={'mean_ERR':'prior_ERR',**{f:f+'_lag' for f in FIN}})
    return a.merge(b,on='ccn',how='inner')
tr=prior(2022,2019,FIN); tests={'FY2025':prior(2025,2022,FIN),'FY2027':prior(2027,2025,FIN)}
FL=[f+'_lag' for f in FIN]
SETS={'S':STR,'S+F':STR+FIN,'S+Flag':STR+FL,'S+prior':STR+['prior_ERR'],'S+prior+F':STR+['prior_ERR']+FIN,'S+prior+Flag':STR+['prior_ERR']+FL}
rng=np.random.default_rng(0); B=100 if FAST else 1000
fw={}
for tn,te in tests.items():
    preds={}
    for k,c in SETS.items():
        m=model().fit(tr[c],tr.mean_ERR); preds[k]=m.predict(te[c])
    y=te.mean_ERR.to_numpy(); res={k:float(r2_score(y,p)) for k,p in preds.items()}
    # recalibrated intercept (mean shift between cycles is not the target)
    res.update({k+'_recal':float(r2_score(y,p+(y.mean()-p.mean()))) for k,p in preds.items()})
    def boot(a,b):
        d=[]
        for _ in range(B):
            i=rng.integers(0,len(y),len(y)); d.append(r2_score(y[i],preds[a][i])-r2_score(y[i],preds[b][i]))
        return [float(np.mean(d)),float(np.percentile(d,2.5)),float(np.percentile(d,97.5))]
    res['gain_F_over_S']=boot('S+F','S'); res['gain_Flag_over_S']=boot('S+Flag','S'); res['gain_F_over_prior']=boot('S+prior+F','S+prior'); res['gain_Flag_over_prior']=boot('S+prior+Flag','S+prior')
    pen=(te.pay_adj<1).astype(int).to_numpy(); res['auc_penalty_S+prior+F']=float(roc_auc_score(pen,preds['S+prior+F'])); res['auc_penalty_S+F']=float(roc_auc_score(pen,preds['S+F']))
    res['n_train']=int(len(tr)); res['n_test']=int(len(te)); fw[tn]=res; print(tn,{k:(round(v,3) if isinstance(v,float) else v) for k,v in res.items()})
R['forward']=fw
import os; os.makedirs('trained_models',exist_ok=True)
mfw=model().fit(tr[STR+['prior_ERR']+FIN],tr.mean_ERR); mfw.save_model('trained_models/xgboost_panel_forward.json')
json.dump({'features':STR+['prior_ERR']+FIN,'target':'mean_ERR','train':'FY2022 hospitals, prior_ERR = FY2019 ERR','note':'predict next non-overlapping HRRP cycle'},open('trained_models/xgboost_panel_forward_info.json','w'),indent=1)
json.dump(R,open('panel_ml_results.json','w'),indent=1,default=float)
print(R['shap_rank_stability'],R['shap_top_finance_by_fy'],R['shap_fin_share'])
