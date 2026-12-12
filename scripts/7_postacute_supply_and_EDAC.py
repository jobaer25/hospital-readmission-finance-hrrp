import pandas as pd, numpy as np, json, re, warnings; warnings.filterwarnings('ignore')
M=pd.read_csv(DATA,dtype={'ccn':str,'FIPS':str}); A=M[M.wave==2019].reset_index(drop=True); B=M[M.wave==2021].reset_index(drop=True)
FIN=['op_margin','nonop_share','charity_pct','baddebt_pct','mcaid_short','mcaid_rev','ccr','outpt_share','log_epad']
PAY=['mcaid_share','mcare_share','occupancy']; STR=['log_beds','log_dis','ed','own_ForProfit','own_Government','rural','teach_major','teach_minor']; QUAL=['mort_better','mort_worse','saf_better','saf_worse']
EXT=['cmi','wage_index','dsh_pct','rtb']; KEY=['log_epad','outpt_share','mcaid_rev','op_margin','ccr','baddebt_pct','charity_pct']
cols_A=FIN+PAY+STR+QUAL+EXT+['dual']; cols_B=FIN+PAY+STR+QUAL+EXT
SV=['RPL_THEMES','EP_POV150','EP_UNINSUR','EP_AGE65']
R={}
def zols(D,y,cols,fe=True,groups=None,extra_fe=None):
    Z=D[cols].fillna(D[cols].median()); sd=Z.std(); Z=(Z-Z.mean())/sd; Z=Z.loc[:,sd>0]
    parts=[Z]
    if fe: parts.append(pd.get_dummies(D.State,prefix='st',drop_first=True).astype(float))
    if extra_fe is not None: parts.append(pd.get_dummies(extra_fe,prefix='fx',drop_first=True).astype(float))
    X=pd.concat(parts,axis=1)
    return sm.OLS(np.asarray(y,float),sm.add_constant(X)).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(D.State)[0]})
def xgbm(): return xgb.XGBRegressor(n_estimators=300,learning_rate=.03,max_depth=3,subsample=.8,colsample_bytree=.8,min_child_weight=10,reg_lambda=5,n_jobs=4,verbosity=0)
def dml(D,y,dvar,ctrl,reps=5):
    C=pd.concat([D[ctrl],pd.get_dummies(D.State,prefix='st',drop_first=True).astype(float)],axis=1); C=C.fillna(C.median())
    dv=D[dvar].fillna(D[dvar].median()).values; dv=(dv-dv.mean())/dv.std(); y=np.asarray(y,float); ths=[];ses=[]
    for r in range(reps):
        ry=np.zeros(len(D)); rd=np.zeros(len(D))
        for tr,te in KFold(5,shuffle=True,random_state=100+r).split(D):
            ry[te]=y[te]-xgbm().fit(C.iloc[tr],y[tr]).predict(C.iloc[te]); rd[te]=dv[te]-xgbm().fit(C.iloc[tr],dv[tr]).predict(C.iloc[te])
        th=np.sum(rd*ry)/np.sum(rd*rd); psi=(ry-th*rd)*rd; ses.append(np.sqrt(np.mean(psi**2)/np.mean(rd*rd)**2/len(D))); ths.append(th)
    th=float(np.median(ths)); se=float(np.median(np.sqrt(np.array(ses)**2+(np.array(ths)-th)**2)))
    return [th,se,float(2*stats.norm.sf(abs(th/se)))]

for D in (A,B):
    lo,hi=D.snf_per1000_65.quantile([.01,.99]); D['snf_per1000_65']=D.snf_per1000_65.clip(lo,hi)
R['snf_coverage']=[float(A.snf_per1000_65.notna().mean()),float(B.snf_per1000_65.notna().mean())]
full=lambda cols:cols+SV+['snf_per1000_65']
R['snf_models']={}
for lab,D,cols in [('2019',A,cols_A),('2021',B,cols_B)]:
    f=zols(D,D.mean_ERR,full(cols)); R['snf_models'][lab]={k:[float(f.params[k]),float(f.pvalues[k])] for k in KEY+['snf_per1000_65']}
    R['snf_models'][lab]['dml']={k:dml(D,D.mean_ERR,k,[c for c in full(cols) if c!=k]) for k in ['log_epad','outpt_share']}
print('coverage',R['snf_coverage'],json.dumps(R['snf_models'])[:800],flush=True)
# ---- second outcome: excess days in acute care (EDAC: readmissions + ED visits + observation stays), AMI/HF/PN, July 2022-June 2025
ed=pd.concat([A,B])[['ccn','EDAC','edac_k']].dropna().drop_duplicates('ccn')
R['edac']={}
for lab,D,cols in [('2019 finances (prospective)',A,cols_A),('2021 finances',B,cols_B)]:
    Dd=D[D.EDAC.notna()&(D.edac_k>=2)].reset_index(drop=True)
    f=zols(Dd,Dd.EDAC,full(cols))
    r={'n':len(Dd),'mean':float(Dd.EDAC.mean()),'sd':float(Dd.EDAC.std()),'corr_with_ERR':float(np.corrcoef(Dd.EDAC,Dd.mean_ERR)[0,1]),
       'ols':{k:[float(f.params[k]),float(f.bse[k]),float(f.pvalues[k])] for k in KEY}}
    r['dml']={k:dml(Dd,Dd.EDAC,k,[c for c in full(cols) if c!=k]) for k in ['log_epad','outpt_share','mcaid_rev','op_margin']}
    R['edac'][lab]=r; print(lab,r['n'],round(r['corr_with_ERR'],3),{k:[round(v[0],3),round(v[2],4)] for k,v in r['ols'].items()},'\n dml',{k:[round(v[0],3),round(v[2],4)] for k,v in r['dml'].items()},flush=True)
json.dump(R,open('results_round2.json','w'),indent=1); print('DONE')
