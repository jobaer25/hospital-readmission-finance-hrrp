import pandas as pd, numpy as np, json, warnings, matplotlib; warnings.filterwarnings('ignore')
import statsmodels.api as sm, xgboost as xgb
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
M=pd.read_csv(DATA,dtype={'ccn':str})
A=M[M.wave==2019].reset_index(drop=True); B=M[M.wave==2021].reset_index(drop=True)
RATE={'AMI':0.1329,'CABG':0.106,'COPD':0.1845,'HF':0.1967,'PN':0.1595,'THA_TKA':0.05}   # national expected rates, FY2026 HRRP file
def long_from(D):
    rows=[]
    for c in RATE:
        if 'ERR_'+c in D and 'dis_'+c in D: rows.append(pd.DataFrame({'ccn':D.ccn,'cond':c,'ERR':D['ERR_'+c],'dis':D['dis_'+c]}))
    return pd.concat(rows).dropna(subset=['ERR'])
L22=long_from(A); L26=long_from(B)
FIN=['op_margin','nonop_share','charity_pct','baddebt_pct','mcaid_short','mcaid_rev','ccr','outpt_share','log_epad']
PAY=['mcaid_share','mcare_share','occupancy']; STR=['log_beds','log_dis','ed','own_ForProfit','own_Government','rural','teach_major','teach_minor']; QUAL=['mort_better','mort_worse','saf_better','saf_worse']
EXT=['cmi','wage_index','dsh_pct','rtb']; KEY=['log_epad','outpt_share','mcaid_rev','op_margin','ccr','baddebt_pct','charity_pct']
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
cols_A=FIN+PAY+STR+QUAL+EXT+['dual']; cols_B=FIN+PAY+STR+QUAL+EXT
# ===== FIX 1a: prospective design: FY2019 finances -> FY2026 ERR (outcome period starts 1.5-2.5 years after finance year)
P=A[(A.ERR_FY2026.notna())&(A.n_cond_FY2026>=3)].reset_index(drop=True); P['ERR26']=P.ERR_FY2026; R['prosp_n']=len(P)
fp=zols(P,P.ERR26,cols_A); fpl=zols(P,P.ERR26,cols_A+['mean_ERR'])
R['prosp']={k:[float(fp.params[k]),float(fp.bse[k]),float(fp.pvalues[k])] for k in KEY}
R['prosp_lag']={k:[float(fpl.params[k]),float(fpl.bse[k]),float(fpl.pvalues[k])] for k in KEY}
R['prosp_dml']={k:dml(P,P.ERR26,k,[c for c in cols_A if c!=k]) for k in ['log_epad','outpt_share','mcaid_rev','op_margin']}
print('prospective n',len(P),{k:[round(v[0],4),round(v[2],4)] for k,v in R['prosp'].items()},'\nlag',{k:[round(v[0],4),round(v[2],4)] for k,v in R['prosp_lag'].items()},'\ndml',R['prosp_dml'],flush=True)
# ===== FIX 1b: mechanical bound: remove each hospital's excess readmission days from the inpatient side
rate=pd.Series(RATE)
def counterfactual(D,L,ndays_col_days,los=5.0):
    L=L[L.ccn.isin(D.ccn)].copy(); L['r']=L.cond.map(rate)
    L['excess']=L.dis*L.r*(L.ERR-1)          # excess readmissions over the 3-year window (approx.)
    ex=L.groupby('ccn').excess.sum()/3.0      # per year
    D=D.copy(); D['excess_days']=D.ccn.map(ex).fillna(0)*los
    days=D.occupancy*D.beds*365
    D['frac']=(D.excess_days/days).clip(-.2,.2)
    D['outpt_cf']=D.outpt_share/(1-(1-D.outpt_share)*D.frac)
    D['log_epad_cf']=D.log_epad+np.log((1-D.frac).clip(lower=.5))  # fewer days -> higher cost per day? removing excess days lowers denominator
    return D
mech={}
for lab,D,L,cols in [('2019',A,L22,cols_A),('2021',B,L26,cols_B)]:
    Dc=counterfactual(D,L,None)
    f0=zols(Dc,Dc.mean_ERR,cols); 
    c2=[c if c not in ('outpt_share','log_epad') else c+'_cf' if c=='outpt_share' else 'log_epad_cf' for c in cols]
    Dc=Dc.rename(columns={}); f1=zols(Dc,Dc.mean_ERR,[{'outpt_share':'outpt_cf','log_epad':'log_epad_cf'}.get(c,c) for c in cols])
    mech[lab]={'frac_median':float(Dc.frac.median()),'frac_p5':float(Dc.frac.quantile(.05)),'frac_p95':float(Dc.frac.quantile(.95)),
               'shift_outpt_p95':float((Dc.outpt_cf-Dc.outpt_share).abs().quantile(.95)),'sd_outpt':float(Dc.outpt_share.std()),
               'orig':{k:[float(f0.params[k]),float(f0.pvalues[k])] for k in ['outpt_share','log_epad']},
               'cf':{'outpt_share':[float(f1.params['outpt_cf']),float(f1.pvalues['outpt_cf'])],'log_epad':[float(f1.params['log_epad_cf']),float(f1.pvalues['log_epad_cf'])]}}
R['mechanical']=mech; print('mech',json.dumps(mech)[:900],flush=True)
# ===== FIX 2: shrinkage / volume: interactions and high-volume tertile
shr={}
for lab,D,cols in [('2019',A,cols_A),('2021',B,cols_B)]:
    Z=D.copy(); lv=(Z.log_dis-Z.log_dis.mean())/Z.log_dis.std()
    for k in ['outpt_share','log_epad']: Z[k+'_x_vol']=((Z[k]-Z[k].mean())/Z[k].std())*lv
    fi=zols(Z,Z.mean_ERR,cols+['outpt_share_x_vol','log_epad_x_vol'])
    t=D.hrrp_dis>=D.hrrp_dis.quantile(2/3); fh=zols(D[t].reset_index(drop=True),D[t].mean_ERR.values,cols)
    shr[lab]={'inter':{k:[float(fi.params[k+'_x_vol']),float(fi.pvalues[k+'_x_vol'])] for k in ['outpt_share','log_epad']},
              'high_tertile_n':int(t.sum()),'high':{k:[float(fh.params[k]),float(fh.bse[k]),float(fh.pvalues[k])] for k in KEY}}
R['shrinkage']=shr; print('shrink',json.dumps(shr)[:900],flush=True)
# ===== FIX 6: penalty with peer-group fixed effects
fpen=zols(A,A.penalty_pct,cols_A,extra_fe=A.peer.astype(str))
R['penalty_peer']={k:[float(fpen.params[k]),float(fpen.bse[k]),float(fpen.pvalues[k])] for k in KEY}
R['penalty_peer_iqr']={k:float(fpen.params[k]*(A[k].quantile(.75)-A[k].quantile(.25))/A[k].std()) for k in KEY}
print('penalty peer',{k:[round(v[0],4),round(v[2],4)] for k,v in R['penalty_peer'].items()},flush=True)
# ===== FIX 9: markup robustness: control for cost-to-charge quintiles (markup) via FE
mk={}
for lab,D,cols in [('2019',A,cols_A),('2021',B,cols_B)]:
    q=pd.qcut(D.ccr.rank(method='first'),5,labels=False).astype(str)
    f=zols(D,D.mean_ERR,[c for c in cols if c!='ccr'],extra_fe=q); mk[lab]={k:[float(f.params[k]),float(f.pvalues[k])] for k in ['outpt_share','log_epad']}
R['markup']=mk; print('markup',mk,flush=True)
# ===== per-unit effects (fully adjusted OLS, per 10 percentage points / per 10% higher spending)
pu={}
for lab,D,cols in [('2019',A,cols_A),('2021',B,cols_B)]:
    f=zols(D,D.mean_ERR,cols)
    pu[lab]={'outpt_per10pp':float(f.params['outpt_share']/D.outpt_share.std()*0.10),'epad_per10pct':float(f.params['log_epad']/D.log_epad.std()*np.log(1.10)),
             'mcaid_per10pp':float(f.params['mcaid_rev']/D.mcaid_rev.std()*0.10),'margin_per10pp':float(f.params['op_margin']/D.op_margin.std()*0.10)}
R['per_unit']=pu; print('per unit',pu,flush=True)
# ===== FIX 10: regional recalibration (intercept update with 20% of target region)
FINr=FIN; colsr=[c for c in cols_A]
def ridge(): return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),RidgeCV(alphas=np.logspace(-1,3,20)))
A['region']=np.select([A.reg_NE==1,A.reg_MW==1,A.reg_W==1],['Northeast','Midwest','West'],'South')
rc={}; rng=np.random.default_rng(3)
for reg in ['Northeast','Midwest','South','West']:
    tr=A[A.region!=reg]; te=A[A.region==reg].reset_index(drop=True)
    m=ridge().fit(tr[colsr],tr.mean_ERR); p=m.predict(te[colsr]); raw=[];cal=[]
    for _ in range(50):
        idx=rng.permutation(len(te)); c=idx[:int(.2*len(te))]; e=idx[int(.2*len(te)):]
        off=np.mean(te.mean_ERR.values[c]-p[c]); raw.append(r2_score(te.mean_ERR.values[e],p[e])); cal.append(r2_score(te.mean_ERR.values[e],p[e]+off))
    rc[reg]={'raw':float(np.mean(raw)),'recal':float(np.mean(cal))}
R['recal']=rc; print('recal',rc,flush=True)


# ===== FIX 4: county social vulnerability (CDC SVI)
SV=['RPL_THEMES','EP_POV150','EP_UNINSUR','EP_AGE65']; R['svi']={}
for lab,D,cols in [('2019',A,cols_A),('2021',B,cols_B)]:
    f=zols(D,D.mean_ERR,cols+SV); R['svi'][lab]={k:[float(f.params[k]),float(f.pvalues[k])] for k in KEY+SV}
    R['svi'][lab]['dml']={k:dml(D,D.mean_ERR,k,[c for c in cols+SV if c!=k]) for k in ['log_epad','outpt_share']}
print('svi',json.dumps(R['svi'])[:600])
json.dump(R,open('results_threats.json','w'),indent=1); print('DONE')
