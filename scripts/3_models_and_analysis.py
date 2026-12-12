import pandas as pd, numpy as np, json, warnings, sys, matplotlib; matplotlib.use('Agg'); warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt, shap, xgboost as xgb, statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats
from sklearn.model_selection import RepeatedKFold, KFold, train_test_split
from sklearn.linear_model import RidgeCV, LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score
from interpret.glassbox import ExplainableBoostingRegressor
FAST='--fast' in sys.argv
FIN=['op_margin','nonop_share','charity_pct','baddebt_pct','mcaid_short','mcaid_rev','ccr','outpt_share','log_epad']
PAY=['mcaid_share','mcare_share','occupancy']; STR=['log_beds','log_dis','ed','own_ForProfit','own_Government','rural','teach_major','teach_minor','reg_NE','reg_MW','reg_W']; QUAL=['mort_better','mort_worse','saf_better','saf_worse']
EXT=['cmi','wage_index','dsh_pct','rtb']
KEY=['log_epad','outpt_share','mcaid_rev','op_margin','ccr','baddebt_pct','charity_pct']
NAMES={'op_margin':'Operating margin','nonop_share':'Non-operating income share','charity_pct':'Charity-care cost / expenses','baddebt_pct':'Bad-debt cost / expenses','mcaid_short':'Medicaid shortfall / expenses','mcaid_rev':'Medicaid revenue share','ccr':'Cost-to-charge ratio','outpt_share':'Outpatient revenue share','log_epad':'Expense per adj. patient day (log)','mcaid_share':'Medicaid day share','mcare_share':'Medicare day share','occupancy':'Occupancy','log_beds':'Beds (log)','log_dis':'HRRP discharges (log)','ed':'Emergency dept.','own_ForProfit':'For-profit','own_Government':'Government','rural':'Rural','teach_major':'Major teaching','teach_minor':'Minor teaching','reg_NE':'Northeast','reg_MW':'Midwest','reg_W':'West','mort_better':'Mortality better','mort_worse':'Mortality worse','saf_better':'Safety better','saf_worse':'Safety worse','cmi':'Case mix index','wage_index':'Wage index','dsh_pct':'DSH patient %','rtb':'Resident-to-bed ratio','dual':'Dual-eligible share'}
NREP=1 if FAST else 5; B=4 if FAST else 30; NPERM=10 if FAST else 200
def ridge(): return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),RidgeCV(alphas=np.logspace(-1,3,20)))
def xgbm(): return xgb.XGBRegressor(n_estimators=300,learning_rate=.03,max_depth=3,subsample=.8,colsample_bytree=.8,min_child_weight=10,reg_lambda=5,n_jobs=4,verbosity=0)
def ebm(): return ExplainableBoostingRegressor(interactions=0,max_bins=32,outer_bags=4,random_state=0,n_jobs=2)
def nb(d,ratio=.25):
    k=len(d); se=np.sqrt((1/k+ratio)*d.var(ddof=1)); t=stats.t.ppf(.975,k-1); return [float(d.mean()),float(d.mean()-t*se),float(d.mean()+t*se),float(2*stats.t.sf(abs(d.mean()/se),k-1))]
def cv(D,y,X,mf,spl):
    o=[]
    for tr,te in spl:
        Xtr,Xte=X.iloc[tr],X.iloc[te]
        if mf is ebm: med=Xtr.median(); Xtr=Xtr.fillna(med); Xte=Xte.fillna(med)
        o.append(r2_score(y[te],mf().fit(Xtr,y[tr]).predict(Xte)))
    return np.array(o)
def zols(D,y,cols,fe=True,cluster=True,extra_df=None):
    Z=D[cols].copy(); Z=Z.fillna(Z.median()); Z=(Z-Z.mean())/Z.std()
    X=pd.concat([Z,pd.get_dummies(D.State,prefix='st',drop_first=True).astype(float)],axis=1) if fe else Z
    m=sm.OLS(y,sm.add_constant(X))
    return m.fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(D.State)[0]}) if cluster else m.fit(cov_type='HC3')
def rv(t,df):
    f=abs(t)/np.sqrt(df); r=.5*(np.sqrt(f**4+4*f**2)-f**2); fa=f-stats.t.ppf(.975,df-1)/np.sqrt(df-1); ra=.5*(np.sqrt(fa**4+4*fa**2)-fa**2) if fa>0 else 0.
    return float(r),float(ra)
def dml(D,y,dvar,ctrl_cols,reps):
    S=pd.get_dummies(D.State,prefix='st',drop_first=True).astype(float)
    C=pd.concat([D[ctrl_cols],S],axis=1); C=C.fillna(C.median())
    dv=D[dvar].fillna(D[dvar].median()).values; dv=(dv-dv.mean())/dv.std(); ths=[];ses=[]
    for r in range(reps):
        ry=np.zeros(len(D)); rd=np.zeros(len(D))
        for tr,te in KFold(5,shuffle=True,random_state=100+r).split(D):
            ry[te]=y[te]-xgbm().fit(C.iloc[tr],y[tr]).predict(C.iloc[te]); rd[te]=dv[te]-xgbm().fit(C.iloc[tr],dv[tr]).predict(C.iloc[te])
        th=np.sum(rd*ry)/np.sum(rd*rd); psi=(ry-th*rd)*rd; ses.append(np.sqrt(np.mean(psi**2)/np.mean(rd*rd)**2/len(D))); ths.append(th)
    th=float(np.median(ths)); se=float(np.median(np.sqrt(np.array(ses)**2+(np.array(ths)-th)**2)))
    return {'theta':th,'se':se,'lo':th-1.96*se,'hi':th+1.96*se,'p':float(2*stats.norm.sf(abs(th/se)))}
def analyse(D,wave):
    R={'n':len(D)}; y=D.mean_ERR.values; ALL=FIN+PAY+STR+QUAL
    ext=EXT+(['dual'] if 'dual' in D and D.dual.notna().mean()>.9 else []); R['ext_vars']=ext
    spl=list(RepeatedKFold(n_splits=5,n_repeats=NREP,random_state=1).split(D))
    S=pd.get_dummies(D.State,prefix='st',drop_first=True).astype(float); NOREG=[k for k in STR if not k.startswith('reg_')]
    # performance
    perf={}
    for nm,mf in [('Ridge',ridge),('XGBoost',xgbm),('EBM',ebm)]:
        s=cv(D,y,D[ALL],mf,spl if nm!='EBM' else spl[:min(10,len(spl))]); perf[nm]=[float(s.mean()),float(s.std())]
    R['perf']=perf; print(wave,'perf',perf,flush=True)
    # gains across specifications (ridge)
    specs={'Main':(D[STR+PAY+QUAL],D[ALL]),'+ IPPS controls':(D[STR+PAY+QUAL+ext],D[ALL+ext]),
           '+ state FE':(pd.concat([D[NOREG+PAY+QUAL],S],axis=1),pd.concat([D[NOREG+PAY+QUAL+FIN],S],axis=1)),
           '+ IPPS controls + state FE':(pd.concat([D[NOREG+PAY+QUAL+ext],S],axis=1),pd.concat([D[NOREG+PAY+QUAL+ext+FIN],S],axis=1))}
    g={}
    for k,(X0,X1) in specs.items():
        a=cv(D,y,X0,ridge,spl); b=cv(D,y,X1,ridge,spl); g[k]={'without':float(a.mean()),'with':float(b.mean()),'gain':nb(b-a)}
    a=cv(D,y,D[STR+PAY+QUAL+ext],xgbm,spl); b=cv(D,y,D[ALL+ext],xgbm,spl); g['+ IPPS controls (XGBoost)']={'without':float(a.mean()),'with':float(b.mean()),'gain':nb(b-a)}
    R['gain']=g; print(wave,'gain',{k:[round(v['without'],3),round(v['with'],3),[round(x,3) for x in v['gain'][:3]]] for k,v in g.items()},flush=True)
    # holdout
    tr,te=train_test_split(np.arange(len(D)),test_size=.25,random_state=2026); ho={}
    for nm,mf,cols in [('Ridge',ridge,ALL+ext),('Ridge without financial',ridge,STR+PAY+QUAL+ext),('XGBoost',xgbm,ALL+ext),('EBM',ebm,ALL+ext)]:
        Xtr,Xte=D[cols].iloc[tr],D[cols].iloc[te]
        if mf is ebm: med=Xtr.median(); Xtr=Xtr.fillna(med); Xte=Xte.fillna(med)
        p=mf().fit(Xtr,y[tr]).predict(Xte); ho[nm]={'r2':float(r2_score(y[te],p)),'mae':float(mean_absolute_error(y[te],p))}
    yc=(y>1).astype(int); lg=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegressionCV(max_iter=3000)).fit(D[ALL+ext].iloc[tr],yc[tr])
    ho['auc']=float(roc_auc_score(yc[te],lg.predict_proba(D[ALL+ext].iloc[te])[:,1])); ho['n_test']=len(te); R['holdout']=ho; print(wave,'holdout',ho,flush=True)
    # OLS: main (HC3), fully adjusted (IPPS + state FE, clustered)
    o1=zols(D,y,ALL,fe=False,cluster=False); o2=zols(D,y,[c for c in ALL if not c.startswith('reg_')]+ext,fe=True,cluster=True)
    o2h=zols(D,y,[c for c in ALL if not c.startswith('reg_')]+ext,fe=True,cluster=False)
    R['ols_main']={k:[float(o1.params[k]),float(o1.bse[k]),float(o1.pvalues[k])] for k in ALL}
    R['ols_adj']={k:[float(o2.params[k]),float(o2.bse[k]),float(o2.pvalues[k])] for k in [c for c in ALL if not c.startswith('reg_')]+ext}
    R['ols_r2']=[float(o1.rsquared),float(o2.rsquared)]
    R['rv']={k:rv(o2h.tvalues[k],o2h.df_resid) for k in KEY}; R['partial_r2_max_obs']=float(max((o2h.tvalues[k]**2/(o2h.tvalues[k]**2+o2h.df_resid)) for k in [c for c in ALL if not c.startswith('reg_') and c not in FIN]+ext))
    fin_idx=[list(o1.params.index).index(k) for k in FIN]; R['wald_fin_p']=float(o1.wald_test(np.eye(len(o1.params))[fin_idx],scalar=True).pvalue)
    # DML
    ctrl=lambda d:[c for c in ALL if c!=d and not c.startswith('reg_')]+ext
    R['dml']={k:dml(D,y,k,ctrl(k),NREP) for k in KEY}; print(wave,'dml',{k:round(v['theta'],4) for k,v in R['dml'].items()},flush=True)
    # SHAP + EBM importance + stability
    X=D[ALL+ext]; mx=xgbm().fit(X,y); sv=shap.TreeExplainer(mx).shap_values(X); imp=pd.Series(np.abs(sv).mean(0),X.columns)
    me=ebm().fit(X.fillna(X.median()),y); gl=me.explain_global().data(); ie=pd.Series(dict(zip(gl['names'],gl['scores'])))[X.columns]
    blk={'Financial':FIN,'Payer/utilisation':PAY,'Structure/geography':STR,'Quality':QUAL,'IPPS controls':ext}
    R['imp_shap']=imp.to_dict(); R['imp_ebm']=ie.to_dict(); R['block_shap']={b:float(imp[c].sum()/imp.sum()) for b,c in blk.items()}; R['spearman_shap_ebm']=float(stats.spearmanr(imp,ie)[0])
    rng=np.random.default_rng(0); rs=[]
    for b in range(B):
        ix=rng.integers(0,len(D),len(D)); rs.append(np.abs(shap.TreeExplainer(xgbm().fit(X.iloc[ix],y[ix])).shap_values(X.iloc[ix])).mean(0))
    rs=np.array(rs); ranks=np.argsort(np.argsort(-rs,axis=1),axis=1); ref=np.argsort(np.argsort(-rs.mean(0)))
    R['stab_tau']=float(np.mean([stats.kendalltau(r,ref)[0] for r in ranks])); R['rank_ci']={c:[float(np.percentile(ranks[:,i]+1,2.5)),float(np.percentile(ranks[:,i]+1,97.5))] for i,c in enumerate(X.columns)}
    R['block_boot']={b:[float(np.percentile(rs[:,[list(X.columns).index(k) for k in c]].sum(1)/rs.sum(1),q)) for q in (2.5,50,97.5)] for b,c in blk.items()}
    # shapes + knot tests for 4 key vars
    def bp(xv,yv):
        best=(1e18,None,None)
        for t in np.quantile(xv,np.linspace(.1,.9,33)):
            Xd=np.c_[np.ones_like(xv),xv,np.maximum(xv-t,0)]; b_=np.linalg.lstsq(Xd,yv,rcond=None)[0]; s_=((yv-Xd@b_)**2).sum()
            if s_<best[0]: best=(s_,t,b_)
        return best
    tp={}; shapes={}
    for f in ['log_epad','outpt_share','mcaid_rev','ccr']:
        ok=D[f].notna().values; xv=D[f].values[ok]; yv=y[ok]; s0,t0,b0=bp(xv,yv); Xd=np.c_[np.ones_like(xv),xv]; b1=np.linalg.lstsq(Xd,yv,rcond=None)[0]; sl=((yv-Xd@b1)**2).sum(); gain=1-s0/sl
        res=yv-Xd@b1; fit=Xd@b1; pg=[]
        for _ in range(NPERM):
            yp=fit+rng.permutation(res); b2=np.linalg.lstsq(Xd,yp,rcond=None)[0]; pg.append(1-bp(xv,yp)[0]/((yp-Xd@b2)**2).sum())
        tp[f]={'knot':float(t0),'slopes':[float(b0[1]),float(b0[1]+b0[2])],'gain_pct':float(100*gain),'p':float((np.sum(np.array(pg)>=gain)+1)/(NPERM+1))}
        grid=np.linspace(D[f].quantile(.02),D[f].quantile(.98),60); ys=[]
        for b in range(B):
            ix=rng.integers(0,len(D),len(D)); Xb=X.iloc[ix]; d_=ebm().fit(Xb.fillna(Xb.median()),y[ix]).explain_global().data(list(X.columns).index(f))
            ed=np.array(d_['names'],dtype=float); sc=np.array(d_['scores'],dtype=float); ys.append(sc[np.clip(np.searchsorted(ed,grid,side='right')-1,0,len(sc)-1)])
        ys=np.array(ys); shapes[f]={'grid':grid.tolist(),'mu':ys.mean(0).tolist(),'lo':np.percentile(ys,2.5,axis=0).tolist(),'hi':np.percentile(ys,97.5,axis=0).tolist()}
    ps=sorted([(v['p'],k) for k,v in tp.items()]); run=0
    for i,(p_,k) in enumerate(ps): run=max(run,min(1,p_*(len(ps)-i))); tp[k]['holm']=run
    R['tipping']=tp; R['shapes']=shapes
    # effect sizes: IQR contrasts from adjusted OLS
    R['iqr_effect']={k:float(o2.params[k]*(D[k].quantile(.75)-D[k].quantile(.25))/D[k].std()) for k in KEY}
    R['rho']={k:list(map(float,stats.spearmanr(D[k],y,nan_policy='omit'))) for k in FIN}
    R['sv']=sv; R['X']=X
    return R
out={}
for wave,f in [(2019,'wave2019.csv'),(2021,'wave2021.csv')]:
    D=pd.read_csv(f,dtype={'ccn':str}); out[wave]=analyse(D,wave)
# ---- 2019 extras: penalty outcome, multilevel condition model, subgroups
D=pd.read_csv('wave2019.csv',dtype={'ccn':str}); ALL=FIN+PAY+STR+QUAL; ext=EXT+['dual']
yp=D.penalty_pct.values; spl=list(RepeatedKFold(n_splits=5,n_repeats=NREP,random_state=1).split(D))
a=cv(D,yp,D[STR+PAY+QUAL+ext],ridge,spl); b=cv(D,yp,D[ALL+ext],ridge,spl)
op=zols(D,yp,[c for c in ALL if not c.startswith('reg_')]+ext,fe=True,cluster=True)
anyp=(yp>0).astype(int)
out['penalty']={'mean':float(yp.mean()),'share_penalised':float(anyp.mean()),'r2_without':float(a.mean()),'r2_with':float(b.mean()),'gain':nb(b-a),
  'ols':{k:[float(op.params[k]),float(op.pvalues[k])] for k in KEY},'iqr':{k:float(op.params[k]*(D[k].quantile(.75)-D[k].quantile(.25))/D[k].std()) for k in KEY}}
print('penalty',out['penalty'],flush=True)
L=pd.read_csv('long_outcome_fy2022.csv',dtype={'ccn':str}).merge(D,on='ccn')
cols=[c for c in ALL if not c.startswith('reg_')]+ext
Z=L[cols].copy(); Z=Z.fillna(Z.median()); Z=(Z-Z.mean())/Z.std(); Z.columns=['z_'+c for c in cols]
L2=pd.concat([L[['ccn','cond','ERR','State']].reset_index(drop=True),Z.reset_index(drop=True)],axis=1)
form='ERR ~ C(cond) + C(State) + '+' + '.join(Z.columns)
ml=smf.mixedlm(form,L2,groups=L2['ccn']).fit(reml=True)
out['multilevel']={'n_obs':int(len(L2)),'n_hosp':int(L2.ccn.nunique()),'coef':{k:[float(ml.params['z_'+k]),float(ml.bse['z_'+k]),float(ml.pvalues['z_'+k])] for k in KEY},'icc':float(ml.cov_re.iloc[0,0]/(ml.cov_re.iloc[0,0]+ml.scale))}
print('multilevel',out['multilevel'],flush=True)
sub={}
D['safety']=(D.dsh_pct>=D.dsh_pct.quantile(.75)).astype(int)
for lab,m in [('All',np.ones(len(D),bool)),('High DSH % (top quartile)',D.safety==1),('Other',D.safety==0),('Non-profit',D.own=='Nonprofit'),('For-profit',D.own=='ForProfit'),('Government',D.own=='Government'),('Rural',D.rural==1),('Urban',D.rural==0),('Major teaching',D.rtb>=.25),('Non-teaching',D.rtb.fillna(0)==0)]:
    S_=D[m]; sub[lab]={'n':int(m.sum())}
    for k in ['log_epad','outpt_share','mcaid_rev','op_margin']:
        z=S_[[k,'mean_ERR']].dropna(); r,p=stats.spearmanr(z[k],z.mean_ERR); sub[lab][k]=[float(r),float(p)]
out['subgroups']=sub
# ---- panel: change 2019->2021 finance vs change FY2022->FY2026 ERR
A_=pd.read_csv('wave2019.csv',dtype={'ccn':str}); B_=pd.read_csv('wave2021.csv',dtype={'ccn':str})
P=A_.merge(B_,on='ccn',suffixes=('_a','_b'))
dv=['log_epad','outpt_share','mcaid_rev','op_margin','ccr','baddebt_pct','charity_pct','occupancy','log_beds','mcaid_share','mcare_share','cmi','wage_index','dsh_pct']
Q=pd.DataFrame({'dERR':P.mean_ERR_b-P.mean_ERR_a,'ERR_a':P.mean_ERR_a,'State':P.State_a})
for k in dv: Q['d_'+k]=P[k+'_b']-P[k+'_a']
for k in ['log_epad','outpt_share','mcaid_rev','op_margin']: Q['lvl_'+k]=P[k+'_a']
Q=Q.replace([np.inf,-np.inf],np.nan)
for c in [c for c in Q.columns if c.startswith('d_')]:
    lo,hi=Q[c].quantile([.01,.99]); Q[c]=Q[c].clip(lo,hi)
Q=Q.dropna(subset=['dERR'])
pcols=['d_'+k for k in dv]
Zp=Q[pcols].fillna(Q[pcols].median()); Zp=(Zp-Zp.mean())/Zp.std()
fd=sm.OLS(Q.dERR.values,sm.add_constant(pd.concat([Zp,pd.get_dummies(Q.State,drop_first=True).astype(float)],axis=1))).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(Q.State)[0]})
# lagged: does 2019 finance predict FY2026 ERR given FY2022 ERR?
lagc=['log_epad_a','outpt_share_a','mcaid_rev_a','op_margin_a','ccr_a','baddebt_pct_a','charity_pct_a','cmi_a','wage_index_a','dsh_pct_a','log_beds_a','log_dis_a']
Zl=P[lagc].fillna(P[lagc].median()); Zl=(Zl-Zl.mean())/Zl.std(); Zl['ERR_fy2022']=(P.mean_ERR_a-P.mean_ERR_a.mean())/P.mean_ERR_a.std()
lag=sm.OLS(P.mean_ERR_b.values,sm.add_constant(pd.concat([Zl,pd.get_dummies(P.State_a,drop_first=True).astype(float)],axis=1))).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(P.State_a)[0]})
out['panel']={'n':int(len(Q)),'corr_ERR_waves':float(stats.pearsonr(P.mean_ERR_a,P.mean_ERR_b)[0]),'fd':{k:[float(fd.params['d_'+k]),float(fd.bse['d_'+k]),float(fd.pvalues['d_'+k])] for k in ['log_epad','outpt_share','mcaid_rev','op_margin','ccr','baddebt_pct','charity_pct']},
  'fd_r2':float(fd.rsquared),'lag':{k:[float(lag.params[k+'_a']),float(lag.bse[k+'_a']),float(lag.pvalues[k+'_a'])] for k in ['log_epad','outpt_share','mcaid_rev','op_margin','ccr','baddebt_pct','charity_pct']},'lag_err':float(lag.params['ERR_fy2022']),
  'sd_change':{k:float(Q['d_'+k].std()) for k in ['log_epad','outpt_share','mcaid_rev','op_margin']}}
print('panel',out['panel'],flush=True)
# ---- practical significance using FY2026 expected rates
Lb=pd.read_csv('long_outcome_fy2026.csv',dtype={'ccn':str}); er=float(np.average(Lb.exp.dropna(),weights=Lb.loc[Lb.exp.notna(),'dis'].fillna(1)))/100
out['expected_rate']=er
# ---- figures
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
C1,C2,C3='#1f4e79','#b5651d','#7f7f7f'
# Fig: replication forest (DML) both waves
fig,ax=plt.subplots(figsize=(6.8,3.9)); yk=np.arange(len(KEY))[::-1]
for j,(w_,col,off,lab) in enumerate([(2019,C1,.15,'FY2019 finances → FY2022 ERR (n=%d)'%out[2019]['n']),(2021,C2,-.15,'FY2021 finances → FY2026 ERR (n=%d)'%out[2021]['n'])]):
    d_=out[w_]['dml']; ax.errorbar([d_[k]['theta'] for k in KEY],yk+off,xerr=[[d_[k]['theta']-d_[k]['lo'] for k in KEY],[d_[k]['hi']-d_[k]['theta'] for k in KEY]],fmt='o',color=col,capsize=3,ms=5,label=lab)
ax.axvline(0,color=C3,lw=.8); ax.set_yticks(yk); ax.set_yticklabels([NAMES[k] for k in KEY]); ax.set_xlabel('Change in ERR per 1 SD (double ML, 95% CI)')
ax.legend(frameon=False,fontsize=7.5,loc='upper center',bbox_to_anchor=(.45,1.17),ncol=1); plt.tight_layout(); plt.savefig('fig_replication.png',dpi=200); plt.close()
# Fig: gains both waves
labs=list(out[2019]['gain'].keys())[:4]; yp_=np.arange(len(labs))[::-1]
fig,ax=plt.subplots(figsize=(6.6,3.2))
for w_,col,off in [(2019,C1,.13),(2021,C2,-.13)]:
    gg=[out[w_]['gain'][l]['gain'] for l in labs]; ax.errorbar([v[0] for v in gg],yp_+off,xerr=[[v[0]-v[1] for v in gg],[v[2]-v[0] for v in gg]],fmt='o',color=col,capsize=3,ms=5,label=f'Wave {w_}')
ax.axvline(0,color=C3,lw=.8); ax.set_yticks(yp_); ax.set_yticklabels(labs); ax.set_xlabel('Gain in CV $R^2$ from financial block (95% CI)'); ax.legend(frameon=False,fontsize=8)
plt.tight_layout(); plt.savefig('fig_gain_waves.png',dpi=200); plt.close()
# Fig: importance 2019
R=out[2019]; imp=pd.Series(R['imp_shap']); top=imp.sort_values(ascending=False).index[:18][::-1]
fb={k:b for b,c in {'Financial':FIN,'Payer/utilisation':PAY,'Structure/geography':STR,'Quality':QUAL,'IPPS controls':R['ext_vars']}.items() for k in c}
BC={'Financial':C1,'Payer/utilisation':'#6a9f58','Structure/geography':'#9a9a9a','Quality':C2,'IPPS controls':'#7a2a47'}
fig,ax=plt.subplots(1,2,figsize=(9.6,5.4),sharey=True); ie=pd.Series(R['imp_ebm'])
ax[0].barh([NAMES[k] for k in top],imp[top],color=[BC[fb[k]] for k in top]); ax[0].set_title('XGBoost: mean |SHAP|',fontsize=10); ax[0].set_xlabel('ERR units')
ax[1].barh([NAMES[k] for k in top],ie[top],color=[BC[fb[k]] for k in top]); ax[1].set_title('EBM: mean |term contribution|',fontsize=10); ax[1].set_xlabel('ERR units')
from matplotlib.patches import Patch
ax[1].legend(handles=[Patch(color=v,label=k) for k,v in BC.items()],frameon=False,fontsize=8,loc='lower right'); plt.tight_layout(); plt.savefig('fig_importance_2019.png',dpi=200); plt.close()
shap.summary_plot(R['sv'],R['X'].rename(columns=NAMES),show=False,max_display=15,plot_size=(6.4,5.2)); plt.tight_layout(); plt.savefig('fig_beeswarm_2019.png',dpi=200); plt.close()
# Fig: shapes both waves
fig,axs=plt.subplots(2,2,figsize=(9,6.2))
for a_,f in zip(axs.ravel(),['log_epad','outpt_share','mcaid_rev','ccr']):
    for w_,col in [(2019,C1),(2021,C2)]:
        s_=out[w_]['shapes'][f]; a_.fill_between(s_['grid'],s_['lo'],s_['hi'],color=col,alpha=.15,lw=0); a_.plot(s_['grid'],s_['mu'],color=col,lw=1.8,label=f'Wave {w_}')
    a_.axhline(0,color=C3,lw=.6); a_.set_xlabel(NAMES[f]); a_.set_ylabel('EBM effect on ERR')
axs[0,0].legend(frameon=False,fontsize=8); plt.tight_layout(); plt.savefig('fig_shapes_waves.png',dpi=200); plt.close()
# Fig: panel FD + lag
fig,ax=plt.subplots(figsize=(6.6,3.6)); kk=['log_epad','outpt_share','mcaid_rev','op_margin','ccr','baddebt_pct','charity_pct']; yk=np.arange(len(kk))[::-1]
for key,col,off,lab in [('fd',C1,.13,'Within-hospital change (first differences)'),('lag',C2,-.13,'2019 level → FY2026 ERR, given FY2022 ERR')]:
    v=out['panel'][key]; ax.errorbar([v[k][0] for k in kk],yk+off,xerr=[[1.96*v[k][1] for k in kk]]*2,fmt='o',color=col,capsize=3,ms=5,label=lab)
ax.axvline(0,color=C3,lw=.8); ax.set_yticks(yk); ax.set_yticklabels([NAMES[k] for k in kk]); ax.set_xlabel('Change in ERR per 1 SD (95% CI, state-clustered)')
ax.legend(frameon=False,fontsize=7.5,loc='upper center',bbox_to_anchor=(.45,1.2)); plt.tight_layout(); plt.savefig('fig_panel.png',dpi=200); plt.close()
for w_ in (2019,2021): out[w_].pop('sv'); out[w_].pop('X')
json.dump(out,open('results_v6.json','w'),indent=1,default=float); print('DONE')
