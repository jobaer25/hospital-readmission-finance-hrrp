import pandas as pd, numpy as np, json, warnings, itertools, os, matplotlib; matplotlib.use('Agg'); warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt, statsmodels.api as sm, xgboost as xgb
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error
from interpret.glassbox import ExplainableBoostingRegressor
DATA=os.environ.get('DATA','../data/readmission_finance_dataset.csv')
M=pd.read_csv(DATA,dtype={'ccn':str})
FIN=['op_margin','nonop_share','charity_pct','baddebt_pct','mcaid_short','mcaid_rev','ccr','outpt_share','log_epad']
PAY=['mcaid_share','mcare_share','occupancy']; STR=['log_beds','log_dis','ed','own_ForProfit','own_Government','rural','teach_major','teach_minor','reg_NE','reg_MW','reg_W']; QUAL=['mort_better','mort_worse','saf_better','saf_worse']
EXT=['cmi','wage_index','dsh_pct','rtb']
def ridge(): return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),RidgeCV(alphas=np.logspace(-1,3,20)))
def xgbm(): return xgb.XGBRegressor(n_estimators=300,learning_rate=.03,max_depth=3,subsample=.8,colsample_bytree=.8,min_child_weight=10,reg_lambda=5,n_jobs=4,verbosity=0)
def ebm(): return ExplainableBoostingRegressor(interactions=0,max_bins=32,outer_bags=4,random_state=0,n_jobs=2)
R={}
A=M[M.wave==2019].reset_index(drop=True); B=M[M.wave==2021].reset_index(drop=True)
# ---------- 1. temporal external validation
tv={}
for lab,tr,te in [('Train 2019 -> test 2021',A,B),('Train 2021 -> test 2019',B,A)]:
    r={}
    for nm,mf in [('Ridge',ridge),('XGBoost',xgbm),('EBM',ebm)]:
        for blk,cols in [('full',STR+PAY+QUAL+EXT+FIN),('no_fin',STR+PAY+QUAL+EXT)]:
            Xtr,Xte=tr[cols],te[cols]
            if mf is ebm: med=Xtr.median(); Xtr=Xtr.fillna(med); Xte=Xte.fillna(med)
            p=mf().fit(Xtr,tr.mean_ERR).predict(Xte)
            r[f'{nm}|{blk}']={'r2':float(r2_score(te.mean_ERR,p)),'mae':float(mean_absolute_error(te.mean_ERR,p)),'corr':float(np.corrcoef(te.mean_ERR,p)[0,1])}
    # hospitals not in training wave only
    new=~te.ccn.isin(tr.ccn)
    if new.sum()>50:
        p=ridge().fit(tr[STR+PAY+QUAL+EXT+FIN],tr.mean_ERR).predict(te.loc[new,STR+PAY+QUAL+EXT+FIN]); r['Ridge|full|new_hospitals']={'n':int(new.sum()),'r2':float(r2_score(te.mean_ERR[new],p))}
    tv[lab]=r; print(lab,{k:round(v['r2'],3) for k,v in r.items()},flush=True)
R['temporal']=tv
# ---------- 2. leave-one-region-out (wave 2019)
A['region']=np.select([A.reg_NE==1,A.reg_MW==1,A.reg_W==1],['Northeast','Midwest','West'],'South')
lo={}
cols_full=[c for c in STR+PAY+QUAL+EXT+FIN+['dual'] if not c.startswith('reg_')]; cols_nf=[c for c in cols_full if c not in FIN]
for reg in ['Northeast','Midwest','South','West']:
    tr=A[A.region!=reg]; te=A[A.region==reg]; r={'n':int(len(te))}
    for nm,mf in [('Ridge',ridge),('XGBoost',xgbm)]:
        for blk,cols in [('full',cols_full),('no_fin',cols_nf)]:
            r[f'{nm}|{blk}']=float(r2_score(te.mean_ERR,mf().fit(tr[cols],tr.mean_ERR).predict(te[cols])))
    lo[reg]=r; print(reg,{k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
R['loro']=lo
# ---------- 3. specification curve
KEYV=['outpt_share','log_epad','mcaid_rev','op_margin']
def ols(D,cols,fe,w):
    Z=D[cols].fillna(D[cols].median()); Z=(Z-Z.mean())/Z.std(); Z=Z.loc[:,Z.std()>0]
    X=pd.concat([Z,pd.get_dummies(D.State,prefix='st',drop_first=True).astype(float)],axis=1) if fe else Z
    m=sm.WLS(D.mean_ERR.values,sm.add_constant(X),weights=w) if w is not None else sm.OLS(D.mean_ERR.values,sm.add_constant(X))
    return m.fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(D.State)[0]})
sc=[]
for wave,D0 in [(2019,A),(2021,B)]:
    ext=EXT+(['dual'] if wave==2019 else [])
    for ipps,fe,qual,pay,wt,samp in itertools.product([0,1],[0,1],[0,1],[0,1],['none','sqrt'],['all','4+']):
        D=D0 if samp=='all' else D0[D0.n_cond>=4].reset_index(drop=True)
        base=[c for c in STR if not (fe and c.startswith('reg_'))]+(PAY if pay else [])+(QUAL if qual else [])+(ext if ipps else [])
        f=ols(D,FIN+base,fe,np.sqrt(D.hrrp_dis.values) if wt=='sqrt' else None)
        for k in KEYV: sc.append({'wave':wave,'var':k,'ipps':ipps,'fe':fe,'qual':qual,'pay':pay,'wt':wt,'samp':samp,'coef':float(f.params[k]),'se':float(f.bse[k]),'p':float(f.pvalues[k])})
S=pd.DataFrame(sc); S.to_csv('spec_curve.csv',index=False)
summ={}
for (w,k),g in S.groupby(['wave','var']):
    summ[f'{w}|{k}']={'n':len(g),'median':float(g.coef.median()),'min':float(g.coef.min()),'max':float(g.coef.max()),'share_neg':float((g.coef<0).mean()),'share_sig_neg':float(((g.coef<0)&(g.p<.05)).mean()),'share_sig_pos':float(((g.coef>0)&(g.p<.05)).mean()),
       'median_full':float(g[(g.ipps==1)&(g.fe==1)].coef.median()),'median_noipps':float(g[g.ipps==0].coef.median())}
R['spec']=summ; print(pd.DataFrame(summ).T.round(4).to_string(),flush=True)
# figure: spec curve for 4 vars x 2 waves
plt.rcParams.update({'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False})
NAMES={'outpt_share':'Outpatient revenue share','log_epad':'Expense per adj. patient day','mcaid_rev':'Medicaid revenue share','op_margin':'Operating margin'}
fig,axs=plt.subplots(2,4,figsize=(12,5.4),sharey=True)
for i,w in enumerate([2019,2021]):
    for j,k in enumerate(KEYV):
        g=S[(S.wave==w)&(S['var']==k)].sort_values('coef').reset_index(drop=True); a=axs[i,j]
        col=np.where(g.p<.05,np.where(g.ipps==1,'#1f4e79','#7fa6c9'),'#bbbbbb')
        a.errorbar(np.arange(len(g)),g.coef,yerr=1.96*g.se,fmt='none',ecolor='#dddddd',lw=.6); a.scatter(np.arange(len(g)),g.coef,c=col,s=9,zorder=3)
        a.axhline(0,color='#888',lw=.7); a.set_xticks([])
        if i==0: a.set_title(NAMES[k],fontsize=9)
        if j==0: a.set_ylabel(f'Wave {w}\nERR per 1 SD')
        if i==1: a.set_xlabel('64 specifications (sorted)')
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([],[],marker='o',ls='',color='#1f4e79',label='p<0.05, with patient-risk controls'),Line2D([],[],marker='o',ls='',color='#7fa6c9',label='p<0.05, without'),Line2D([],[],marker='o',ls='',color='#bbbbbb',label='not significant')],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.02))
plt.tight_layout(rect=[0,0,1,.95]); plt.savefig('fig_speccurve.png',dpi=200); plt.close()
# figure: validation
fig,ax=plt.subplots(1,2,figsize=(10,3.4))
labs=['Ridge','XGBoost','EBM']; x=np.arange(3)
for j,(lab,col) in enumerate([('Train 2019 -> test 2021','#1f4e79'),('Train 2021 -> test 2019','#b5651d')]):
    ax[0].bar(x+j*.38-.19,[tv[lab][f'{m}|full']['r2'] for m in labs],width=.36,color=col,label=lab.replace('->','→'))
    ax[0].scatter(x+j*.38-.19,[tv[lab][f'{m}|no_fin']['r2'] for m in labs],color='white',edgecolor='k',zorder=3,s=22,label='without financial' if j==0 else None)
ax[0].set_xticks(x); ax[0].set_xticklabels(labs); ax[0].set_ylabel('$R^2$ in other wave'); ax[0].legend(frameon=False,fontsize=7.5); ax[0].set_title('A. Temporal validation',loc='left',fontsize=9.5)
regs=['Northeast','Midwest','South','West']; x=np.arange(4)
for j,(m,col) in enumerate([('Ridge','#1f4e79'),('XGBoost','#b5651d')]):
    ax[1].bar(x+j*.38-.19,[lo[r][f'{m}|full'] for r in regs],width=.36,color=col,label=m)
    ax[1].scatter(x+j*.38-.19,[lo[r][f'{m}|no_fin'] for r in regs],color='white',edgecolor='k',zorder=3,s=22,label='without financial' if j==0 else None)
ax[1].set_xticks(x); ax[1].set_xticklabels([f'{r}\n(n={lo[r]["n"]})' for r in regs]); ax[1].set_ylabel('$R^2$ in held-out region'); ax[1].axhline(0,color='#888',lw=.6); ax[1].legend(frameon=False,fontsize=7.5); ax[1].set_title('B. Leave-one-region-out (Wave 2019)',loc='left',fontsize=9.5)
plt.tight_layout(); plt.savefig('fig_validation.png',dpi=200); plt.close()
json.dump(R,open('results_v8.json','w'),indent=1); print('DONE')
