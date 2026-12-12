# Panel + Medicaid-expansion analysis. Input: panel_hospital_fy.csv (+ Hospital_General_Information.csv). Output: panel_results.json + figures.
import pandas as pd, numpy as np, json, warnings, sys; warnings.filterwarnings('ignore')
import pyfixest as pf, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
FAST='--fast' in sys.argv
PANEL_CSV=globals().get('PANEL_CSV','readmission_panel_dataset.csv'); NB=199 if FAST else 1999
P=pd.read_csv(PANEL_CSV,dtype={'ccn':str})
P['penalized']=(P.pay_adj<1).astype(float)
FYS=sorted(P.fy.unique()); P['t']=P.fy.map({f:i for i,f in enumerate(FYS)})
R={'n_obs':int(len(P)),'n_hosp':int(P.ccn.nunique()),'fys':[int(f) for f in FYS],'n_by_fy':P.groupby('fy').size().astype(int).to_dict(),
   'groups':P.groupby('group').ccn.nunique().astype(int).to_dict(),'states_by_group':{g:sorted(P[P.group==g].State.unique().tolist()) for g in ['late','never']}}
FIN=['op_margin','nonop_share','charity_pct','baddebt_pct','mcaid_short','mcaid_rev','ccr','outpt_share','log_epad']
TV=['log_beds','occupancy','mcare_share','mcaid_share','log_dis','ir_bed']
RISK=['log_cmi','wage_index','dual','dsh_pct','rtb']   # case mix, local wages, dual-eligible share, DSH share, teaching (IPPS impact files and HRRP files)
SD={v:float(P[v].std()) for v in FIN+TV+RISK+['unc_pct','mean_ERR']}; R['sd']=SD

# ---------- wild cluster restricted bootstrap (Webb weights) for one coefficient after two-way FE ----------
def demean(df,cols,fes,it=200,tol=1e-10):
    X=df[cols].to_numpy(float).copy(); g=[pd.factorize(df[f])[0] for f in fes]
    for _ in range(it):
        old=X.copy()
        for gi in g:
            s=np.zeros((gi.max()+1,X.shape[1])); np.add.at(s,gi,X); n=np.bincount(gi)[:,None]; X-=(s/n)[gi]
        if np.abs(X-old).max()<tol: break
    return X
def wcr(df,y,x,ctrl,fes,cl,B=NB,seed=1):
    d=df.dropna(subset=[y,x]+ctrl).copy()
    M=demean(d,[y,x]+ctrl,fes); Y=M[:,0]; Xa=M[:,1:]; Z=M[:,2:]
    b=np.linalg.lstsq(Xa,Y,rcond=None)[0]
    def tstat(Yv,bnull=None):
        bb=np.linalg.lstsq(Xa,Yv,rcond=None)[0]; e=Yv-Xa@bb
        XtXi=np.linalg.inv(Xa.T@Xa); cid=pd.factorize(d[cl])[0]; G=cid.max()+1
        S=np.zeros((G,Xa.shape[1])); np.add.at(S,cid,Xa*e[:,None]); V=XtXi@(S.T@S)@XtXi*G/(G-1)
        return bb[0],np.sqrt(V[0,0])
    b0,se0=tstat(Y); t0=b0/se0
    # restricted residuals (impose b_x=0)
    if Z.shape[1]: g=np.linalg.lstsq(Z,Y,rcond=None)[0]; fit=Z@g
    else: fit=np.zeros_like(Y)
    u=Y-fit; cid=pd.factorize(d[cl])[0]; G=cid.max()+1; rng=np.random.default_rng(seed)
    W=np.array([-np.sqrt(1.5),-1,-np.sqrt(.5),np.sqrt(.5),1,np.sqrt(1.5)]); ts=[]
    for _ in range(B):
        v=rng.choice(W,G)[cid]; bb,se=tstat(fit+u*v); ts.append(bb/se)
    p=float(np.mean(np.abs(ts)>=abs(t0)))
    return {'b':float(b0),'se':float(se0),'p_wild':p,'G':int(G),'N':int(len(d))}

# ---------- 1. Within-hospital (two-way FE) associations ----------
def fe_table(D,label):
    Z=D.copy()
    for v in FIN: Z[v]=Z[v]/SD[v]
    out={}
    specs=[('pooled_basic','+'.join(FIN+TV),'State+fy'),('pooled_full','+'.join(FIN+TV+RISK),'State+fy'),('hospitalFE_full','+'.join(FIN+TV+RISK),'ccn+fy'),('hospitalFE_basic','+'.join(FIN+TV),'ccn+fy')]
    for nm,rhs,fe in specs:
        f=pf.feols(f'mean_ERR~{rhs}|{fe}',data=Z,vcov={'CRV1':'ccn'}); t=f.tidy()
        out[nm]={v:[float(t.loc[v,'Estimate']),float(t.loc[v,'2.5%']),float(t.loc[v,'97.5%']),float(t.loc[v,'Pr(>|t|)'])] for v in FIN}; out[nm]['N']=int(f._N)
    R['fe_'+label]=out
fe_table(P,'all')
fe_table(P[P.fy.isin([2019,2022,2025,2027])],'nonoverlap')
fe_table(P[P.fy!=2027],'no2027')
# within-hospital variance share (how much of ERR variation is within hospitals)
dm=P.mean_ERR-P.groupby('ccn').mean_ERR.transform('mean'); R['within_var_share']=float(dm.var()/P.mean_ERR.var())
for v in ['outpt_share','log_epad','op_margin','mcaid_share','unc_pct']:
    d=P[v]-P.groupby('ccn')[v].transform('mean'); R.setdefault('within_share_x',{})[v]=float(d.var()/P[v].var())

# ---------- 2. Medicaid expansion difference-in-differences ----------
S=P[P.group.isin(['late','never'])].copy()
base=S[S.post_share==0].groupby('ccn').unc_pct.mean(); S['base_unc']=S.ccn.map(base)
S['hi_unc']=(S.base_unc>S.base_unc.median()).astype(float); S['post_x_hi']=S.post_share*S.hi_unc
OUT=['unc_pct','charity_pct','baddebt_pct','mcaid_rev','mcaid_share','op_margin','outpt_share','log_epad','mean_ERR','ERR_HF','ERR_PN','ERR_AMI','ERR_COPD','penalty_pct','penalized']
R['did']={}
for y in OUT:
    f=pf.feols(f'{y}~post_share|ccn+fy',data=S,vcov={'CRV1':'State'}); t=f.tidy().loc['post_share']
    r={'b':float(t.Estimate),'se':float(t['Std. Error']),'lo':float(t['2.5%']),'hi':float(t['97.5%']),'p':float(t['Pr(>|t|)']),'N':int(f._N),
       'pre_mean':float(S.loc[(S.group=='late')&(S.post_share==0),y].mean())}
    r.update({'p_wild':wcr(S,y,'post_share',[],['ccn','fy'],'State')['p_wild']}); R['did'][y]=r; print('DiD',y,{k:round(v,4) for k,v in r.items()})
# robustness for ERR and uncompensated care
rob={}
def did(D,y,extra=''):
    f=pf.feols(f'{y}~post_share{extra}|ccn+fy',data=D,vcov={'CRV1':'State'}); t=f.tidy().loc['post_share']; return [float(t.Estimate),float(t['2.5%']),float(t['97.5%']),float(t['Pr(>|t|)']),int(f._N)]
A=P.copy(); A=A[~((A.group=='early')&(A.post_share==1)&(A.groupby('ccn').post_share.transform('min')==1))]  # add early expanders with in-panel variation (AK IN PA MT LA)
for y in ['unc_pct','mean_ERR']:
    rob[y]={'main':did(S,y),'add_2015_16_expanders':did(A,y),'drop_FY2027':did(S[S.fy!=2027],y),
            'with_controls':did(S,y,'+log_beds+occupancy+mcare_share+log_dis'),'with_risk_controls':did(S,y,'+log_beds+occupancy+mcare_share+log_dis+log_cmi+wage_index+dual'),'cover_full':did(S[S.cover>=0.9],y),
            'balanced':did(S[S.groupby('ccn').fy.transform('count')==len(FYS)],y)}
R['did_robust']=rob
# exposure heterogeneity (hospitals with high baseline uncompensated care)
f=pf.feols('mean_ERR~post_share+post_x_hi|ccn+fy',data=S,vcov={'CRV1':'State'}); t=f.tidy()
f2=pf.feols('unc_pct~post_share+post_x_hi|ccn+fy',data=S,vcov={'CRV1':'State'}); t2=f2.tidy()
R['did_hetero_wild']={'ERR_post_x_hi':wcr(S,'mean_ERR','post_x_hi',['post_share'],['ccn','fy'],'State'),'unc_post_x_hi':wcr(S,'unc_pct','post_x_hi',['post_share'],['ccn','fy'],'State')}
R['did_hetero']={'ERR':{k:[float(t.loc[k,'Estimate']),float(t.loc[k,'Pr(>|t|)'])] for k in ['post_share','post_x_hi']},
                 'unc':{k:[float(t2.loc[k,'Estimate']),float(t2.loc[k,'Pr(>|t|)'])] for k in ['post_share','post_x_hi']}}
# IV: uncompensated care -> ERR, instrument = expansion exposure (and exposure x high baseline)
iv={}
for endo in ['unc_pct','mcaid_rev']:
    f=pf.feols(f'mean_ERR~1|ccn+fy|{endo}~post_share+post_x_hi',data=S,vcov={'CRV1':'State'}); t=f.tidy().loc[endo]
    fs=pf.feols(f'{endo}~post_share+post_x_hi|ccn+fy',data=S,vcov={'CRV1':'State'}); 
    tt=fs.tidy(); bb=tt['Estimate'].to_numpy(); Ffs=float(bb@np.linalg.solve(np.asarray(fs._vcov),bb)/len(bb))
    sd=SD[endo]; iv[endo]={'b_per_SD':float(t.Estimate*sd),'lo_per_SD':float(t['2.5%']*sd),'hi_per_SD':float(t['97.5%']*sd),'p':float(t['Pr(>|t|)']),'firststage_F':Ffs,'N':int(f._N)}
R['iv']=iv; print('IV',iv)
# ---------- 3. Stacked event study ----------
fst=S[S.post_share>0].groupby('State').t.min(); S['first']=S.State.map(fst)   # first exposed HRRP cycle, defined at state level
coh=sorted(S.loc[S.group=='late','first'].dropna().unique()); st=[]
for c in coh:
    d=S[((S.group=='late')&(S['first']==c))|(S.group=='never')].copy(); d['k']=np.where(d.group=='late',d.t-c,np.nan); d['cohort']=c; st.append(d)
ST=pd.concat(st); ST['k']=ST.k.clip(-4,3); ST['ccn_c']=ST.ccn+'_'+ST.cohort.astype(str); ST['fy_c']=ST.fy.astype(str)+'_'+ST.cohort.astype(str)
K=[k for k in range(-4,4) if k!=-1]
for k in K: ST[f'e{k+4}']=(ST.k==k).astype(float)
ev={}
for y in ['unc_pct','mean_ERR']:
    f=pf.feols(f'{y}~'+'+'.join(f'e{k+4}' for k in K)+'|ccn_c+fy_c',data=ST,vcov={'CRV1':'State'}); t=f.tidy()
    ev[y]={int(k):[float(t.loc[f'e{k+4}','Estimate']),float(t.loc[f'e{k+4}','2.5%']),float(t.loc[f'e{k+4}','97.5%'])] for k in K}
    ev[y][-1]=[0.0,0.0,0.0]
    pre=[f'e{k+4}' for k in K if k<-1]; bh=t.loc[pre,'Estimate'].to_numpy(); Vf=pd.DataFrame(f._vcov,index=t.index,columns=t.index).loc[pre,pre].to_numpy()
    W=float(bh@np.linalg.solve(Vf,bh)); G=S.State.nunique(); ev[y+'_pretrend_p']=float(stats.f.sf(W/len(pre),len(pre),G-1))
R['event']=ev; R['cohorts']={str(int(c)):sorted(S[(S.group=='late')&(S['first']==c)].State.unique().tolist()) for c in coh}
fig,ax=plt.subplots(1,2,figsize=(10,3.6))
for a,(y,lab) in zip(ax,[('unc_pct','Uncompensated care / expenses'),('mean_ERR','Excess readmission ratio')]):
    ks=sorted(ev[y]); b=[ev[y][k][0] for k in ks]; lo=[ev[y][k][1] for k in ks]; hi=[ev[y][k][2] for k in ks]
    a.axhline(0,color='grey',lw=.8); a.axvline(-.5,color='grey',ls=':',lw=.8)
    a.errorbar(ks,b,yerr=[np.array(b)-lo,np.array(hi)-b],fmt='o',color='#1f4e79',capsize=3)
    a.set_title(lab,fontsize=10); a.set_xlabel('HRRP cycles relative to first exposed cycle'); a.set_xticks(ks)
ax[0].set_ylabel('Effect vs. never-expansion states'); plt.tight_layout(); plt.savefig('fig_event_study.png',dpi=200); plt.close()
# raw trends
g=P[P.group.isin(['late','never'])].groupby(['fy','group'])[['unc_pct','mean_ERR']].mean().reset_index()
fig,ax=plt.subplots(1,2,figsize=(10,3.4))
for a,(y,lab) in zip(ax,[('unc_pct','Uncompensated care / expenses'),('mean_ERR','Mean excess readmission ratio')]):
    for gr,c,l in [('late','#c0504d','Late expansion (2019-2023)'),('never','#1f4e79','Never expanded')]:
        q=g[g.group==gr]; a.plot(q.fy,q[y],'o-',color=c,label=l)
    a.set_title(lab,fontsize=10); a.set_xlabel('HRRP fiscal year')
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig('fig_trends_expansion.png',dpi=200); plt.close()
json.dump(R,open('panel_results.json','w'),indent=1,default=float)
print(json.dumps({k:R[k] for k in ['n_obs','n_hosp','groups','within_var_share','iv','did_robust','did_hetero','event','cohorts']},indent=1,default=float))
# split-sample effects by baseline uncompensated-care exposure
R['did_split']={}
for h,lab in [(1,'high_baseline_unc'),(0,'low_baseline_unc')]:
    D=S[S.hi_unc==h]; R['did_split'][lab]={y:dict(zip(['b','lo','hi','p','N'],did(D,y))) for y in ['unc_pct','mean_ERR']}
    for y in ['unc_pct','mean_ERR']: R['did_split'][lab][y]['p_wild']=wcr(D,y,'post_share',[],['ccn','fy'],'State')['p_wild']
json.dump(R,open('panel_results.json','w'),indent=1,default=float)
print(R['did_split'])

# safety-net hospitals: top quartile of baseline dual-eligible share
bd=S[S.post_share==0].groupby('ccn').dual.mean(); S['safety']=(S.ccn.map(bd)>bd.quantile(.75)).astype(float)
R['did_safety']={}
for h,lab in [(1,'safety_net'),(0,'other')]:
    D=S[S.safety==h]; R['did_safety'][lab]={y:dict(zip(['b','lo','hi','p','N'],did(D,y))) for y in ['unc_pct','mean_ERR','penalty_pct']}
    for y in ['unc_pct','mean_ERR']: R['did_safety'][lab][y]['p_wild']=wcr(D,y,'post_share',[],['ccn','fy'],'State')['p_wild']
json.dump(R,open('panel_results.json','w'),indent=1,default=float)
print(R['did_safety'])
