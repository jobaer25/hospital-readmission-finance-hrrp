import pandas as pd, numpy as np
F=pd.read_pickle('fin_reports.pkl')
H=pd.read_csv('hrrp_panel.csv',dtype={'ccn':str})
# outcome exactly as in the thesis: discharge-weighted mean ERR over conditions, >=3 conditions
E6=['AMI','COPD','HF','PN','CABG','THA_TKA']
def agg(r):
    e=np.array([r['ERR_'+c] for c in E6],float); n=np.array([r['dis_'+c] for c in E6],float)
    m=~np.isnan(e); w=np.clip(np.nan_to_num(n,nan=1),1,None)
    return pd.Series({'mean_ERR':np.average(e[m],weights=w[m]) if m.sum() else np.nan,'n_cond':m.sum(),'hrrp_dis':np.nansum(n[m])})
H=pd.concat([H,H.apply(agg,axis=1)],axis=1); H=H.loc[:,~H.columns.duplicated(keep='last')]
H=H[H.n_cond>=3]
T=pd.Timestamp
WIN={2019:[(T('2014-07-01'),T('2017-06-30'))],2020:[(T('2015-07-01'),T('2018-06-30'))],2021:[(T('2016-07-01'),T('2019-06-30'))],
     2022:[(T('2017-07-01'),T('2019-12-01'))],2024:[(T('2019-07-01'),T('2019-12-01')),(T('2020-07-01'),T('2022-06-30'))],
     2025:[(T('2020-07-01'),T('2023-06-30'))],2026:[(T('2021-07-01'),T('2024-06-30'))],2027:[(T('2023-07-01'),T('2025-06-30'))]}
V=['op_margin','nonop_share','charity_pct','baddebt_pct','mcaid_short','mcaid_rev','ccr','outpt_share','exp_per_adjday','beds','occupancy','mcaid_share','mcare_share','ir']
rows=[]
for fy,segs in WIN.items():
    ov=sum(((np.minimum(F.end,b)-np.maximum(F.bgn,a)).dt.days.clip(lower=0) for a,b in segs))
    G=F[ov>0].copy(); G['w']=ov[ov>0]
    tot=sum((b-a).days for a,b in segs)
    def wm(g):
        # a variable is used only if the reports that contain it cover at least half of the window
        o={v:np.average(g[v].dropna(),weights=g.loc[g[v].notna(),'w']) if g.loc[g[v].notna(),'w'].sum()>=0.5*tot else np.nan for v in V}
        o['cover']=g.w.sum()/tot; return pd.Series(o)
    A=G.groupby('ccn').apply(wm,include_groups=False).reset_index(); A['fy']=fy; rows.append(A); print(fy,len(A))
A=pd.concat(rows)
A=A[A.cover>=0.5]   # cost reports must cover at least half of the performance window
# case mix, wage index, DSH share and resident-to-bed ratio (IPPS impact files) averaged over the same window
I=pd.read_pickle('impact_years.pkl'); IV=['cmi','wage_index','dsh_pct','rtb']; irows=[]
for fy,segs in WIN.items():
    ov=sum(((np.minimum(I.end,b)-np.maximum(I.bgn,a)).dt.days.clip(lower=0) for a,b in segs)); G=I[ov>0].copy(); G['w']=ov[ov>0]
    tot=sum((b-a).days for a,b in segs)
    for v in IV: G[v+'_w']=G[v]*G.w
    g=G.groupby('ccn'); B=pd.DataFrame({v:g[v+'_w'].sum()/g.apply(lambda d:d.loc[d[v].notna(),'w'].sum(),include_groups=False) for v in IV})
    B['icover']=g.w.sum()/tot; B=B[B.icover>=0.5].reset_index(); B['fy']=fy; irows.append(B)
A=A.merge(pd.concat(irows),on=['ccn','fy'],how='left')
P=H.merge(A,on=['ccn','fy'])
# fixed hospital attributes
rur=F.dropna(subset=['rural']).sort_values('bgn').groupby('ccn').rural.last().rename('rural')
P=P.merge(rur,on='ccn',how='left')
ST=dict(zip(['01','02','03','04','05','06','07','08','09','10','11','12','13','14','15','16','17','18','19','20','21','22','23','24','25','26','27','28','29','30','31','32','33','34','35','36','37','38','39','40','41','42','43','44','45','46','47','49','50','51','52','53'],
 'AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA PR RI SC SD TN TX UT VT VA WA WV WI WY'.split()))
P['State']=P.ccn.str[:2].map(ST)
P=P[P.State.notna()&(P.State!='PR')]
EXP={'AK':'2015-09-01','IN':'2015-02-01','PA':'2015-01-01','MI':'2014-04-01','NH':'2014-08-15','MT':'2016-01-01','LA':'2016-07-01','VA':'2019-01-01','ME':'2019-01-10',
     'ID':'2020-01-01','UT':'2020-01-01','NE':'2020-10-01','OK':'2021-07-01','MO':'2021-10-01','SD':'2023-07-01','NC':'2023-12-01'}
for s in 'AZ AR CA CO CT DE DC HI IL IA KY MD MA MN NV NJ NM NY ND OH OR RI VT WA WV'.split(): EXP[s]='2014-01-01'
NON='AL FL GA KS MS SC TN TX WI WY'.split()
P['exp_date']=pd.to_datetime(P.State.map(EXP))
def post_share(r):
    if pd.isna(r.exp_date): return 0.0
    segs=WIN[r.fy]; tot=sum((b-a).days for a,b in segs)
    return sum(max(0,(b-max(a,r.exp_date)).days) for a,b in segs)/tot
P['post_share']=P.apply(post_share,axis=1)
P['group']=np.where(P.State.isin(NON),'never',np.where(P.exp_date>=T('2019-01-01'),'late','early'))
# transformations as in the thesis
for col in ['op_margin','charity_pct','baddebt_pct','mcaid_share','mcare_share','occupancy','ccr','outpt_share','nonop_share','mcaid_short','mcaid_rev','exp_per_adjday','cmi','wage_index','dsh_pct','rtb']:
    P[col]=P.groupby('fy')[col].transform(lambda s:s.clip(*s.quantile([.01,.99])))
P['log_epad']=np.log(P.exp_per_adjday); P['log_beds']=np.log(P.beds.where(P.beds>0)); P['log_dis']=np.log(P.hrrp_dis.clip(lower=1))
P['ir_bed']=(P.ir.fillna(0)/P.beds).clip(0,2)
P['unc_pct']=P.charity_pct+P.baddebt_pct
P['dual']=P['dual']; P['log_cmi']=np.log(P.cmi)
P.to_csv('panel_hospital_fy.csv',index=False)
print(P.shape, P.ccn.nunique()); print(P.groupby('fy').agg(n=('ccn','size'),err=('mean_ERR','mean'),opm=('op_margin','median'),mc=('mcaid_share','mean'),unc=('unc_pct','mean')).round(3))
print(P.groupby('group').ccn.nunique())
