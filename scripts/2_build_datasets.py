# Builds wave-specific analytic tables from public files.
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
X='extra/'; A='raw/'   # extra/: unzipped thesis_extra_data.zip; raw/: CMS HRRP FY2026, Hospital General Information, HCRIS 2021 files
def wide(long_file,year):
    d=pd.read_csv(long_file,dtype=str); d['v']=pd.to_numeric(d.itm_val_num,errors='coerce'); d=d[d.year.astype(str)==str(year)]
    ln=(d.line_num.astype(int)/100).round(2).astype(str).str.replace(r'\.0$','',regex=True)
    d['k']=d.wksht_cd.str[:3]+'_'+ln+'_'+(d.clmn_num.astype(int)//100).astype(str)
    w=d.pivot_table(index='rpt_rec_num',columns='k',values='v',aggfunc='first'); w.index=w.index.astype(int); return w
def identities(w):
    c=lambda k:w[k] if k in w else pd.Series(np.nan,index=w.index); m=lambda x:float((np.abs(x)<2).mean())
    return {'G3_l5=l3-l4':m(c('G30_5_1')-(c('G30_3_1')-c('G30_4_1'))),'G3_l3=l1-l2':m(c('G30_3_1')-(c('G30_1_1')-c('G30_2_1'))),
            'G2_28_3=28_1+28_2':m(c('G20_28_3')-(c('G20_28_1')+c('G20_28_2'))),'S10_30=23c3+29':m(c('S10_30_1')-(c('S10_23_3')+c('S10_29_1')))}
def outcome_fy2026():
    h=pd.read_csv(A+'25b87ef6-FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.csv',dtype=str)
    o=pd.DataFrame({'ccn':h['Facility ID'],'cond':h['Measure Name'].str.replace('READM-30-','').str.replace('-HRRP',''),
                    'ERR':pd.to_numeric(h['Excess Readmission Ratio'],errors='coerce'),'dis':pd.to_numeric(h['Number of Discharges'],errors='coerce'),
                    'exp':pd.to_numeric(h['Expected Readmission Rate'],errors='coerce')})
    o['cond']=o.cond.replace({'HIP-KNEE':'THA/TKA'}); return o.dropna(subset=['ERR']),None
def outcome_fy2022():
    h=pd.read_csv(X+'hrrp22/508_Compliant_Version_of_FR FY 2022.csv',skiprows=3,dtype=str); h.columns=[c.strip() for c in h.columns]
    rows=[]
    for c,lab in [('AMI','AMI'),('COPD','COPD'),('HF','HF'),('pneumonia','PN'),('CABG','CABG'),('THA/TKA','THA/TKA')]:
        rows.append(pd.DataFrame({'ccn':h['Hospital CCN'],'cond':lab,'ERR':pd.to_numeric(h[f'ERR for {c}'],errors='coerce'),'dis':pd.to_numeric(h[f'Number of eligible discharges for {c}'],errors='coerce')}))
    o=pd.concat(rows).dropna(subset=['ERR']); o['exp']=np.nan
    hs=pd.DataFrame({'ccn':h['Hospital CCN'],'pay_adj':pd.to_numeric(h['Payment adjustment factor'],errors='coerce'),'dual':pd.to_numeric(h['Dual proportion'],errors='coerce'),'peer':h['Peer group assignment']})
    hs['penalty_pct']=100*(1-hs.pay_adj); return o,hs
def impact(fy):
    p={2026:X+'imp26/FY 2026 IPPS Final Rule Impact File.txt',2022:X+'imp22/FY 2022 IPPS Final Rule Impact File.txt'}[fy]
    i=pd.read_csv(p,sep='\t',skiprows=1,dtype=str,encoding='latin1'); i.columns=[c.strip() for c in i.columns]
    cmi=[c for c in i.columns if c.startswith('TACMIV')][-1]; wi=[c for c in i.columns if c.endswith('Wage Index') and c.startswith('FY')][0]
    n=lambda c:pd.to_numeric(i[c],errors='coerce')
    out=pd.DataFrame({'ccn':i['Provider Number'].str.strip().str.zfill(6),'cmi':n(cmi),'wage_index':n(wi),'dsh_pct':n('DSHPCT'),'rtb':n('Resident to Bed Ratio'),
                      'readm_adj_proxy':n('Proxy Readmission Adjustment Factor')})
    return out.drop_duplicates('ccn')
def build(year,flat,longf,outcome,imp_fy,out):
    w=wide(longf,year); ids=identities(w)
    o,hs=outcome()
    o['z']=np.nan
    agg=o.groupby('ccn').apply(lambda x:pd.Series({'mean_ERR':np.average(x.ERR,weights=x.dis.fillna(1).clip(lower=1)),'n_cond':len(x),'hrrp_dis':x.dis.sum()}),include_groups=False).reset_index()
    agg=agg[agg.n_cond>=3]; piv=o.pivot_table(index='ccn',columns='cond',values='ERR').add_prefix('ERR_').reset_index()
    g=pd.read_csv(A+'e677590c-Hospital_General_Information.csv',dtype=str)
    g['own']=g['Hospital Ownership'].map(lambda s:'Nonprofit' if 'Voluntary' in s else ('Government' if 'Government' in s else ('ForProfit' if 'Proprietary' in s else 'Other')))
    g['ed']=(g['Emergency Services']=='Yes').astype(int)
    for a,b in [('mort_better','Count of MORT Measures Better'),('mort_worse','Count of MORT Measures Worse'),('saf_better','Count of Safety Measures Better'),('saf_worse','Count of Safety Measures Worse')]: g[a]=pd.to_numeric(g[b],errors='coerce')
    gi=g[['Facility ID','State','own','ed','mort_better','mort_worse','saf_better','saf_worse']].rename(columns={'Facility ID':'ccn'})
    fl=pd.read_csv(flat,dtype={'prvdr_num':str,'s2_1_c3_3':str},low_memory=False)[['rpt_rec_num','prvdr_num','fy_bgn_dt','fy_end_dt','s2_1_c3_3']].copy()
    fl['ccn']=fl.prvdr_num.str.zfill(6); fl['days']=(pd.to_datetime(fl.fy_end_dt)-pd.to_datetime(fl.fy_bgn_dt)).dt.days
    fl=fl[fl.rpt_rec_num.isin(w.index)].sort_values(['ccn','days','fy_end_dt']).groupby('ccn').tail(1); fl['rural']=fl.s2_1_c3_3.str.startswith('99').astype(float)
    c=lambda k:w[k] if k in w else pd.Series(np.nan,index=w.index)
    npr=c('G30_3_1'); opex=c('G30_4_1'); oth=c('G30_25_1').fillna(0)
    F=pd.DataFrame({'net_pat_rev':npr,'opex':opex,'op_margin':(npr-opex)/npr,'nonop_share':oth/(npr+oth),'charity_pct':c('S10_23_3')/opex,'baddebt_pct':c('S10_29_1')/opex,
      'mcaid_short':c('S10_8_1').fillna(0)/opex,'mcaid_rev':c('S10_2_1')/npr,'ccr':c('S10_1_1'),'outpt_share':c('G20_28_2')/c('G20_28_3'),
      'exp_per_adjday':opex/(c('S30_14_8')*c('G20_28_3')/c('G20_28_1')),'beds':c('S30_14_2'),'occupancy':c('S30_14_8')/c('S30_14_3'),
      'mcaid_share':c('S30_14_7')/c('S30_14_8'),'mcare_share':c('S30_14_6')/c('S30_14_8'),'ir':c('S30_14_9')})
    F['log_beds']=np.log(F.beds.where(F.beds>0)); F=F.reset_index().rename(columns={'index':'rpt_rec_num'})
    D=agg.merge(gi,on='ccn').merge(fl[['rpt_rec_num','ccn','fy_bgn_dt','fy_end_dt','days','rural']].merge(F,on='rpt_rec_num'),on='ccn').merge(piv,on='ccn',how='left')
    D=D.merge(impact(imp_fy),on='ccn',how='left')
    if hs is not None: D=D.merge(hs,on='ccn',how='left')
    n_link=len(D); D=D[(D.days>=300)&(D.days<=400)].copy()
    for col in ['op_margin','charity_pct','baddebt_pct','mcaid_share','mcare_share','occupancy','ccr','outpt_share','nonop_share','mcaid_short','mcaid_rev','exp_per_adjday','wage_index','cmi','dsh_pct','rtb']:
        D[col]=D[col].replace([np.inf,-np.inf],np.nan); lo,hi=D[col].quantile([.01,.99]); D[col]=D[col].clip(lo,hi)
    D['log_epad']=np.log(D.exp_per_adjday); D['log_dis']=np.log(D.hrrp_dis.clip(lower=1))
    D['teach_major']=((D.ir.fillna(0)/D.beds)>=0.25).astype(int); D['teach_minor']=(((D.ir.fillna(0)/D.beds)>0)&((D.ir.fillna(0)/D.beds)<0.25)).astype(int)
    for o_ in ['ForProfit','Government']: D['own_'+o_]=(D.own==o_).astype(int)
    NE='CT ME MA NH RI VT NJ NY PA'.split(); MW='IL IN MI OH WI IA KS MN MO NE ND SD'.split(); W='AZ CO ID MT NV NM UT WY AK CA HI OR WA'.split()
    D['reg_NE']=D.State.isin(NE).astype(int); D['reg_MW']=D.State.isin(MW).astype(int); D['reg_W']=D.State.isin(W).astype(int)
    D['wave']=year; D.to_csv(out,index=False)
    flow={'hrrp_hospitals':int(o.ccn.nunique()),'ge3':int(len(agg)),'linked':int(n_link),'final':int(len(D))}
    return D,ids,flow,o
if __name__=='__main__':
    import json
    DA,idA,fA,oA=build(2019,X+'hcris2552_10_2019.csv',X+'hcris_s10_g_long_2019.csv',outcome_fy2022,2022,'wave2019.csv')
    DB,idB,fB,oB=build(2021,A+'a9d3e274-hcris2552_10_2021.csv',A+'747b66da-hcris_s10_g_long_1.csv',outcome_fy2026,2026,'wave2021.csv')
    json.dump({'ids_2019':idA,'ids_2021':idB,'flow_2019':fA,'flow_2021':fB},open('prep_meta.json','w'),indent=1)
    oA.to_csv('long_outcome_fy2022.csv',index=False); oB.to_csv('long_outcome_fy2026.csv',index=False)
    print(idA,fA); print(idB,fB)
    for D in (DA,DB): print(D.shape, D[['mean_ERR','op_margin','mcaid_rev','exp_per_adjday','cmi','wage_index','dsh_pct','rtb']].describe().T[['count','mean','50%']].round(3))
    print('dual', DA.dual.describe().round(3).to_dict(), 'penalty',DA.penalty_pct.describe().round(3).to_dict())
    print('overlap', len(set(DA.ccn)&set(DB.ccn)))
