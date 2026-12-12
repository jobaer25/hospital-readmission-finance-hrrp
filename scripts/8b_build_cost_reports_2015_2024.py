import pandas as pd, numpy as np, glob, os
R='panel_data/'
X='final_data/'
def wide(f,yr=None):
    d=pd.read_csv(f,dtype=str)
    if yr and yr>=2023:   # worksheet S-10 was revised: Part I (S100001) keeps the old line numbers
        s=pd.read_csv(f'{X}hcris_s1x_long_{yr}.csv',dtype=str); s=s[s.wksht_cd=='S100001'].copy(); s['wksht_cd']='S100000'
        d=pd.concat([d[d.wksht_cd!='S100000'],s[d.columns.intersection(s.columns)]])
    d['v']=pd.to_numeric(d.itm_val_num,errors='coerce')
    ln=(d.line_num.astype(int)/100).round(2).astype(str).str.replace(r'\.0$','',regex=True)
    d['k']=d.wksht_cd.str[:3]+'_'+ln+'_'+(d.clmn_num.astype(int)//100).astype(str)
    w=d.pivot_table(index='rpt_rec_num',columns='k',values='v',aggfunc='first'); w.index=w.index.astype(int); return w
def rpt(yr):
    if yr<=2020:
        fl=pd.read_csv(f'{R}hcris2552_10_{yr}.csv',dtype={'prvdr_num':str,'s2_1_c3_3':str},usecols=['rpt_rec_num','prvdr_num','fy_bgn_dt','fy_end_dt','s2_1_c3_3'],low_memory=False)
        fl['rural']=fl.s2_1_c3_3.astype(str).str.startswith('99').astype(float)
    else:
        fl=pd.read_csv(f'{R}hcris_cms_rpt_{yr}.csv',header=None,dtype=str).iloc[:,[0,2,5,6]]
        fl.columns=['rpt_rec_num','prvdr_num','fy_bgn_dt','fy_end_dt']
        fl['rpt_rec_num']=fl.rpt_rec_num.astype(int)
        a=pd.read_csv(f'{X}hcris_s2_alpha_{yr}.csv',dtype=str); a=a[(a.wksht_cd=='S200001')&(a.line_num=='00300')&(a.clmn_num=='00300')]
        cb=dict(zip(a.rpt_rec_num.astype(int),a.alpha.str.strip()))
        fl['rural']=fl.rpt_rec_num.map(cb).astype(str).str.startswith('99').astype(float).where(fl.rpt_rec_num.map(cb).notna())
    fl['bgn']=pd.to_datetime(fl.fy_bgn_dt,format='mixed'); fl['end']=pd.to_datetime(fl.fy_end_dt,format='mixed')
    fl['ccn']=fl.prvdr_num.str.strip().str.zfill(6); return fl[['rpt_rec_num','ccn','bgn','end','rural']]
out=[]
for yr in range(2015,2025):
    f=f'{R}hcris_long_{yr}.csv' if yr<=2020 else f'{R}hcris_cms_long_{yr}.csv'
    w=wide(f,yr); c=lambda k:w[k] if k in w else pd.Series(np.nan,index=w.index)
    npr=c('G30_3_1'); opex=c('G30_4_1'); oth=c('G30_25_1').fillna(0)
    F=pd.DataFrame({'net_pat_rev':npr,'opex':opex,'op_margin':(npr-opex)/npr,'nonop_share':oth/(npr+oth),'charity_pct':c('S10_23_3')/opex,'baddebt_pct':c('S10_29_1')/opex,
      'mcaid_short':c('S10_8_1').fillna(0)/opex,'mcaid_rev':c('S10_2_1')/npr,'ccr':c('S10_1_1'),'outpt_share':c('G20_28_2')/c('G20_28_3'),
      'exp_per_adjday':opex/(c('S30_14_8')*c('G20_28_3')/c('G20_28_1')),'beds':c('S30_14_2'),'occupancy':c('S30_14_8')/c('S30_14_3'),
      'mcaid_share':c('S30_14_7')/c('S30_14_8'),'mcare_share':c('S30_14_6')/c('S30_14_8'),'ir':c('S30_14_9')})
    F=F.reset_index().rename(columns={'index':'rpt_rec_num'}).merge(rpt(yr),on='rpt_rec_num')
    F['days']=(F.end-F.bgn).dt.days; F['file_year']=yr
    out.append(F); print(yr,len(F),F.op_margin.notna().sum(),F.ccn.nunique())
F=pd.concat(out).replace([np.inf,-np.inf],np.nan)
F=F[(F.days>=28)&F.opex.gt(0)]
F.to_pickle('fin_reports.pkl'); print(F.shape)
