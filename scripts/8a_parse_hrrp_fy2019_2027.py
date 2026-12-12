# Input: the files in panel_data/ (unzip panel_data.zip from colab_download_panel.py). Output: hrrp_panel.csv
import zipfile, pandas as pd, io, glob, re, numpy as np
rows=[]
for f in sorted(glob.glob('panel_data/hrrp_fy20*.zip')):
    z=zipfile.ZipFile(f); x=[n for n in z.namelist() if n.endswith('.xlsx')][0]
    fy=int(re.search(r'FY_?\s?(\d{4})',x,re.I).group(1)) if re.search(r'FY_?\s?(\d{4})',x,re.I) else None
    xl=pd.ExcelFile(io.BytesIO(z.read(x)))
    s=[s for s in xl.sheet_names if re.fullmatch(r'FR FY \d{4}',s.strip())][0]
    raw=xl.parse(s,header=None,dtype=str)
    h=raw.index[raw.iloc[:,0].astype(str).str.contains('CCN',case=False,na=False)][0]
    d=raw.iloc[h+1:].copy(); d.columns=[str(c).strip() for c in raw.iloc[h]]
    out=pd.DataFrame({'ccn':d.iloc[:,0].str.strip().str.zfill(6)})
    def col(p):
        c=[c for c in d.columns if re.search(p,c,re.I)]; return c[0] if c else None
    for k,p in [('pay_adj','Payment Adjustment Factor'),('dual','Dual Proportion'),('peer','Peer Group Assignment')]:
        c=col(p); out[k]=pd.to_numeric(d[c],errors='coerce').values if c else np.nan
    for cond,p in [('AMI','AMI'),('COPD','COPD'),('HF','HF'),('PN','Pneumonia'),('CABG','CABG'),('THA_TKA','THA')]:
        e=col(rf'^ERR for {p}'); n=col(rf'Number of Eligible Discharges for {p}')
        out['ERR_'+cond]=pd.to_numeric(d[e],errors='coerce').values if e else np.nan
        out['dis_'+cond]=pd.to_numeric(d[n],errors='coerce').values if n else np.nan
    out['fy']=int(s.strip()[-4:]); rows.append(out)
    print(s, len(out), out.filter(like='ERR_').notna().sum().to_dict())
H=pd.concat(rows)
E6=[c for c in H if c.startswith('ERR_')]
H['n_cond']=H[E6].notna().sum(1)
w=H[[c.replace('ERR','dis') for c in E6]].where(H[E6].notna().values)
H['mean_ERR']=(H[E6].values*w.fillna(0).values).sum(1)/w.sum(1).replace(0,np.nan)  # discharge-weighted
H['mean_ERR_unw']=H[E6].mean(1)
H['penalty_pct']=(1-H.pay_adj)*100
H=H[H.n_cond>0]
H.to_csv('hrrp_panel.csv',index=False)
print(H.groupby('fy').agg(n=('ccn','size'),err=('mean_ERR','mean'),sd=('mean_ERR','std'),pen=('penalty_pct','mean')))
