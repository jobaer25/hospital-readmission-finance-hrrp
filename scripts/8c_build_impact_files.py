# IPPS impact files FY2016-FY2027 -> one row per hospital and impact year (case mix, wage index, DSH %, resident-to-bed ratio)
import pandas as pd, numpy as np, glob
X='final_data/'; rows=[]
for fy in range(2016,2025):
    i=pd.read_csv(f'{X}impact_fy{fy}.csv',dtype=str,low_memory=False); n=lambda c:pd.to_numeric(i[c],errors='coerce')
    rows.append(pd.DataFrame({'ccn':i.provider.str.strip().str.zfill(6),'cmi':n('tacmiv'),'wage_index':n('wageindex'),'dsh_pct':n('dshpct'),'rtb':n('resbed'),'imp_fy':fy}))
for fy in [2025,2026,2027]:
    f=[g for g in glob.glob(f'{X}imp{fy}/*.txt') if 'Final Rule' in g and 'Variable' not in g][0]
    i=pd.read_csv(f,sep='\t',skiprows=1,dtype=str,encoding='latin1'); i.columns=[c.strip() for c in i.columns]; n=lambda c:pd.to_numeric(i[c],errors='coerce')
    cmi=[c for c in i.columns if c.startswith('TACMIV')][-1]; wi=[c for c in i.columns if c.endswith('Wage Index') and c.startswith('FY')][0]
    rows.append(pd.DataFrame({'ccn':i['Provider Number'].str.strip().str.zfill(6),'cmi':n(cmi),'wage_index':n(wi),'dsh_pct':n('DSHPCT'),'rtb':n('Resident to Bed Ratio'),'imp_fy':fy}))
I=pd.concat(rows).dropna(subset=['cmi']).drop_duplicates(['ccn','imp_fy'])
# case mix in impact file FY t comes from discharges in federal FY t-2 (Oct t-3 to Sep t-2)
I['bgn']=pd.to_datetime((I.imp_fy-3).astype(str)+'-10-01'); I['end']=pd.to_datetime((I.imp_fy-2).astype(str)+'-09-30')
I.to_pickle('impact_years.pkl'); print(I.groupby('imp_fy').agg(n=('ccn','size'),cmi=('cmi','median'),wi=('wage_index','median'),dsh=('dsh_pct','median')))
