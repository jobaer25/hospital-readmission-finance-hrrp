# panel_hospital_fy.csv + hospital attributes (Hospital General Information) -> readmission_panel_dataset.csv
import pandas as pd
P=pd.read_csv('panel_hospital_fy.csv',dtype={'ccn':str})
g=pd.read_csv('Hospital_General_Information.csv',dtype=str)
g['ccn']=g['Facility ID'].str.zfill(6); g['ed']=(g['Emergency Services']=='Yes').astype(int)
g['own_ForProfit']=g['Hospital Ownership'].str.contains('Proprietary',na=False).astype(int); g['own_Government']=g['Hospital Ownership'].str.contains('Government',na=False).astype(int)
P=P.merge(g[['ccn','ed','own_ForProfit','own_Government']],on='ccn',how='left')
P['exp_date']=pd.to_datetime(P.exp_date).dt.date.astype(str).replace('NaT','')
P.to_csv('readmission_panel_dataset.csv',index=False); print(P.shape)
