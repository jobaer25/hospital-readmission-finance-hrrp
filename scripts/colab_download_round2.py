# ===== Colab: download data for review fixes 4 and 5 =====
# Paste into ONE Colab cell and Run. At the end it downloads round2_data.zip -> upload that to Claude.
import os, zipfile, urllib.request
os.makedirs("r2", exist_ok=True); UA={"User-Agent":"Mozilla/5.0"}; log=[]
def get(urls, out):
    for u in urls:
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=300) as r, open("r2/"+out,"wb") as f: f.write(r.read())
            log.append(f"OK   {out} ({os.path.getsize('r2/'+out)/1e6:.1f} MB) <- {u}"); print(log[-1]); return
        except Exception as e: log.append(f"FAIL {out} <- {u} ({e})"); print(log[-1])
# Fix 5: all-cause hospital-wide readmission (Unplanned Hospital Visits - Hospital)
get(["https://data.cms.gov/provider-data/sites/default/files/resources/30edc1d0417a34b58affcc2495a02b0a_1785189969/Unplanned_Hospital_Visits-Hospital.csv",
     "https://data.cms.gov/provider-data/api/1/datastore/query/632h-zaca/0/download?format=csv"], "unplanned_hospital_visits.csv")
# Fix 4a: county social vulnerability (CDC SVI 2022, county level)
get(["https://svi.cdc.gov/Documents/Data/2022/csv/states_counties/SVI_2022_US_county.csv",
     "https://data.source.coop/cboettig/social-vulnerability/2022/SVI2022_US_county.parquet"], "svi_county")
# Fix 4b: post-acute supply (nursing homes with certified beds, county)
get(["https://data.cms.gov/provider-data/sites/default/files/resources/328596835e6db31b2564cd733c3795f4_1786724150/NH_ProviderInfo_Aug2026.csv",
     "https://data.cms.gov/provider-data/api/1/datastore/query/4pq5-n9py/0/download?format=csv"], "nursing_homes.csv")
open("r2/log.txt","w").write("\n".join(log))
with zipfile.ZipFile("round2_data.zip","w",zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir("r2"): z.write("r2/"+f, f)
from google.colab import files; files.download("round2_data.zip")
