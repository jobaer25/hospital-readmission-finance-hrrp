# ===== Colab: download multi-year data for the panel + Medicaid-expansion analysis =====
# Paste this whole file into ONE Colab cell and press Run (takes about 30-60 minutes).
# At the end it downloads ONE file: panel_data.zip -> upload that to Claude.
# If a file fails, the script just logs it and continues.

import os, zipfile, io, urllib.request, pandas as pd

os.makedirs("panel", exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0"}
log = []

def note(msg):
    log.append(msg); print(msg, flush=True)

def get(urls, out):
    for u in urls:
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=600) as r, \
                 open("panel/" + out, "wb") as f:
                f.write(r.read())
            note(f"OK    {out} ({os.path.getsize('panel/'+out)/1e6:.1f} MB) <- {u}")
            return True
        except Exception as e:
            note(f"FAIL  {out} <- {u} ({e})")
    return False

# ---------- 1. HRRP supplemental files (hospital-level ERR), FY2019-FY2027 ----------
B = "https://www.cms.gov/files/zip/"
hrrp = {
    2019: ["https://www.cms.gov/medicare/medicare-fee-for-service-payment/acuteinpatientpps/downloads/fy2019-cms-1694-fr-hospital-readmissions.zip"],
    2020: [B + "fy-2020-ipps-final-rule-hospital-readmissions-reduction-program-supplemental-data-file.zip"],
    2021: [B + "fy-2021-ipps-final-rule-hospital-readmissions-reduction-program-supplemental-data-file.zip"],
    2022: [B + "fy2022-hrrp-final-rule-supplemental-file.zip"],
    2023: [B + "fy-2023-ipps-final-rule-hospital-readmissions-reduction-program-supplemental-data-file.zip-0",
           B + "fy-2023-ipps-final-rule-hospital-readmissions-reduction-program-supplemental-data-file.zip"],
    2024: [B + "fy-2024-ipps-final-rule-hospital-readmissions-reduction-program-supplemental-data-file.zip"],
    2025: [B + "fy-2025-ipps-final-rule-hospital-readmissions-reduction-program-supplemental-data-file.zip"],
    2026: [B + "fy-2026-ipps-final-rule-hospital-readmissions-reduction-program-supplemental-data-file.zip"],
    2027: [B + "fy-2027-hospital-readmissions-reduction-program-supplemental-data-file.zip"],
}
for fy, urls in hrrp.items():
    get(urls, f"hrrp_fy{fy}.zip")

# ---------- 2. Cost reports (HCRIS 2552-10), 2015-2024, filtered to the worksheets we use ----------
NBER = "https://data.nber.org/hcris/2552-10/web_update/"
KEEP = ["S100000", "G300000", "G200000", "S300001", "S200001"]

def filter_long(source, yr):
    parts = []
    for ch in pd.read_csv(source, chunksize=1_000_000, dtype=str, storage_options=UA if isinstance(source, str) else None):
        ch.columns = [c.lower() for c in ch.columns]
        parts.append(ch[ch["wksht_cd"].isin(KEEP)])
    return pd.concat(parts)

for yr in range(2015, 2025):
    n_reports = 0
    # 2a. NBER
    get([f"{NBER}hcris2552_10_{yr}.csv"], f"hcris2552_10_{yr}.csv")
    try:
        df = filter_long(f"{NBER}hosp_nmrc2552_10_{yr}_long.csv", yr)
        n_reports = df.rpt_rec_num.nunique()
        df["year"] = yr; df.to_csv(f"panel/hcris_long_{yr}.csv", index=False)
        note(f"OK    hcris_long_{yr}.csv (NBER: {len(df):,} rows, {n_reports:,} reports)")
    except Exception as e:
        note(f"FAIL  NBER numeric {yr} ({e})")
    # 2b. If NBER is missing or incomplete, take the raw CMS HCRIS zip instead
    if n_reports < 3000:
        try:
            u = f"https://downloads.cms.gov/FILES/HCRIS/HOSP10FY{yr}.ZIP"
            with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=900) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            names = z.namelist()
            nm = [n for n in names if "NMRC" in n.upper()][0]
            rp = [n for n in names if "RPT" in n.upper()][0]
            cols = ["rpt_rec_num", "wksht_cd", "line_num", "clmn_num", "itm_val_num"]
            parts = []
            for ch in pd.read_csv(z.open(nm), header=None, names=cols, dtype=str, chunksize=1_000_000):
                parts.append(ch[ch["wksht_cd"].isin(KEEP)])
            df = pd.concat(parts); df["year"] = yr
            df.to_csv(f"panel/hcris_cms_long_{yr}.csv", index=False)
            with z.open(rp) as f, open(f"panel/hcris_cms_rpt_{yr}.csv", "wb") as g:
                g.write(f.read())
            note(f"OK    hcris_cms_long_{yr}.csv (CMS: {len(df):,} rows, {df.rpt_rec_num.nunique():,} reports)")
        except Exception as e:
            note(f"FAIL  CMS HCRIS {yr} ({e})")

# ---------- 3. Package ----------
open("panel/download_log.txt", "w").write("\n".join(log))
with zipfile.ZipFile("panel_data.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir("panel"):
        z.write("panel/" + f, f)
print("\nSize of zip: %.1f MB" % (os.path.getsize("panel_data.zip") / 1e6))
from google.colab import files
files.download("panel_data.zip")
