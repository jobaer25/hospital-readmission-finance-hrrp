# ===== Colab: download the extra data for the thesis =====
# Paste this whole file into ONE Colab cell and press Run.
# At the end it downloads a single file: thesis_extra_data.zip -> upload that to Claude.

import os, io, zipfile, urllib.request, pandas as pd

os.makedirs("extra", exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0"}
log = []

def get(url, out):
    """Download url to extra/out. Returns True if it worked."""
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=300) as r, open(os.path.join("extra", out), "wb") as f:
            f.write(r.read())
        size = os.path.getsize(os.path.join("extra", out)) / 1e6
        log.append(f"OK    {out}  ({size:.1f} MB)  <- {url}")
        print(log[-1]); return True
    except Exception as e:
        log.append(f"FAIL  {out}  <- {url}  ({e})"); print(log[-1]); return False

# ---------- 1. Cost reports for more years (NBER), filtered to the worksheets we use ----------
NBER = "https://data.nber.org/hcris/2552-10/web_update/"
KEEP = ["S100000", "G300000", "G200000", "S300001"]
for yr in [2019, 2020, 2022]:
    # small select-variable file (provider number, fiscal dates, CBSA)
    get(f"{NBER}hcris2552_10_{yr}.csv", f"hcris2552_10_{yr}.csv")
    # big numeric file: read in chunks straight from the web, keep only 4 worksheets
    try:
        parts = []
        for ch in pd.read_csv(f"{NBER}hosp_nmrc2552_10_{yr}_long.csv", chunksize=1_000_000,
                              dtype=str, storage_options=UA):
            ch.columns = [c.lower() for c in ch.columns]
            parts.append(ch[ch["wksht_cd"].isin(KEEP)])
        df = pd.concat(parts); df["year"] = yr
        df.to_csv(f"extra/hcris_s10_g_long_{yr}.csv", index=False)
        log.append(f"OK    hcris_s10_g_long_{yr}.csv  ({len(df):,} rows, {df.rpt_rec_num.nunique():,} reports)")
    except Exception as e:
        log.append(f"FAIL  numeric long file {yr}  ({e})")
    print(log[-1])

# ---------- 2. HRRP supplemental files (hospital-level ERR) for earlier years ----------
get("https://www.cms.gov/files/zip/fy2022-hrrp-final-rule-supplemental-file.zip", "hrrp_fy2022.zip")
for fy in [2023, 2024, 2025]:   # URL pattern not verified for these years; failures are fine
    ok = get(f"https://www.cms.gov/files/zip/fy{fy}-hospital-readmissions-reduction-program-supplemental-data-file.zip", f"hrrp_fy{fy}.zip") \
         or get(f"https://www.cms.gov/files/zip/fy{fy}-hrrp-final-rule-supplemental-file.zip", f"hrrp_fy{fy}.zip")

# ---------- 3. IPPS Impact Files (case mix index, wage index, DSH %, resident-to-bed ratio) ----------
get("https://www.cms.gov/files/zip/fy2026-ipps-fr-impact-file.zip", "impact_fy2026.zip")
get("https://www.cms.gov/files/zip/fy-2022-ipps-final-rule-and-ca-impact-file.zip", "impact_fy2022.zip")

# ---------- 4. Package everything ----------
open("extra/download_log.txt", "w").write("\n".join(log))
with zipfile.ZipFile("thesis_extra_data.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir("extra"):
        z.write(os.path.join("extra", f), f)
print("\nSize of zip: %.1f MB" % (os.path.getsize("thesis_extra_data.zip") / 1e6))
from google.colab import files
files.download("thesis_extra_data.zip")
