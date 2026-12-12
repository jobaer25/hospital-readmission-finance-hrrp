# ===== Colab: LAST download for the thesis (case mix / wage index for every year + uncompensated care 2023-2024) =====
# Paste this whole file into ONE Colab cell and press Run (about 15-25 minutes).
# At the end it downloads ONE file: final_data.zip -> upload that to Claude.
# If a file fails, the script logs it and continues.

import os, io, zipfile, urllib.request, pandas as pd

os.makedirs("fin", exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0"}
log = []
def note(m): log.append(m); print(m, flush=True)

def fetch(url, timeout=900):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()

def get(urls, out):
    for u in urls:
        try:
            b = fetch(u); open("fin/" + out, "wb").write(b)
            note(f"OK    {out} ({len(b)/1e6:.1f} MB) <- {u}"); return True
        except Exception as e:
            note(f"FAIL  {out} <- {u} ({e})")
    return False

# ---------- 1. IPPS impact files (case mix index, wage index, DSH, resident-to-bed ratio), FY2016-FY2027 ----------
for fy in range(2016, 2025):
    get([f"https://data.nber.org/impact/{fy}/impact{fy}.csv", f"https://data.nber.org/impact/{fy}/impact{fy}.zip"], f"impact_fy{fy}" + ".csv")
C = "https://www.cms.gov/files/zip/"
get([C + "fy-2025-ipps-final-rule-impact-file.zip", C + "fy2025-ipps-final-rule-impact-file.zip",
     C + "fy-2025-ipps-fr-impact-file.zip", C + "fy-2025-ipps-final-rule-and-correction-notice-impact-file.zip",
     C + "fy-2025-ipps-cn-impact-file.zip"], "impact_fy2025.zip")
get([C + "fy2026-ipps-fr-impact-file.zip", C + "fy-2026-ipps-fr-impact-file.zip"], "impact_fy2026.zip")
get([C + "fy-2027-ipps-fr-impact-file.zip", C + "fy2027-ipps-fr-impact-file.zip", C + "fy-2027-ipps-final-rule-impact-file.zip",
     C + "fy2027-ipps-final-rule-impact-file.zip"], "impact_fy2027.zip")

# ---------- 2. Cost reports 2021-2024 straight from CMS: keep ALL S-1x worksheets (S-10 changed form) + rural/urban codes ----------
for yr in range(2021, 2025):
    try:
        z = zipfile.ZipFile(io.BytesIO(fetch(f"https://downloads.cms.gov/FILES/HCRIS/HOSP10FY{yr}.ZIP")))
        names = z.namelist()
        nm = [n for n in names if "NMRC" in n.upper()][0]
        al = [n for n in names if "ALPHA" in n.upper() or "ALPHNMRC" in n.upper()]
        cols = ["rpt_rec_num", "wksht_cd", "line_num", "clmn_num", "itm_val_num"]
        parts = []
        for ch in pd.read_csv(z.open(nm), header=None, names=cols, dtype=str, chunksize=1_000_000):
            parts.append(ch[ch["wksht_cd"].str.startswith("S1")])
        df = pd.concat(parts); df["year"] = yr
        df.to_csv(f"fin/hcris_s1x_long_{yr}.csv", index=False)
        note(f"OK    hcris_s1x_long_{yr}.csv ({len(df):,} rows, {df.rpt_rec_num.nunique():,} reports, worksheets {sorted(df.wksht_cd.unique())})")
        if al:
            parts = []
            for ch in pd.read_csv(z.open(al[0]), header=None, names=["rpt_rec_num", "wksht_cd", "line_num", "clmn_num", "alpha"], dtype=str, chunksize=1_000_000):
                parts.append(ch[ch["wksht_cd"].isin(["S200001", "S200000"])])
            pd.concat(parts).to_csv(f"fin/hcris_s2_alpha_{yr}.csv", index=False)
            note(f"OK    hcris_s2_alpha_{yr}.csv")
    except Exception as e:
        note(f"FAIL  CMS HCRIS {yr} ({e})")

# ---------- 3. Package ----------
open("fin/download_log.txt", "w").write("\n".join(log))
with zipfile.ZipFile("final_data.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir("fin"):
        z.write("fin/" + f, f)
print("\nSize of zip: %.1f MB" % (os.path.getsize("final_data.zip") / 1e6))
from google.colab import files
files.download("final_data.zip")
