# readmission_finance_dataset.csv
One row per hospital per wave (3,709 rows).

| Column(s) | Meaning |
|---|---|
| wave | 2019 = FY2019 cost report + FY2022 HRRP (n=2,694); 2021 = FY2021 cost report + FY2026 HRRP (n=1,015) |
| ccn, State, FIPS | Hospital ID, state, county FIPS |
| mean_ERR | **Outcome**: discharge-weighted mean excess readmission ratio |
| ERR_AMI ... ERR_THA_TKA, dis_* | Condition-specific ERR and eligible discharges |
| ERR_FY2026, n_cond_FY2026 | (2019 rows) FY2026 ERR for the prospective analysis |
| penalty_pct, peer, dual | (2019 rows) HRRP payment reduction %, peer group, dual-eligible share |
| op_margin, nonop_share, charity_pct, baddebt_pct, mcaid_short, mcaid_rev, ccr, outpt_share, log_epad | Financial measures |
| cmi, wage_index, dsh_pct, rtb | Patient risk and local costs (IPPS impact files) |
| RPL_THEMES, EP_POV150, EP_UNINSUR, EP_AGE65 | County social vulnerability (CDC SVI 2022) |
| mcaid_share, mcare_share, occupancy | Payer mix and utilisation |
| log_beds, log_dis, ed, own_*, rural, teach_*, reg_* | Structure and geography |
| mort_better/worse, saf_better/worse | Quality measure counts |
| snf_per1000_65 | Nursing-home certified beds per 1,000 county residents aged 65+ (CMS Provider Information, Oct 2026) |
| EDAC, edac_k | Excess days in acute care per 100 discharges (AMI/HF/PN, Jul 2022-Jun 2025; CMS Unplanned Hospital Visits) and number of conditions |

# readmission_panel_dataset.csv
One row per hospital per HRRP cycle (22,743 rows; 3,071 hospitals; FY2019, 2020, 2021, 2022, 2024, 2025, 2026, 2027 — the FY2023 file was not retrievable).

| Column(s) | Meaning |
|---|---|
| ccn, fy, State | Hospital ID, HRRP fiscal year, state (from CCN) |
| mean_ERR, n_cond, hrrp_dis | **Outcome**: discharge-weighted mean ERR (>=3 conditions), number of conditions, eligible discharges |
| ERR_*, dis_* | Condition-specific ERR and eligible discharges (AMI, COPD, HF, PN, CABG, THA/TKA) |
| pay_adj, penalty_pct, dual, peer | HRRP payment adjustment factor, penalty (% of base payment), dual-eligible share, peer group |
| op_margin ... log_epad, unc_pct | Financial measures averaged over the cost reports overlapping the cycle's performance period (weighted by days); unc_pct = charity + bad debt (revised 2023 S-10 form mapped line by line) |
| beds, occupancy, mcaid_share, mcare_share, ir, ir_bed, log_beds, log_dis, rural, ed, own_* | Structure and payer mix |
| cmi, log_cmi, wage_index, dsh_pct, rtb | Case mix index, wage index, DSH patient percentage, resident-to-bed ratio from IPPS impact files FY2016-FY2027, averaged over the performance period (impact file FY t dated to discharges in FY t-2) |
| cover | Share of the performance period covered by cost reports (>=0.5 kept) |
| exp_date, post_share, group | Medicaid expansion date (KFF), share of the performance period after expansion, group (early = 2014-2016, late = 2019-2023, never) |
