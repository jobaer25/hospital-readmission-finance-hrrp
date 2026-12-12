import json
R=json.load(open('panel_results.json')); M=json.load(open('panel_ml_results.json'))
N={'op_margin':'Operating margin','nonop_share':'Non-operating income share','charity_pct':'Charity care / expenses','baddebt_pct':'Bad debt / expenses','mcaid_short':'Medicaid shortfall / expenses','mcaid_rev':'Medicaid revenue share','ccr':'Cost-to-charge ratio','outpt_share':'Outpatient revenue share','log_epad':'Expense per adj.\\ patient day (log)'}
def cell(v): 
    s='%.4f'%v[0]; st='$^{*}$' if v[3]<.05 else ''
    return f'{s}{st} [{v[1]:.4f}, {v[2]:.4f}]'
L=[]
L.append(r"""\begin{table}[H]\centering\scriptsize\caption{Financial measures and excess readmission ratio over eight HRRP cycles: between- and within-hospital estimates (ERR per SD).}\label{tab:panelfe}
\resizebox{\textwidth}{!}{\begin{tabular}{lcccc}\toprule
& \multicolumn{2}{c}{Between hospitals (state + cycle FE)} & \multicolumn{2}{c}{Within hospitals (hospital + cycle FE), full controls}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Measure & Structural controls & Full controls & All eight cycles & Non-overlapping cycles\\\midrule""")
for v in N:
    L.append(f"{N[v]} & {cell(R['fe_all']['pooled_basic'][v])} & {cell(R['fe_all']['pooled_full'][v])} & {cell(R['fe_all']['hospitalFE_full'][v])} & {cell(R['fe_nonoverlap']['hospitalFE_full'][v])}\\\\")
L.append(r"\midrule Hospital-cycles & %d & %d & %d & %d\\\bottomrule"%(R['fe_all']['pooled_basic']['N'],R['fe_all']['pooled_full']['N'],R['fe_all']['hospitalFE_full']['N'],R['fe_nonoverlap']['hospitalFE_full']['N']))
L.append(r"\multicolumn{5}{p{19cm}}{\footnotesize Coefficients per pooled standard deviation with 95\% CIs clustered by hospital; $^{*}p<0.05$. Structural controls: log beds, occupancy, Medicare and Medicaid day shares, log HRRP discharges, resident-to-bed ratio. Full controls add log case mix index, wage index, dual-eligible share, DSH patient percentage and IPPS resident-to-bed ratio, each averaged over the cycle's performance period. Non-overlapping cycles: FY2019, FY2022, FY2025, FY2027.}\end{tabular}}\end{table}")
open('tab_panelfe.tex','w').write('\n'.join(L))
# DiD table
D=R['did']; lab=[('unc_pct','Uncompensated care / expenses'),('charity_pct','Charity care / expenses'),('baddebt_pct','Bad debt / expenses'),('mcaid_rev','Medicaid revenue share'),('mcaid_share','Medicaid day share'),('op_margin','Operating margin'),('outpt_share','Outpatient revenue share'),('log_epad','Expense per adj.\\ day (log)'),
     ('mean_ERR','Mean ERR (primary outcome)'),('ERR_AMI','ERR, AMI'),('ERR_HF','ERR, heart failure'),('ERR_PN','ERR, pneumonia'),('ERR_COPD','ERR, COPD'),('penalty_pct','HRRP penalty (\\% of base payment)'),('penalized','Penalised (0/1)')]
T=[r'''\begin{table}[H]\centering\small\caption{Effect of Medicaid expansion exposure on hospital finances and readmission performance (late-expansion vs.\ never-expansion states).}\label{tab:did}
\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrr}\toprule Outcome & Pre-expansion mean & Effect of full exposure & 95\% CI & $p$ (cluster) & $p$ (wild bootstrap)\\\midrule
\multicolumn{6}{l}{\emph{A. Hospital finances (first stage)}}\\''']
for i,(k,n) in enumerate(lab):
    if k=='mean_ERR': T.append(r'\multicolumn{6}{l}{\emph{B. Readmission performance (reduced form)}}\\')
    r=D[k]; T.append(f"{n} & {r['pre_mean']:.3f} & {r['b']:.4f} & [{r['lo']:.4f}, {r['hi']:.4f}] & {r['p']:.3f} & {r['p_wild']:.3f}\\\\")
T.append(r"\bottomrule\multicolumn{6}{p{15.5cm}}{\footnotesize Two-way fixed-effects regressions (hospital and HRRP cycle) of each outcome on the share of the cycle's performance period after the state's expansion date; 403 hospitals in nine late-expansion states (VA, ME, ID, UT, NE, OK, MO, SD, NC) and 904 hospitals in ten never-expansion states. Standard errors clustered by state (19 clusters); wild cluster restricted bootstrap with Webb weights (1,999 replications). Worksheet S-10 for reports beginning in 2023 or later uses the revised form (Part I), mapped line by line.}\end{tabular}}\end{table}")
open('tab_did.tex','w').write('\n'.join(T))
# robustness + IV
rb=R['did_robust']; names={'main':'Main specification','add_2015_16_expanders':'Adding 2015--2016 expansion states (AK, IN, PA, MT, LA)','drop_FY2027':'Excluding FY2027 (methodology change)','with_controls':'Adding time-varying hospital controls','cover_full':'Cost reports cover $\\geq$90\\% of the window','balanced':'Hospitals observed in all eight cycles','with_risk_controls':'Adding case mix, wage index and dual-eligible share'}
U=[r'''\begin{table}[H]\centering\small\caption{Robustness of the Medicaid-expansion estimates and instrumental-variable estimates.}\label{tab:didrob}
\resizebox{\textwidth}{!}{\begin{tabular}{lcc}\toprule Specification & Uncompensated care / expenses & Mean ERR\\\midrule''']
for k,n in names.items():
    a=rb['unc_pct'][k]; b=rb['mean_ERR'][k]; U.append(f"{n} & {a[0]:.4f} [{a[1]:.4f}, {a[2]:.4f}] & {b[0]:.4f} [{b[1]:.4f}, {b[2]:.4f}]\\\\")
s=R['did_split']
U.append(r'\midrule\multicolumn{3}{l}{\emph{By baseline uncompensated-care burden and safety-net status}}\\')
for k,n in [('high_baseline_unc','Above-median baseline burden'),('low_baseline_unc','Below-median baseline burden')]:
    a=s[k]['unc_pct']; b=s[k]['mean_ERR']; U.append(f"{n} & {a['b']:.4f} [{a['lo']:.4f}, {a['hi']:.4f}] & {b['b']:.4f} [{b['lo']:.4f}, {b['hi']:.4f}]\\\\")
sn=R['did_safety']
for k,n in [('safety_net','Safety-net (top quartile of dual-eligible share)'),('other','Other hospitals')]:
    a=sn[k]['unc_pct']; b=sn[k]['mean_ERR']; U.append(f"{n} & {a['b']:.4f} [{a['lo']:.4f}, {a['hi']:.4f}] & {b['b']:.4f} [{b['lo']:.4f}, {b['hi']:.4f}]\\\\")
iv=R['iv']
U.append(r'\midrule\multicolumn{3}{l}{\emph{Instrumental variables: ERR per SD of the endogenous measure}}\\')
U.append(f"Uncompensated care / expenses (first-stage $F$ = {iv['unc_pct']['firststage_F']:.0f}) & \\multicolumn{{2}}{{c}}{{{iv['unc_pct']['b_per_SD']:.4f} [{iv['unc_pct']['lo_per_SD']:.4f}, {iv['unc_pct']['hi_per_SD']:.4f}]}}\\\\")
U.append(f"Medicaid revenue share (first-stage $F$ = {iv['mcaid_rev']['firststage_F']:.0f}) & \\multicolumn{{2}}{{c}}{{{iv['mcaid_rev']['b_per_SD']:.4f} [{iv['mcaid_rev']['lo_per_SD']:.4f}, {iv['mcaid_rev']['hi_per_SD']:.4f}]}}\\\\")
U.append(r"\bottomrule\multicolumn{3}{p{15cm}}{\footnotesize Effects of full exposure with 95\% CIs clustered by state. Instruments: expansion exposure and its interaction with above-median baseline uncompensated care; hospital and cycle fixed effects.}\end{tabular}}\end{table}")
open('tab_didrob.tex','w').write('\n'.join(U))
# ML table
pc=M['per_cycle']; fw=M['forward']
V=[r'''\begin{table}[H]\centering\small\caption{Gradient boosting across eight HRRP cycles: cross-validated performance within each cycle and forward validation.}\label{tab:panelml}\scriptsize
\begin{tabular}{lcccccccc}\toprule & FY2019 & FY2020 & FY2021 & FY2022 & FY2024 & FY2025 & FY2026 & FY2027\\\midrule''']
fy=['2019','2020','2021','2022','2024','2025','2026','2027']
V.append('Hospitals & '+' & '.join(str(pc[f]['n']) for f in fy)+r'\\')
V.append('$R^2$, structure & '+' & '.join('%.3f'%pc[f]['r2_structure'] for f in fy)+r'\\')
V.append('$R^2$, structure + finance & '+' & '.join('%.3f'%pc[f]['r2_structure_finance'] for f in fy)+r'\\')
V.append('Finance share of mean $|$SHAP$|$ & '+' & '.join('%.2f'%M['shap_fin_share'][f] for f in fy)+r'\\\bottomrule\end{tabular}')
V.append(r'''\vspace{6pt}\begin{tabular}{lcc}\toprule Forward validation (trained on FY2022 with FY2019 history) & Test FY2025 & Test FY2027$^\dagger$\\\midrule''')
for k,n in [('S','Structure'),('S+F','Structure + finance'),('S+prior','Structure + prior ERR'),('S+prior+F','Structure + prior ERR + finance')]:
    V.append(f"{n} & {fw['FY2025'][k]:.3f} & {fw['FY2027'][k+'_recal']:.3f}\\\\")
g1=fw['FY2025']['gain_F_over_S']; g2=fw['FY2025']['gain_F_over_prior']; h1=fw['FY2027']['gain_F_over_prior']
g3=fw['FY2027']['gain_F_over_S']; V.append(f"Gain from finance over structure [95\\% CI] & {g1[0]:.3f} [{g1[1]:.3f}, {g1[2]:.3f}] & {g3[0]:.3f} [{g3[1]:.3f}, {g3[2]:.3f}]\\\\")
V.append(f"Gain from finance over prior ERR [95\\% CI] & {g2[0]:.3f} [{g2[1]:.3f}, {g2[2]:.3f}] & {h1[0]:.3f} [{h1[1]:.3f}, {h1[2]:.3f}]\\\\")
V.append(f"AUC for any penalty (full model) & {fw['FY2025']['auc_penalty_S+prior+F']:.2f} & {fw['FY2027']['auc_penalty_S+prior+F']:.2f}\\\\")
V.append(r"\bottomrule\multicolumn{3}{p{12.5cm}}{\footnotesize XGBoost with the thesis configuration. Structure: beds, occupancy, payer day shares, discharges, teaching intensity, rurality, emergency department, ownership, region, case mix index, wage index, dual-eligible share, DSH percentage and resident-to-bed ratio. Training and test performance periods do not overlap. $^\dagger$FY2027 uses a two-year window and adds Medicare Advantage stays; $R^2$ after intercept recalibration. Hospital bootstrap CIs (1,000 replicates); gains are computed before recalibration.}\end{tabular}\end{table}")
open('tab_panelml.tex','w').write('\n'.join(V))
print('ok')
