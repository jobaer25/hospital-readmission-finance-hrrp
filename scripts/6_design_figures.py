import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
def box(ax,x,y,w,h,t,fc,ec,fs=8,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1',fc=fc,ec=ec,lw=1)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal',linespacing=1.3)
def arr(ax,x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=10,lw=1,color='#444'))
# flow
fig,ax=plt.subplots(figsize=(9,5.6)); ax.set_xlim(0,100); ax.set_ylim(0,78); ax.axis('off')
B1,E1,G1,O1='#eef3f8','#1f4e79','#e8f1e4','#fbf3ec'
for x0,title,ns in [(2,'Wave 2019 (pre-pandemic)\nFY2019 cost reports → FY2022 HRRP',['HRRP hospitals with ≥1 ERR\nn = 3,047','≥ 3 reportable conditions\nn = 2,913','Linked to FY2019 cost report\nn = 2,739','Analytic sample, Wave 2019\nn = 2,694']),
                    (52,'Wave 2021 (pandemic)\nFY2021 cost reports → FY2026 HRRP',['HRRP hospitals with ≥1 ERR\nn = 2,833','≥ 3 reportable conditions\nn = 2,392','Linked to FY2021 cost report\nn = 1,047','Analytic sample, Wave 2021\nn = 1,015'])]:
    ax.text(x0+21,74,title,ha='center',va='center',fontsize=9,fontweight='bold')
    for i,t in enumerate(ns):
        y=59-i*13.5; last=i==3
        box(ax,x0+3,y,36,9,t,G1 if last else B1,'#3b6e2f' if last else E1,bold=last)
        if i<3: arr(ax,x0+21,y-.3,x0+21,y-4.2)
box(ax,28,1,44,8,'Hospitals in both waves (within-hospital panel)\nn = 985',O1,'#a35a00',bold=True)
arr(ax,23,18.2,40,9.6); arr(ax,73,18.2,60,9.6)
plt.tight_layout(); plt.savefig('fig_flow.png',dpi=220); plt.close()
# design
fig,ax=plt.subplots(figsize=(10,5.6)); ax.set_xlim(0,100); ax.set_ylim(0,56); ax.axis('off')
ax.text(50,54,'Study design',ha='center',fontsize=10.5,fontweight='bold')
DB,LB,PB,MB='#dbe7f3','#e8f1e4','#f9e6d6','#f1e0e6'
ax.text(12,50.5,'1  DATA (public)',ha='center',fontsize=8.5,fontweight='bold',color='#1f4e79')
box(ax,1,39,22,9.5,'HRRP supplemental files\nFY2022 and FY2026\nERR by condition, penalty',DB,'#1f4e79')
box(ax,1,27,22,9.5,'Medicare cost reports\nFY2019 and FY2021\n(S-10, G-2, G-3, S-2, S-3)',DB,'#1f4e79')
box(ax,1,15,22,9.5,'IPPS impact files\ncase mix, wage index,\nDSH %, resident-to-bed',DB,'#1f4e79')
box(ax,1,3,22,9.5,'Hospital General Info\nownership, ED,\nmortality and safety',DB,'#1f4e79')
ax.text(38,50.5,'2  LINKED WAVES',ha='center',fontsize=8.5,fontweight='bold',color='#3b6e2f')
box(ax,28,35,20,12,'Wave 2019 (pre-pandemic)\nn = 2,694\nprimary confirmatory test',LB,'#3b6e2f')
box(ax,28,19,20,12,'Wave 2021 (pandemic)\nn = 1,015\nreplication',LB,'#3b6e2f')
box(ax,28,4,20,11,'Panel of 985 hospitals\nchanges 2019 → 2021',LB,'#3b6e2f')
ax.text(63,50.5,'3  PREDICTOR BLOCKS',ha='center',fontsize=8.5,fontweight='bold',color='#a35a00')
box(ax,53,38,20,9.5,'Financial (9)\nmargin, uncompensated care,\nMedicaid revenue, intensity',PB,'#a35a00')
box(ax,53,26,20,9.5,'Patient risk and costs (5)\ncase mix, wage index,\nDSH %, dual share, RTB',PB,'#a35a00')
box(ax,53,14,20,9.5,'Structure (11), payer (3),\nquality (4)',PB,'#a35a00')
ax.text(88,50.5,'4  MODELS & INFERENCE',ha='center',fontsize=8.5,fontweight='bold',color='#7a2a47')
box(ax,78,38,21,9.5,'Ridge · XGBoost · EBM\nrepeated CV + hold-out',MB,'#7a2a47')
box(ax,78,26,21,9.5,'SHAP · EBM shapes\nbootstrap stability',MB,'#7a2a47')
box(ax,78,14,21,9.5,'Double ML · clustered OLS\nsensitivity · multilevel',MB,'#7a2a47')
box(ax,53,2,46,8.5,'Hypotheses H1–H4 tested in both waves, in the panel,\nand for the HRRP penalty',"#ffffff",'#444')
for y in (43.5,31.5,19.5,7.5): arr(ax,23.3,y,27.7,(41 if y>38 else 25 if y>25 else 10) if y!=19.5 else 25)
for y in (41,25): arr(ax,48.3,y,52.7,y+1.5)
arr(ax,48.3,9,52.7,8)
for y in (42.5,30.5,18.5): arr(ax,73.3,y,77.7,y)
plt.tight_layout(); plt.savefig('fig_method.png',dpi=220); plt.close()
