import json
R=json.load(open('results.json'))
def sci(x):
    m,e=f"{x:.2e}".split('e'); return rf"${m}\times10^{{{int(e)}}}$"

# convergence table
rows=[]
for i,h in enumerate(R['steps']):
    rows.append(f"{h:g} & {sci(R['maxerr']['Euler'][i])} & {sci(R['maxerr']['Heun'][i])} & {sci(R['maxerr']['RK4'][i])} \\\\")
ol=R['order_last']
rows.append(r"\midrule")
rows.append(f"observed order & {ol['Euler']:.2f} & {ol['Heun']:.2f} & {ol['RK4']:.2f} \\\\")
open('tab_conv.tex','w').write("\\begin{tabular}{rccc}\\toprule\n$h$ & Euler & Heun & RK4 \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\n")

# values table h=1
T=R['tab']['1.0']
names=[('RK45 reference','ref'),('Euler','euler'),('Heun','heun'),('RK4','rk4')]
rows=[]
for nm,k in names:
    v20=T['20'][k]; v40=T['40'][k]
    rows.append(f"{nm} & {v20[0]:.4f} & {v20[1]:.4f} & {v40[0]:.4f} & {v40[1]:.4f} \\\\")
    if k=='ref': rows.append(r"\midrule")
open('tab_values.tex','w').write("\\begin{tabular}{lcccc}\\toprule\n & $A_1(20)$ & $A_2(20)$ & $A_1(40)$ & $A_2(40)$ \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\n")

# parametric tables (without terminal half-life)
for p,sym in [('k12',r'k_{12}'),('k21',r'k_{21}')]:
    rows=[]
    for r in R['param_'+p]:
        base = abs(r['value']-(0.15 if p=='k12' else 0.10))<1e-12
        v=f"{r['value']:g}"+(r" $^\ast$" if base else "")
        rows.append(f"{v} & {r['A2max']:.1f} ($t\\!=\\!{r['t_peak']:.1f}$) & {r['A1_40']:.2f} & {r['A2_40']:.2f} & {r['tot_40']:.2f} \\\\")
    open(f'tab_{p}.tex','w').write(f"\\begin{{tabular}}{{ccccc}}\\toprule\n${sym}$ & $\\max A_2$ & $A_1(40)$ & $A_2(40)$ & $A_1\\!+\\!A_2$ at 40 \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\n")
