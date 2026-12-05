"""Відтворювана перевірка та однофакторне дослідження варіанту 2 курсової роботи.
Python 3; pip install scipy matplotlib; python experiments.py
Потрібно, щоб conveyor.py знаходився в тій самій папці. Усі результати знаходяться в results/.
"""
from dataclasses import replace
from pathlib import Path
import csv
import math
import statistics as st
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from conveyor import Parameters, simulate, tests

OUT = Path(__file__).resolve().parent/"results"
OUT.mkdir(exist_ok=True)
H = 10_000
ALPHA = 0.05
PILOT_N = 20
TARGETS = {"p_empty":0.0025, "q1_mean":10, "q2_mean":10,
           "q1_max":20, "q2_max":20, "items_per_min":0.005}
MODES = (10, 20)
METRICS = tuple(TARGETS)
BASE = Parameters(horizon=H)

def write_csv(name, rows):
    with (OUT/name).open("w", encoding="utf-8-sig", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run(p, seed):
    r = simulate(p, seed)
    return dict(seed=seed, horizon=p.horizon, interval1=p.interval1,
                deviation1=p.deviation1, batch1=p.batch1, interval2=p.interval2,
                deviation2=p.deviation2, batch2=p.batch2,
                section_size=p.section_size, section_period=p.section_period,
                slots=r.slots, filled=r.filled, completed=r.completed,
                empty=r.empty, in_assembly=r.filled-r.completed,
                p_empty=r.p_empty, q1_mean=r.q1_mean, q2_mean=r.q2_mean,
                q1_max=r.q1_max, q2_max=r.q2_max, q1_final=r.q1_final,
                q2_final=r.q2_final, arrivals1=r.arrivals1, arrivals2=r.arrivals2,
                items_per_min=r.throughput*2*p.section_size)

def vals(rows, m):
    return [r[m] for r in rows]

def describe(xs):
    n=len(xs); m=st.mean(xs); s=st.stdev(xs)
    half=stats.t.ppf(1-ALPHA/2,n-1)*s/math.sqrt(n)
    return dict(n=n,mean=m,sd=s,variance=s*s,ci_half=half,
                ci_low=m-half,ci_high=m+half,min=min(xs),max=max(xs))

def verification():
    # Один фізичний фактор змінився відносно базового рівня. Період — це фізичний параметр, 
    # який використовується як у процесі T3 (надходження секцій), так і в процесі T4 (складання).
    cases = [
        ("base",BASE),
        ("interval1=8",replace(BASE,interval1=8)),
        ("interval2=30",replace(BASE,interval2=30)),
        ("deviation1=2",replace(BASE,deviation1=2)),
        ("deviation2=10",replace(BASE,deviation2=10)),
        ("batch1=4",replace(BASE,batch1=4)),
        ("batch2=15",replace(BASE,batch2=15)),
        ("section_size=15",replace(BASE,section_size=15)),
        ("section_period=15",replace(BASE,section_period=15)),
    ]
    raw=[]; summary=[]
    for name,p in cases:
        # Однакові чотири початкові значення (seeds) для всіх випадків — задля діагностичного порівняння;
        # незалежні повторення в межах кожного випадку (не використовуються для дисперсійного аналізу (ANOVA) для незалежних груп).
        rows=[dict(case=name,**run(p,seed)) for seed in (101,202,303,404)]
        raw.extend(rows)
        row=dict(case=name,interval1=p.interval1,deviation1=p.deviation1,batch1=p.batch1,
                 interval2=p.interval2,deviation2=p.deviation2,batch2=p.batch2,
                 section_size=p.section_size,section_period=p.section_period,n=len(rows))
        for m in METRICS+("slots","filled","completed","empty"):
            row[m]=st.mean(vals(rows,m))
        summary.append(row)
    write_csv("verification_runs.csv",raw)
    write_csv("verification_summary.csv",summary)
    return summary

def horizon_study():
    # Спільні траєкторії для різних горизонтів дозволяють побачити зміни зі зростанням H.
    raw=[]; summary=[]
    for size in MODES:
        for h in (500,1000,2000,5000,H,20000):
            p=replace(BASE,section_size=size,section_period=size,horizon=h)
            rows=[dict(mode=size,**run(p,500_000+size*10_000+i)) for i in range(20)]
            raw.extend(rows)
            for m in METRICS:
                summary.append(dict(mode=size,horizon=h,metric=m,**describe(vals(rows,m))))
    write_csv("horizon_runs.csv",raw)
    write_csv("horizon_summary.csv",summary)
    return summary

def pilot():
    raw=[]; summary=[]
    for size in MODES:
        p=replace(BASE,section_size=size,section_period=size)
        rows=[dict(mode=size,**run(p,10_000+size*100_000+i)) for i in range(PILOT_N)]
        raw.extend(rows)
        for metric,eps in TARGETS.items():
            d=describe(vals(rows,metric))
            n_clt=math.ceil((1.96*d["sd"]/eps)**2)
            n_chebyshev=math.ceil(d["variance"]/(ALPHA*eps**2))
            summary.append(dict(mode=size,metric=metric,epsilon=eps,
                                n_clt=n_clt,n_chebyshev=n_chebyshev,**d))
    write_csv("pilot_runs.csv",raw)
    write_csv("pilot_precision.csv",summary)
    return summary

def experiment(pilot_rows):
    required=max(row["n_clt"] for row in pilot_rows)
    # Обераємо фіксований дизайн, перш ніж створювати будь-які нові основні зразки.
    n=max(100,10*math.ceil(1.5*required/10))
    raw=[]; summary=[]; groups={}
    for size in MODES:
        p=replace(BASE,section_size=size,section_period=size)
        rows=[dict(mode=size,**run(p,9_000_000+size*100_000+i)) for i in range(n)]
        groups[size]=rows
        raw.extend(rows)
        for m in METRICS+("slots","filled","completed","empty","q1_final","q2_final"):
            d=describe(vals(rows,m))
            eps=TARGETS.get(m)
            summary.append(dict(mode=size,metric=m,epsilon="" if eps is None else eps,
                             precision_ok="" if eps is None else d["ci_half"]<=eps,**d))
    write_csv("experiment_runs.csv",raw)
    write_csv("experiment_summary.csv",summary)
    comparisons=[]
    for m in METRICS:
        x=vals(groups[10],m); y=vals(groups[20],m)
        a,b=st.mean(x),st.mean(y); vx,vy=st.variance(x),st.variance(y)
        levene=stats.levene(x,y,center="median")
        # Звичайний однофакторний дисперсійний аналіз (один фактор із двома рівнями),
        # а також його стійкий (robust) аналог для двох груп — тест Велча, — щоб уникнути припущення про рівність дисперсій.
        anova=stats.f_oneway(x,y)
        welch=stats.ttest_ind(y,x,equal_var=False)
        se=math.sqrt(vx/n+vy/n)
        df=(vx/n+vy/n)**2/((vx/n)**2/(n-1)+(vy/n)**2/(n-1))
        half=stats.t.ppf(1-ALPHA/2,df)*se
        grand=(a+b)/2
        ss_factor=n*((a-grand)**2+(b-grand)**2)
        ss_error=(n-1)*(vx+vy)
        comparisons.append(dict(metric=m,mean_10=a,mean_20=b,delta_20_minus_10=b-a,
                        delta_percent=(b-a)/a*100,delta_ci_low=b-a-half,
                        delta_ci_high=b-a+half,levene_stat=float(levene.statistic),
                        levene_p=float(levene.pvalue),anova_ss_factor=ss_factor,
                        anova_df_factor=1,anova_ss_error=ss_error,
                        anova_df_error=2*n-2,anova_f=float(anova.statistic),
                        anova_p=float(anova.pvalue),welch_t=float(welch.statistic),
                        welch_df=df,welch_p=float(welch.pvalue)))
    write_csv("comparisons.csv",comparisons)
    return n,summary,comparisons

def plots(horizon, final):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False})
    colors={10:"#236283",20:"#c47a39"}
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for mode in MODES:
        for ax,metric,title in zip(axs,("q1_mean","q2_mean"),("Черга 1","Черга 2")):
            rr=[r for r in horizon if r["mode"]==mode and r["metric"]==metric]
            ax.errorbar([r["horizon"] for r in rr],[r["mean"] for r in rr],
                        yerr=[r["ci_half"] for r in rr], marker="o",
                        capsize=3,color=colors[mode],label=f"{mode}/{mode}")
            ax.set_title(title); ax.set_xlabel("Тривалість прогону, хв")
            ax.set_ylabel("Середня кількість виробів"); ax.grid(alpha=.22)
            ax.legend(frameon=False)
    fig.suptitle("Залежність середніх черг від тривалості прогону (20 повторів)")
    fig.savefig(OUT/"horizon.png",dpi=180); plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ax,metric,title,scale,ylabel in [
        (axs[0,0],"p_empty","Ймовірність пропуску",100,"%"),
        (axs[0,1],"items_per_min","Продуктивність (завершені вироби)",1,"виробів/хв"),
        (axs[1,0],"q1_mean","Середня черга 1",1,"виробів"),
        (axs[1,1],"q2_mean","Середня черга 2",1,"виробів")]:
        rr=[next(r for r in final if r["mode"]==m and r["metric"]==metric) for m in MODES]
        bars=ax.bar(["10/10","20/20"],[r["mean"]*scale for r in rr],
                    yerr=[r["ci_half"]*scale for r in rr],
                    color=[colors[m] for m in MODES],width=.58,capsize=5)
        ax.bar_label(bars,fmt="%.3f" if metric=="items_per_min" else "%.2f",
                     padding=12,fontsize=9)
        ax.set_ylim(0, max((r["mean"]+r["ci_half"])*scale for r in rr)*1.24)
        ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis="y",alpha=.22)
    fig.suptitle("Порівняння конфігурацій — середнє та 95% довірчий інтервал")
    fig.savefig(OUT/"comparison.png",dpi=180); plt.close(fig)

def main():
    tests()
    verification()
    print("Verification done")
    horizon=horizon_study()
    print("Horizon study done")
    p=pilot()
    n,final,cmp=experiment(p)
    plots(horizon,final)
    print(f"Pilot max n CLT = {max(r['n_clt'] for r in p)}; selected n = {n}")
    for m in METRICS:
        c=next(r for r in cmp if r['metric']==m)
        print(f"{m:14} 10/10={c['mean_10']:.5f}  20/20={c['mean_20']:.5f} "
              f"delta={c['delta_20_minus_10']:.5f} p(Welch)={c['welch_p']:.5g}")
    print("Precision goals satisfied:",all(r["precision_ok"] for r in final if r["epsilon"]!=""))
    print("Results:",OUT)

if __name__=="__main__":
    main()
