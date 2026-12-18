"""Publication figures. Observed points, no interpolation of observations."""
from pathlib import Path
from dataclasses import dataclass,field
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from study import BUDGETS,INIT
@dataclass
class Style:
    formats:tuple=('pdf','png')
    dpi:int=600
    preview:int=135
    font:float=9.0
    tick:float=8.3
    legend:float=8.0
    line:float=1.65
    marker:float=5.3
    ribbon:float=.09
    quality_ylim:dict=field(default_factory=lambda:{'A':(.13,.66),'B':(.23,.85)})
    time_ylim:dict=field(default_factory=lambda:{'A':(-.01,.418),'B':(-.012,.581)})
    colors:dict=field(default_factory=lambda:dict(C='#183755',G='#B15116',J='#008073',
                  GB='#B25012',GD='#654993',GBLS='#08786D',GDLS='#2076B7',
                  travel='#C9D6E2',service='#12786E',base='#C56B25'))
    def settings(self):
        return {'font.family':'DejaVu Sans','font.size':self.font,'axes.labelsize':self.font,
          'xtick.labelsize':self.tick,'ytick.labelsize':self.tick,'legend.fontsize':self.legend,
          'figure.dpi':self.preview,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.65,
          'lines.linewidth':self.line,'lines.markersize':self.marker,'lines.antialiased':True,
          'lines.solid_capstyle':'round','axes.spines.top':False,'axes.spines.right':False,
          'axes.edgecolor':'#82919F','text.color':'#172E44','axes.labelcolor':'#172E44',
          'xtick.color':'#364E65','ytick.color':'#364E65','legend.frameon':False,
          'axes.axisbelow':True,'pgf.texsystem':'xelatex','pgf.rcfonts':False}
def grid(ax):
    ax.grid(axis='y',lw=.52,color='#DFE6EC')
    ax.tick_params(length=2.5,pad=3)
def pair(h=3.0):
    f,aa=plt.subplots(1,2,figsize=(7.55,h))
    f.subplots_adjust(left=.084,right=.977,wspace=.24,top=.78,bottom=.21)
    for j,a in enumerate(aa):
        grid(a);a.set_title('('+chr(97+j)+')  Experiment '+('AB'[j]),loc='left',fontsize=9.4,fontweight='bold',pad=6)
    return f,aa
def shared(f,ax,n=3):
    f.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=n,columnspacing=1.5,handlelength=2.2)
def quality(d,s,e):
    f,a=plt.subplots(figsize=(3.92,3.18));grid(a)
    f.subplots_adjust(left=.162,right=.969,bottom=.25,top=.851)
    z=d['paired'];g=z[(z.exp==e)&z.cert].groupby('n')
    x=g.size().index.to_numpy()
    for key,name,m,ls in [('C','Optimum','o','-'),('J','Best LS','s','--'),('G','Best greedy','^',':')]:
        y=g[key].mean().values;sd=g[key].std().values
        if s.ribbon:a.fill_between(x,y-sd,y+sd,color=s.colors[key],alpha=s.ribbon,lw=0)
        a.plot(x,y,ls,marker=m,label=name,color=s.colors[key],mec='white',mew=.5)
    a.set_xticks(x,[f'{v}\n({k})' for v,k in zip(x,g.size())])
    a.set(xlim=(18,62),ylim=s.quality_ylim[e],ylabel='Normalized benefit',xlabel='Requests (certified instances)')
    f.legend(loc='upper center',ncol=3,handlelength=1.7,columnspacing=1.05,handletextpad=.42)
    return f
def totals(d,s):
    f,aa=pair(3.24);f.subplots_adjust(bottom=.255)
    for e,a in zip('AB',aa):
        q=d['quality'];v=q[(q.exp==e)&(q.n!='All')]
        for k,m,lab in [('G','^','Best greedy'),('J','s','Best after LS')]:
            a.plot(v.n.astype(int),v[k+'_gap'],marker=m,label=lab,color=s.colors[k],mec='white',mew=.45)
        a.set_xticks(v.n.astype(int),[f'{i}\n({j})' for i,j in zip(v.n,v.cert)])
        a.set(xlabel='Requests (certified instances)',ylim=(0,17),yticks=[0,4,8,12,16])
    aa[0].set_ylabel('Shortfall from mean optimum (%)');shared(f,aa[0],2);return f

def starts(d,s):
    f,aa=pair(3.1)
    for e,a in zip('AB',aa):
        q=d['quality'];u=q[(q.exp==e)&(q.n!='All')]
        for k,n,m,ls in [('GB','GB','o','--'),('GD','GD','s','--'),('GBLS','GB + LS','^','-'),('GDLS','GD + LS','D','-')]:
            a.plot(u.n.astype(int),u[k+'_gap'],ls,label=n,color=s.colors[k],marker=m,mec='white',mew=.45)
        a.set(ylim=(0,21),xticks=[20,30,40,50,60],xlabel='Requests',yticks=[0,5,10,15,20])
    aa[0].set_ylabel('Shortfall from mean optimum (%)');shared(f,aa[0],4);return f
def budget(d,s,reference=False):
    f,aa=pair(3.12)
    for e,a in zip('AB',aa):
        h=d['checkpoints'];t=BUDGETS[e]
        for name,k,lab,mark,ls in zip(INIT,['C','GB','GD'],['Cold','GB start','GD start'],['o','s','^'],['-','--',':']):
            v=h[(h.exp==e)&(h.method==name)]
            x=np.arange(len(t),dtype=float)
            if reference:
                j=INIT.index(name)
                a.bar(x+(j-1)*.25,v.beats_J,.235,color=s.colors[k],label=lab)
            else:
                a.plot(x,v.available,ls,color=s.colors[k],label=lab,marker=mark,
                       ms=s.marker+(2 if k=='GB' else 0),mec='white',mew=.43)
        if not reference:
            g=d['paired'];a.axhline(g[g.exp==e].J.mean(),ls='-.',color=s.colors['J'],lw=s.line*.88,label='Final LS reference')
        a.set_xticks(x,[str(v) for v in t]);a.set_xlabel('Elapsed solve time (s)')
        if reference:a.set(ylim=(0,155),yticks=[0,30,60,90,120,150])
        else:a.set_ylim(*s.time_ylim[e])
    aa[0].set_ylabel('Plans above final LS (of 150)' if reference else 'Mean available benefit')
    shared(f,aa[0],3 if reference else 4);return f
def effort(d,s,e):
    f,aa=pair();v=d['paired'];v=v[v.exp==e]
    for i,a in enumerate(aa):
        a.set_title(['(a)  Requests','(b)  Binary variables'][i],loc='left',fontsize=9.5,fontweight='bold')
        x=v.n+(v.seed-15.5)*.135 if i==0 else v.variables/1000
        for b,m,c,l in [(True,'o','C','Certified'),(False,'x','G','Uncertified')]:
            k=v.cert==b
            if k.any():a.scatter(x[k],v.solve[k],s=10,marker=m,lw=.9,alpha=.62,color=s.colors[c],label=l)
        a.set_yscale('log');a.axhline(max(BUDGETS[e]),ls='--',color=s.colors['GD'],lw=1.25,label='Requested limit')
        a.grid(axis='y',ls=':',color='#CCD7E0')
    w=v.groupby('n').solve.quantile([.25,.50,.75]).unstack()
    aa[0].errorbar(w.index,w[.50],yerr=[w[.5]-w[.25],w[.75]-w[.5]],fmt='D',capsize=4,color=s.colors['J'],mec='white',mew=.7,label='Median and IQR')
    aa[0].set(xticks=w.index,xlabel='Requests',ylabel='Solver time (s, log scale)')
    aa[1].set_xlabel('Binary variables (thousands)');shared(f,aa[0],4);return f
def certify(d,s):
    f,aa=pair(3.16)
    for e,a in zip('AB',aa):
        v=d['certification'];v=v[(v.exp==e)&(v.method=='Cold')];t=BUDGETS[e]
        for (n,g),k,m in zip(v.groupby('n'),['C','G','J','GD','GDLS'],['o','s','^','D','v']):
            a.plot(range(len(t)),g.certified*100/30,color=s.colors[k],marker=m,mec='white',mew=.5,label=str(n)+' tasks')
        for h in [80,95]:a.axhline(h,ls='--',lw=.8,color='#687784')
        a.set(ylim=(-4,105),xticks=range(len(t)),xticklabels=t,xlabel='Requested limit (s)',yticks=[0,20,40,60,80,100])
    aa[0].set_ylabel('Certified (%)');shared(f,aa[0],5);return f
def impact(d,s):
    f,aa=pair(3.42);a,b=aa;f.subplots_adjust(left=.078,right=.962,wspace=.26,bottom=.19,top=.79)
    a.set_title('(a)  Benefit earned by completion',loc='left',fontsize=9.1,fontweight='bold')
    b.set_title('(b)  Cost of requiring service',loc='left',fontsize=9.1,fontweight='bold')
    u=d['case_curve']
    if not (np.allclose(u['GB'],u['GD']) and np.allclose(u['GB+LS'],u['GD+LS'])):raise ValueError('Do not pool distinct trajectories')
    for k,key,name,ls in [('GB','G','GB / GD',':'),('GB+LS','J','GB + LS / GD + LS','--'),('TTAP','C','Optimal plan','-')]:
        a.step(u.index,u[k],where='post',label=name,color=s.colors[key],ls=ls)
    a.set(xlim=(0,127),ylim=(-.01,.625),xticks=[0,30,60,90,120],xlabel='Mission time (min)',ylabel='Cumulative benefit')
    shared(f,a)
    v=d['case_summary'].loc[['N29','N30','N30-122'],'loss']
    b.barh([2,1,0],v,height=.48,color=[s.colors[k] for k in ['J','C','GD']])
    for i,k in enumerate(v):b.text(k+.09,2-i,f'{k:.3f}%',va='center',size=s.tick)
    b.set(xlim=(0,6.25),ylim=(-.6,2.6),yticks=[2,1,0],yticklabels=['29','30','30*'],xlabel='Loss from optimum (%)')
    b.grid(axis='y',visible=False);b.grid(axis='x',lw=.52,color='#DFE6EC')
    return f

def gantt(d,s,keys):
    f,aa=plt.subplots(len(keys),1,sharex=True,figsize=(7.52,1.50*len(keys)+.74),squeeze=False)
    f.subplots_adjust(left=.065,right=.978,hspace=.38,top=1-.55/(1.5*len(keys)+.74),bottom=.51/(1.5*len(keys)+.74))
    for a,k in zip(aa.flat,keys):
        r=d['case_summary'].loc[k];events=d['routes'][k]
        a.set_title(f'{k}      {int(r.N)} tasks     Z = {r.Z:.5f}     base ready: {int(r.end)} min',
                    loc='left',pad=3,fontweight='bold',fontsize=8.8)
        for _,row in events.iterrows():
            y=int(row['Helo ID']);t=row['Start Time'];end=row['Completion Time'];w=row['Service Time']
            is_job=row['Status']=='Task Executed'
            a.barh(y,end-t-w,left=t,height=.79,color=s.colors['travel'],lw=0)
            a.barh(y,w,left=end-w,height=.79,color=s.colors['service' if is_job else 'base'],lw=0)
            if is_job:a.text(end-w/2,y,str(int(row['Task ID'])),fontsize=min(7.1,s.tick),color='white',ha='center',va='center')
        a.set(yticks=range(1,7),yticklabels=['H'+str(i) for i in range(1,7)],xlim=(0,128),ylim=(6.6,.4),
              xticks=range(0,121,10));a.tick_params(axis='y',length=0,labelsize=min(7.6,s.tick))
        a.grid(axis='x',lw=.46,color='#DBE3EB')
    aa[-1,0].set_xlabel('Mission time (min)')
    f.legend(handles=[Patch(color=s.colors[k],label=n) for k,n in
                      [('travel','Travel + grid rounding'),('service','Task ID'),('base','Base recovery')]],
             loc='upper center',ncol=3)
    return f
def pilotplot(d,s):
    v=d['pilot'];g=v[v.seconds==60]
    f,a=plt.subplots(figsize=(7.48,2.9));f.subplots_adjust(left=.11,bottom=.17,top=.81,right=.945);grid(a)
    x=np.arange(len(g));c=s.colors
    a.bar(x-.17,g.seed,.32,color='#ACBCCD',label='Retained at start')
    a.bar(x+.17,g.available,.32,color=c['J'],label='Available at 60 s')
    optimum=d['case_summary'].loc['TTAP','Z']
    a.axhline(optimum,color=c['C'],ls='--',lw=1,label='Certified reference')
    a.set(xticks=x,xticklabels=[k.replace('LS',' + LS') for k in g.method],ylim=(0,.70),ylabel='Normalized benefit')
    for j,r in enumerate(g.itertuples()):
        a.text(j+.17,r.available+.025,f'{r.available:.4f}'+(' *' if r.certified else ''),ha='center',fontsize=s.tick)
        if r.seed:a.text(j-.17,r.seed-.055,f'{r.seed:.4f}',ha='center',fontsize=s.tick-.7)
    shared(f,a);return f

def entries(d,s):
    return {'Talcahuano_starts':lambda:pilotplot(d,s),'Fig01_A_quality':lambda:quality(d,s,'A'),'Fig03_B_quality':lambda:quality(d,s,'B'),
        'Fig02_A_effort':lambda:effort(d,s,'A'),'Fig04_B_effort':lambda:effort(d,s,'B'),
        'LS_quality':lambda:totals(d,s),'LS_seeds':lambda:starts(d,s),'Fig05_AB_cold_budget':lambda:certify(d,s),
        'AB14_observed_available_benefit':lambda:budget(d,s),'AB_better_than_LS':lambda:budget(d,s,True),
        'Fig08_Talcahuano_benefit':lambda:impact(d,s),
        'Fig09_Talcahuano_gantt':lambda:gantt(d,s,['GB','GD','GB+LS','GD+LS','TTAP']),
        'Talcahuano_limits':lambda:gantt(d,s,['TTAP','N29','N30','N30-122'])}
def export(d,s=None,directory='build/figures',only=None,show=False):
    """Pass a list of names in only to regenerate part of the figure set."""
    s=s or Style();path=Path(directory);path.mkdir(exist_ok=True,parents=True)
    made=[];makers=entries(d,s)
    with mpl.rc_context(s.settings()):
        for name in only if only is not None else makers:
            fig=makers[name]()
            try:
                for ext in s.formats:
                    if ext not in ('png','svg','pdf','pgf','tiff'):raise ValueError(ext)
                    outfile=path/(name+'.'+ext)
                    fig.savefig(outfile,dpi=s.dpi,facecolor='white')
                    made.append(outfile)
                if show:
                    from IPython.display import display
                    display(fig)
            finally:plt.close(fig)
    return made
