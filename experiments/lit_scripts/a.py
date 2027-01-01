import pandas as pd, numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
R='/projects/sandbox/VoxShield/results/'
def eer(y,s):
    f,t,_=roc_curve(y,s); i=np.nanargmin(abs(f-(1-t))); return round(100*(f[i]+1-t[i])/2,2)
def auc(y,s): return round(roc_auc_score(y,s),3)
itw=pd.read_csv(R+'attention/itw_clip_scores.csv'); itw['y']=(itw.label=='fake').astype(int)
print('ITW label counts',itw.label.value_counts().to_dict(), 'speakers',itw.speaker.nunique())
print(itw.groupby('label').duration_s.describe().round(2))
print('AUC duration alone (higher=fake):',auc(itw.y,itw.duration_s),' neg:',auc(itw.y,-itw.duration_s))
itw['dbin']=pd.cut(itw.duration_s,[0,2,4,6,10,20,1000])
rows=[]
for b,g in itw.groupby('dbin',observed=True):
    if g.y.nunique()==2: rows.append((str(b),len(g),int(g.y.sum()),auc(g.y,g.app_rule),eer(g.y,g.app_rule),round((g[g.y==0].app_rule>0.58).mean()*100,1),round((g[g.y==1].app_rule<=0.58).mean()*100,1)))
print(pd.DataFrame(rows,columns=['dur','n','fakes','AUC','EER','real_flag%','fake_miss%']).to_string(index=False))
print('ITW overall AUC app/attn',auc(itw.y,itw.app_rule),auc(itw.y,itw.attention))
sp=[]
for s,g in itw.groupby('speaker'):
    if g.y.nunique()==2 and len(g)>=30: sp.append((s,len(g),auc(g.y,g.app_rule)))
sp=pd.DataFrame(sp,columns=['speaker','n','AUC']).sort_values('AUC'); print('per-speaker AUC n=',len(sp)); print(sp.AUC.describe().round(3)); print(sp.head(5).to_string(index=False)); print(sp.tail(5).to_string(index=False))
print('ITW fake score quantiles',itw[itw.y==1].app_rule.quantile([.1,.25,.5,.75,.9,.99]).round(4).to_dict())
print('ITW real score quantiles',itw[itw.y==0].app_rule.quantile([.1,.5,.9,.99]).round(4).to_dict())
print('fakes <0.01:',round((itw[itw.y==1].app_rule<0.01).mean()*100,1),'% ; reals<0.01:',round((itw[itw.y==0].app_rule<0.01).mean()*100,1))
asv=pd.read_csv(R+'attention/asv_eval_clip_scores.csv'); asv['y']=(asv.label=='fake').astype(int)
print('\nASV',asv.label.value_counts().to_dict())
asv['nw']=asv.n_windows.clip(upper=8)
print(asv.groupby(['label','nw']).size().unstack(0))
r=[]
for n,g in asv.groupby('nw'):
    r.append((n,len(g),int(g.y.sum()),auc(g.y,g.app_rule),eer(g.y,g.app_rule)))
print(pd.DataFrame(r,columns=['n_windows','n','fakes','AUC','EER']).to_string(index=False))
print('AUC n_windows alone',auc(asv.y,asv.n_windows),' neg',auc(asv.y,-asv.n_windows))
r=[]
real=asv[asv.y==0]
for s,g in asv[asv.y==1].groupby('system'):
    gg=pd.concat([g,real]); r.append((s,len(g),auc(gg.y,gg.app_rule),eer(gg.y,gg.app_rule),round(g.app_rule.median(),3)))
print(pd.DataFrame(r,columns=['system','n','AUC','EER','median_score']).to_string(index=False))
# probe/heldout
for name,f in [('probe run4','probe_set/results_run4_phoneband.csv'),('probe run2','probe_set/results_run2_finetune_l3l4.csv'),('heldout run4','heldout_set/results_run4_phoneband.csv'),('heldout run4 attn','heldout_set/results_run4_phoneband_attention.csv')]:
    d=pd.read_csv(R+f); d['y']=(d.label=='fake').astype(int)
    print('\n',name,'AUC',auc(d.y,d.score),'| feature AUCs:',{c:auc(d.y,d[c]) for c in ['sample_rate','duration_s','pause_db','digital_silence_pct','above_4k_pct']})
    print(' real by sr:',d[d.y==0].groupby('sample_rate').score.agg(['count','median']).round(3).to_dict('index'))
    print(' fake by sr:',d[d.y==1].groupby('sample_rate').score.agg(['count','median']).round(3).to_dict('index'))
h=pd.read_csv(R+'heldout_set/results_run4_phoneband.csv'); h['y']=(h.label=='fake').astype(int)
h['fam']=h.file.str.extract(r'fake_(?:zeroshot_)?([A-Za-z0-9]+)')[0]
print(h[h.y==1].groupby('fam').score.agg(['count','median','max']).round(3))
print(h.columns.tolist())
