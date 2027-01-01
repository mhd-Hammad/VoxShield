import pandas as pd, numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
R='/projects/sandbox/VoxShield/results/'
def eer(y,s):
    f,t,_=roc_curve(y,s); i=np.nanargmin(abs(f-(1-t))); return round(100*(f[i]+1-t[i])/2,2)
def auc(y,s): return round(roc_auc_score(y,s),3)
d=pd.read_csv(R+'attention/itw_clip_scores.csv'); d['y']=(d.label=='fake').astype(int)
print('== PATH 7: length ==')
d['nwb']=pd.cut(d.n_windows,[0,1,2,4,8,100])
t=[]
for b,g in d.groupby('nwb',observed=True):
    r=g[g.y==0]; f=g[g.y==1]
    t.append((str(b),len(g),round(r.app_rule.median(),4),round(r.app_rule.quantile(.9),3),round(f.app_rule.median(),3),round(r.attention.median(),5),round(r.attention.quantile(.9),3),round((r.attention>0.506).mean()*100,1),round((f.attention<=0.506).mean()*100,1)))
print(pd.DataFrame(t,columns=['n_win','n','real_med_top3','real_p90_top3','fake_med_top3','real_med_att','real_p90_att','real_flag%_att','fake_miss%_att']).to_string(index=False))
# per-length-bin rank normalisation (oracle) -> pooled EER
d['r_app']=d.groupby('nwb',observed=True).app_rule.rank(pct=True)
d['r_att']=d.groupby('nwb',observed=True).attention.rank(pct=True)
print('pooled EER app/att:',eer(d.y,d.app_rule),eer(d.y,d.attention),' | per-length rank-normalised (oracle):',eer(d.y,d.r_app),eer(d.y,d.r_att))
# threshold at 5% real FPR per bin vs global
thr=d[d.y==0].app_rule.quantile(.95)
print('global thr for 5% real FPR (top3):',round(thr,3))
rows=[]
for b,g in d.groupby('nwb',observed=True):
    r=g[g.y==0]; f=g[g.y==1]
    rows.append((str(b),round((r.app_rule>thr).mean()*100,1),round((f.app_rule<=thr).mean()*100,1),round(r.app_rule.quantile(.95),3)))
print(pd.DataFrame(rows,columns=['n_win','real_flag%_at_global_thr','fake_miss%','own_5%_thr']).to_string(index=False))
print('\n== PATH 6: speakers ==')
rows=[]
for s,g in d.groupby('speaker'):
    r=g[g.y==0]; f=g[g.y==1]
    if len(r)>=10 and len(f)>=10:
        rows.append((s,len(r),len(f),auc(g.y,g.app_rule),round(r.app_rule.median(),4),round(f.app_rule.median(),4),round(r.duration_s.median(),2),round(f.duration_s.median(),2)))
sp=pd.DataFrame(rows,columns=['speaker','n_real','n_fake','AUC','real_med','fake_med','real_dur','fake_dur'])
sp['dur_gap']=sp.fake_dur-sp.real_dur
print('speakers with >=10 of each class:',len(sp))
print('AUC<0.5:',(sp.AUC<0.5).sum(),' AUC<0.7:',(sp.AUC<0.7).sum(),' AUC>0.9:',(sp.AUC>0.9).sum())
print('corr(AUC, real_med)=',round(sp.AUC.corr(sp.real_med,method='spearman'),2),' corr(AUC,fake_med)=',round(sp.AUC.corr(sp.fake_med,method='spearman'),2),' corr(AUC,dur_gap)=',round(sp.AUC.corr(sp.dur_gap,method='spearman'),2),' corr(AUC,n_real)=',round(sp.AUC.corr(sp.n_real,method='spearman'),2))
print(sp.sort_values('AUC').head(8).to_string(index=False))
print(sp.sort_values('AUC').tail(5).to_string(index=False))
# oracle per-speaker rank normalization
d['r_sp']=d.groupby('speaker').app_rule.rank(pct=True)
print('pooled EER:',eer(d.y,d.app_rule),' per-speaker rank-normalised (oracle):',eer(d.y,d.r_sp))
# mean within-speaker AUC vs pooled
w=[]
for s,g in d.groupby('speaker'):
    if g.y.nunique()==2: w.append((len(g),auc(g.y,g.app_rule)))
w=np.array(w); print('weighted mean within-speaker AUC',round(np.average(w[:,1],weights=w[:,0]),3),' pooled AUC',auc(d.y,d.app_rule))
# speaker-level real-vs-real shift
rs=d[d.y==0].groupby('speaker').app_rule.median()
print('speaker median REAL score: min/median/max',round(rs.min(),4),round(rs.median(),4),round(rs.max(),4),' n_speakers',len(rs))
print('\n== PATH 4 sanity: attention concentration ==')
for b,g in d.groupby('nwb',observed=True):
    print(str(b),'median top weight real/fake',round(g[g.y==0].top_window_weight.median(),3),round(g[g.y==1].top_window_weight.median(),3), ' uniform=',round(1/ max(1,g.n_windows.median()),3))
