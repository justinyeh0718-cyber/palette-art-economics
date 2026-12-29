"""Run after analyze.py. No test data enter the training regressions."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import t
d=pd.read_csv('input/sales.csv',dtype={'auction_lot':str})
d=d[d.year<2020].copy()
tst=d[(d.year==2019)&d.artist.isin(d[d.year<2019].artist)].copy()
pred=pd.read_csv('results/holdout.csv')
assert np.allclose(tst.price,pred.price)
for c in pred.columns:tst[c]=pred[c].values
key=['house','auction_date','auction_lot']
if not Path('input/estimates.csv').exists() or not Path('input/training.csv').exists():
    raw=[]
    for house in ('Christies','Sothebys'):
        u=pd.read_csv('input/'+house.lower()+'.csv',dtype=str)
        u.columns=u.columns.str.lower()
        u['house']=house
        for part in ('low','high'):
            u[part]=pd.to_numeric(u[part+'_estimate'+('_dollar' if house=='Sothebys' else '')],errors='coerce')
        raw.append(u[key+['low','high']])
    tst[key].merge(pd.concat(raw),on=key,how='left',validate='1:1').to_csv('input/estimates.csv',index=False)
z=tst.merge(pd.read_csv('input/estimates.csv',dtype={'auction_lot':str}),on=key,validate='1:1')
z=z[(z.low>0)&(z.high>=z.low)].copy()
z['mid']=(z.low+z.high)/2
z['geom']=np.sqrt(z.low*z.high)
print('common sample',len(z),z.artist.nunique())
def errs(v):
    return abs(np.log(v/z.price))
for c in ['artist_pred','medium_house_pred','area_pred','format_pred','mid','geom']:
    print(c,np.median(abs(z[c]/z.price-1))*100,errs(z[c]).mean(),np.mean(errs(z[c])<errs(z.area_pred)))
print('range',sum(z.price<z.low),sum(z.price>z.high),sum(z.price.between(z.low,z.high)))
print('mean error by house',z.assign(area=errs(z.area_pred),midpoint=errs(z.mid)).groupby('house')[['area','midpoint']].agg(['size','mean']))
# Cluster bootstrap. Resample artists with all their test lots, fixing trained predictions.
rng=np.random.default_rng(20261229)
for a,b in [('medium_house_pred','area_pred'),('area_pred','mid')]:
    g=(errs(z[a])-errs(z[b])).groupby(z.artist).agg(['sum','size']).values
    v=g[rng.integers(0,len(g),(10000,len(g)))].sum(1)
    print(a,b,'mean improvement',g[:,0].sum()/g[:,1].sum(),'interval',np.quantile(v[:,0]/v[:,1],[.025,.975]),'artist weighted',np.mean(g[:,0]/g[:,1]))
# Restricted slope one: replace log prices with log price per area, then add log area back.
tr=d[d.year<2019]
te=tst
x=pd.get_dummies(d[['house','oil','acrylic']],drop_first=True,dtype=float)
X=x.loc[tr.index]
y=np.log(tr.price)-tr.logarea
beta=np.linalg.lstsq(X-X.groupby(tr.artist).transform('mean'),y-y.groupby(tr.artist).transform('mean'),rcond=None)[0]
p=te.logarea.values+y.groupby(tr.artist).mean().reindex(te.artist).values+(x.loc[te.index].values-X.groupby(tr.artist).mean().reindex(te.artist).values)@beta
print('unit model',np.median(abs(np.exp(p)/te.price-1))*100,np.mean(abs(p-np.log(te.price))))
print('training beta',np.linalg.lstsq(tr[['logarea','oil','acrylic']].join(X[['house_Sothebys']]).groupby(tr.artist).transform(lambda v:v-v.mean()),np.log(tr.price)-np.log(tr.price).groupby(tr.artist).transform('mean'),rcond=None)[0])
print('adding area helps',sum(abs(np.log(te.area_pred/te.price))<abs(np.log(te.medium_house_pred/te.price))))
print('earlier counts',te.artist.map(tr.artist.value_counts()).value_counts().head())
z[key+['price','low','high','area_pred','mid']].to_csv('results/benchmark.csv',index=False)
# Does size improve a forecast that already uses a catalogue estimate?
# Save only reduced ranges for training. They follow the sales file via the same keys.
if not Path('input/training.csv').exists():
    tr[key].merge(pd.concat(raw),on=key,how='left',validate='1:1').to_csv('input/training.csv',index=False)
train=tr.merge(pd.read_csv('input/training.csv',dtype={'auction_lot':str}),on=key,validate='1:1')
train=train[(train.low>0)&(train.high>=train.low)].copy()
train['mid']=(train.low+train.high)/2
print('usable training',len(train))
def design(u,area):
    a=[np.ones(len(u)),np.log(u.mid),(u.house=='Sothebys').astype(float)]
    if area:a.append(u.logarea)
    return np.column_stack(a)
for area in [False,True]:
    b=np.linalg.lstsq(design(train,area),np.log(train.price),rcond=None)[0]
    col='adjusted_size' if area else 'adjusted'
    z[col]=np.exp(design(z,area)@b)
    print(col,b,np.median(abs(z[col]/z.price-1))*100,errs(z[col]).mean())
g=(errs(z.adjusted)-errs(z.adjusted_size)).groupby(z.artist).agg(['sum','size']).values
v=g[rng.integers(0,len(g),(10000,len(g)))].sum(1)
print('incremental gain',g[:,0].sum()/g[:,1].sum(),np.quantile(v[:,0]/v[:,1],[.025,.975]))
z[key+['price','low','high','area_pred','mid','adjusted','adjusted_size']].to_csv('results/benchmark.csv',index=False)
