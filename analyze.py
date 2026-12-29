"""Run from the project folder. Reproduce estimates and build the explorer's data file."""
import pandas as pd, numpy as np, statsmodels.api as sm
from pathlib import Path
from scipy.stats import t
import json
Path('results').mkdir(exist_ok=True)
d=pd.read_csv('input/sales.csv')
f=pd.read_csv('input/features.csv')
cols=['saturation','brightness','edge','center']
out=[]
def repeat(d):
    return d[d.duplicated('artist',keep=False)].copy()
def design(d):
    return pd.get_dummies(d[['logarea','shape','oil','acrylic','house','year']],columns=['house','year'],drop_first=True,dtype=float)
def within(z,d):
    return z-z.groupby(d.artist).transform('mean')
def run(d,X,name,show):
    X=within(X,d)
    y=within(np.log(d.price),d)
    g=d.artist.nunique()
    m=sm.OLS(y,X).fit(cov_type='cluster',cov_kwds={'groups':d.artist,'use_correction':False})
    se=m.bse*np.sqrt(g/(g-1)*(len(d)-1)/(len(d)-g-X.shape[1]))
    for c,delta in show.items():
        v=m.params[c]
        b=t.ppf(.975,g-1)*se[c]
        out.append([name,len(d),g,c,delta,v,se[c],*list(100*np.expm1(np.array([v,v-b,v+b])*delta)),m.rsquared])
    return m
a=d[d.year<2020].copy()
r=repeat(a)
print('main',len(a),a.artist.nunique(),a.price.median(),a.house.value_counts(),r.price.median())
for nm,s in [('sales',r),('incl2020',repeat(d)),('trim',repeat(a[a['shape']<=np.log(3)])),('five',a[a.groupby('artist').price.transform('size')>=5])]:
    run(s,design(s),nm,dict(logarea=np.log(2),shape=np.log(2)))
# Forward validation: hold out 2019, using artist means from training only
train=a[a.year<2019]
test=a[(a.year==2019)&a.artist.isin(train.artist)].copy()
X=design(a).drop(columns=['year_2017','year_2018','year_2019'])
for name,fields in [('artist',[]),('medium_house',['oil','acrylic','house_Sothebys']),('area',['oil','acrylic','house_Sothebys','logarea']),('format',X.columns.tolist())]:
    y=np.log(train.price)
    pred=y.groupby(train.artist).mean().reindex(test.artist).to_numpy()
    if fields:
        x=X.loc[train.index,fields]
        b=np.linalg.lstsq(within(x,train),within(y,train),rcond=None)[0]
        pred+=(X.loc[test.index,fields].values-x.groupby(train.artist).mean().reindex(test.artist).values)@b
    test[name+'_pred']=np.exp(pred)
    print(name,len(test),test.artist.nunique(),np.mean(abs(pred-np.log(test.price))),np.median(abs(np.exp(pred)/test.price-1)))
test.filter(regex='price|_pred').to_csv('results/holdout.csv',index=False)
u=repeat(f)
print('images',len(f),f.artist.nunique(),len(u),u.artist.nunique(),u.price.median(),u.groupby('artist').price.nunique().eq(1).sum())
for suffix in ['','_full']:
    z=u[[c+suffix for c in cols]].copy()
    z.columns=cols
    run(u,z,'images'+suffix,dict(zip(cols,[.1,.1,.01,.1])))
results=pd.DataFrame(out,columns='model n artists term change beta se pct lo hi within_R2'.split())
print(results.round(4).to_string(index=False))
results.to_csv('results/estimates.csv',index=False)
# Aggregate for the public, omitting names and individual lot records
tables=[]
for h in ['All','Christies','Sothebys']:
    for yr in [0,2016,2017,2018,2019]:
        s=a if h=='All' else a[a.house==h]
        if yr:s=s[s.year==yr]
        bins=pd.cut(s.h*s.w,[0,2500,5000,10000,20000,np.inf],right=False)
        tables.append(dict(h=h,y=yr,n=len(s),median=s.price.median(),bars=s.groupby(bins,observed=False).price.agg(['size','median']).fillna(0).values.tolist()))
data={'tables':tables,'features':{c:sorted(f[c].round(6).tolist()) for c in cols},'estimates':results.round(5).to_dict('records')}
Path('results/data.json').write_text(json.dumps(data,allow_nan=False))
if Path('template.html').exists():
    Path('Palette.html').write_text(Path('template.html').read_text().replace('__DATA__',json.dumps(data,allow_nan=False)))
# Within the same artist, house, auction date and broad medium flags, compare
# every possible pair with a size ratio of at least 2, excluding price ties.
a['area']=a.h*a.w
keys=['artist','house','auction_date','oil','acrylic']
pairs=a.merge(a,on=keys,suffixes=('_big','_small'))
p=pairs[(pairs.area_big>=2*pairs.area_small)&(pairs.price_big!=pairs.price_small)].copy()
p['up']=p.price_big>p.price_small
print(len(p),p.artist.nunique(),p.up.sum(),p.up.mean(),p.groupby('artist').up.mean().mean())
print(p.groupby('artist').size().nlargest(4))
p[['auction_date','house','auction_lot_big','auction_lot_small','area_big','area_small','price_big','price_small','up']].to_csv('results/pairs.csv',index=False)
