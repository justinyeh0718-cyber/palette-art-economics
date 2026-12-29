"""Read public source files or retrieve them for an exact rebuild."""
from pathlib import Path
from hashlib import sha256
import requests,zipfile
import pandas as pd
import numpy as np
from PIL import Image
from io import BytesIO
root=Path('input')
root.mkdir(exist_ok=True)
base='https://raw.githubusercontent.com/solaris-2578/Art-Auction-Price-Prediction/4bb1585d06595bba8cac70da0d22fccfb0251a0f/Data/01_DataWrangling/HK_'
def fetch(name,url,check):
    path=root/name
    if not path.exists():
        with requests.get(url,stream=True,timeout=150) as r:
            r.raise_for_status()
            with path.open('wb') as f:
                for chunk in r.iter_content(1024**2):f.write(chunk)
    with path.open('rb') as f:
        h=sha256()
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    if h.hexdigest()!=check:raise ValueError('Source version changed or download failed: '+name)
    return path
a=pd.read_csv(fetch('christies.csv',base+'Christies_2016-2020.csv','9f4da4cdb95cd800947e32aaf1fc981fdd3141794b26fd622ab98c63a5e1cfea'))
b=pd.read_csv(fetch('sothebys.csv',base+'Sothebys_2016-2020.csv','33d4b7371e7316f3df64083852b7cc65571e063b804e721f93a4d4816b989313'))
a.columns=a.columns.str.lower()
b.columns=b.columns.str.lower()
a=a.rename(columns={'medium_clean':'category','sales_price_dollar':'sales_dollar','size':'size_cm'})
a['house']='Christies'
b['house']='Sothebys'
d=pd.concat([a,b],ignore_index=True)
d=d[d.category.isin(['Painting','Paintings'])].copy()
d['price']=pd.to_numeric(d.sales_dollar,errors='coerce')
d['year']=pd.to_datetime(d.auction_date.str.split('-').str[0],format='mixed').dt.year
d['artist']=d.artist.str.strip().str.casefold()
assert not d.duplicated(['house','auction_date','auction_lot']).any()
d[['h','w']]=d.size_cm.str.extract(r'(\d+(?:\.\d+)?)cm x (\d+(?:\.\d+)?)cm(?! x)').astype(float)
print('Painting rows',len(d),'positive price',sum(d.price>0))
d.loc[d.size_cm.str.count("cm")!=2,["h","w"]]=np.nan
d=d[(d.price>0)&(d.h>0)&(d.w>0)].copy()
d['logarea']=np.log(d.h*d.w)
d['shape']=abs(np.log(d.h/d.w))
d['oil']=d.medium.str.contains(r'\boil\b',case=False,na=False).astype(int)
d['acrylic']=d.medium.str.contains(r'\bacrylic\b',case=False,na=False).astype(int)
d[['artist','house','auction_date','auction_lot','year','price','h','w','logarea','shape','oil','acrylic']].to_csv(root/'sales.csv',index=False)
print(d.groupby(['year','house']).price.agg(['size','median']),d[['h','w','price']].describe())
def metrics(im):
    # Central 70% of width and height or whole photo, at common grid size
    a=np.asarray(im.resize((128,128),Image.Resampling.BILINEAR),dtype=float)/255
    top=a.max(2)
    sat=(top-a.min(2))/np.maximum(top,1e-10)
    y=a@[.2126,.7152,.0722]
    edge=(abs(np.diff(y,axis=0)).mean()+abs(np.diff(y,axis=1)).mean())/2
    wt=abs(y-y.mean())
    yy,xx=np.indices(y.shape)
    center=wt[((xx-63.5)**2+(yy-63.5)**2)<32**2].sum()/max(wt.sum(),1e-10)
    return [sat.mean(),y.mean(),edge,center]
z=zipfile.ZipFile(fetch('images.zip','https://www.kaggle.com/api/v1/datasets/download/flkuhm/art-price-dataset','c7ed2eb9d75b431c3e9d55186487733b1b7769c48d438fb366de92a37e3f2ae9'))
x=pd.read_csv(z.open('artDataset.csv'),index_col=0)
assert list(x.index)==list(range(754))
assert x.price.str.fullmatch(r'\d{1,3}(?:\.\d{3})* USD').all()
x.price=x.price.str.replace('.','',regex=False).str.split().str[0].astype(int)
rows=[]
for i in x.index:
    raw=z.read(f'artDataset/image_{i+1}.png')
    im=Image.open(BytesIO(raw)).convert('RGB')
    w,h=im.size
    crop=im.crop(tuple(round(t) for t in [.15*w,.15*h,.85*w,.85*h]))
    rows.append([i+1,sha256(raw).hexdigest(),*metrics(crop),*metrics(im)])
cols=['saturation','brightness','edge','center']
f=pd.DataFrame(rows,columns=['id','hash']+cols+[c+'_full' for c in cols])
f['price']=x.price
f['artist']=pd.factorize(x.artist.str.strip().str.casefold())[0]
print('missing artist',sum(f.artist<0),'duplicate photos',f.hash.duplicated().sum())
f[(f.artist>=0)&~f.hash.duplicated()].drop(columns='hash').to_csv('input/features.csv',index=False)
