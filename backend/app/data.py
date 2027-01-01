import json, os, threading, time
from pathlib import Path
from datetime import date, timedelta
import pandas as pd
import numpy as np
from .v94_metrics import COLS, KEY, prepare, calculate, totals, summary, workspace_gender_label, resolve_workspace_gender, valid_image_url, sw25_location_role

ROOT=Path(os.getenv('IDEAS_DATA_ROOT',Path(__file__).resolve().parents[2]))
MODE=os.getenv('IDEAS_MODE','live')
if MODE=='local':
    from dotenv import dotenv_values
    local_config=dotenv_values(ROOT/'.env')
    for key in ('DB_HOST','DB_PORT','DB_NAME','DB_USER','DB_PASSWORD','DB_SSLMODE','DB_SSLROOTCERT'):
        if local_config.get(key):os.environ.setdefault(key,local_config[key])

def read_csv(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False,encoding='utf-8-sig')
def json_records(frame):
    return json.loads(frame.to_json(orient='records',date_format='iso'))
def clean(obj):
    return json.loads(pd.Series(obj).to_json())
def normalize_id(v):
    return str(v).strip()
def unique_map(frame,key,value):
    if frame.empty or key not in frame or value not in frame:return {}
    groups=frame.groupby(key)[value]
    return groups.first().loc[groups.nunique().eq(1)].to_dict()
class Data:
    def __init__(self):
        self.lock=threading.RLock(); self.cached=None; self.loaded=0
    def get(self, force=False):
        with self.lock:
            if self.cached is not None and not force and time.monotonic()-self.loaded<300:return self.cached
            if MODE=='demo':
                folder=ROOT/'demo'
                raw=pd.read_csv(folder/'retail_snapshot.csv.gz',dtype={'item_id':str,'location_id':str,'invent_color':str,'invent_size':str})
                img=read_csv(folder/'images.csv')
                pm=read_csv(folder/'product_master.csv')
                gm=pd.DataFrame()
                profiles=read_csv(folder/'store_profiles.csv')
                stock_date='2026-12-15'
            else:
                import psycopg
                config={k:os.environ['DB_'+v] for k,v in [('host','HOST'),('port','PORT'),('dbname','NAME'),('user','USER'),('password','PASSWORD')]}
                config.update(connect_timeout=10,options='-c default_transaction_read_only=on -c statement_timeout=120000',sslmode=os.getenv('DB_SSLMODE','prefer' if MODE=='local' else 'verify-full'))
                if os.getenv('DB_SSLROOTCERT'):config['sslrootcert']=os.environ['DB_SSLROOTCERT']
                with psycopg.connect(**config) as conn:
                    with conn.cursor() as cur:
                        cur.execute('SELECT '+', '.join(COLS)+' FROM raw.retail_sales')
                        raw=pd.DataFrame(cur.fetchall(),columns=[c.name for c in cur.description])
                        cur.execute("SELECT to_regclass('raw.product_images')")
                        if cur.fetchone()[0] is None:img=pd.DataFrame(columns=['item_id','image_url'])
                        else:
                            cur.execute('SELECT item_id::text, image_url FROM raw.product_images')
                            img=pd.DataFrame(cur.fetchall(),columns=['item_id','image_url'])
                pm=read_csv(ROOT/'data/campaign_seasonality/inputs/product_master.csv')
                profiles=read_csv(ROOT/'data/store_asp/store_profiles.csv')
                gp=ROOT/'data/metadata/itemwise_gender_catalogue.csv';gm=read_csv(gp) if gp.exists() else pd.DataFrame()
                for cp in [ROOT/'data/images/itemwise_image_catalogue.csv',ROOT/'data/campaign_seasonality/inputs/campaign_photo_catalogue.csv']:
                    if cp.exists():
                        extra=read_csv(cp)
                        if 'source_item_id' not in img:img['source_item_id']=img.item_id
                        img=pd.concat([img,extra[~extra.item_id.isin(img.item_id)]],ignore_index=True)
                stock_date=None
            # Validate original source grain before enrichment.
            raw,master=prepare(raw)
            gender=unique_map(gm,'item_id','gender')
            for item,g in pm.groupby('ITEMID',sort=False):
                known={v for c in ['Gender Segment','Sub-Category'] if c in g for v in g[c].map(workspace_gender_label) if v is not None}
                if known:gender[str(item).strip()]=next(iter(known)) if len(known)==1 else 'Other / review'
            master=resolve_workspace_gender(master,gender)
            master['gender']=master.workspace_gender
            master['subcategory']=master.item_id.map(unique_map(pm,'ITEMID','Sub-Category -3')).replace('',pd.NA).fillna(master.level_4).fillna('Unmapped')
            master['season']=master.item_id.map(unique_map(pm,'ITEMID','Season')).replace('',pd.NA).fillna('Unmapped')
            master['design']=master.product_search_name.fillna('').str.strip()
            master['design']=master.design.where(master.design.ne(''),master.item_id)
            master['profile']=master.location_id.str.upper().map(unique_map(profiles,'Store ID','Store profile')).replace('',pd.NA).fillna('Unclassified')
            master['branch']=master.location_id.str.startswith('IDS') & master.store_name.fillna('').map(sw25_location_role).eq('Branch / unverified')
            img['item_id']=img.item_id.astype(str)
            img=img[img.image_url.map(valid_image_url)]
            imap=unique_map(img,'item_id','image_url')
            image_source=unique_map(img,'item_id','source_item_id') if 'source_item_id' in img else {k:k for k in imap}
            # Bounds are read from actual dated rows.
            dates=raw.sales_date.dropna()
            if dates.empty:raise ValueError('No dated sales records.')
            meta={'mode':MODE,'source':'Saved reporting extracts' if MODE=='demo' else 'PostgreSQL','first_date':str(dates.min().date()),'last_date':str(dates.max().date()),'inventory_date':stock_date,
                  'loaded_at':pd.Timestamp.now(tz='UTC').isoformat(),'row_count':len(raw),'store_count':int(master.location_id.nunique())}
            self.cached=(raw,master,imap,image_source,meta);self.loaded=time.monotonic()
            return self.cached
db=Data()
def selection(master, filters):
    q=master
    for k,v in filters.items():
        if v and v!='All':
            q=q.loc[q[k].astype(str).eq(v)]
    return q
def bounds(meta,start,end,days):
    hi=date.fromisoformat(meta['last_date']);lo=date.fromisoformat(meta['first_date'])
    a=date.fromisoformat(start) if start else max(lo,hi-timedelta(days=days-1))
    b=date.fromisoformat(end) if end else hi
    if not lo<=a<=b<=hi:raise ValueError('Select a valid period inside the recorded sales dates.')
    return a.isoformat(),b.isoformat()
def enrich_detail(raw,master,start,end):
    # Reuse V94 calculation. Metadata is attached by the very same unique stock key.
    if master.empty:
        return master.assign(sold=np.nan,sales_value=np.nan,receiving=np.nan,sell_through=np.nan,missing_stock=False,negative_stock=False),raw.iloc[0:0].assign(family=pd.Series(dtype='string'))
    return calculate(master,raw,start,end)
def sum_groups(d,keys):
    if d.empty:return []
    q=summary(d,keys)
    q['asp']=q.sales_value/q.sold.where(q.sold.gt(0)&q.sales_value.ge(0))
    # Stock validation uses signed group sums and explicit missing-stock information.
    q['coverage_issue']=q.missing_stock.gt(0)|q.negative_stock.gt(0)|q.negative_sales.gt(0)|q.receiving.le(0)
    return q
def rank(d,keys,n=10,sort="sales_value"):
    s=sum_groups(d,keys)
    return [] if isinstance(s,list) else json_records(s.sort_values(sort,ascending=False,na_position='last').head(n))
def get_kpis(d):
    t=totals(d)
    return clean(dict(t,missing_stock=int(d.missing_stock.sum()),negative_stock=int(d.negative_stock.sum())))
def get_options(master):
    return {k:sorted(str(v) for v in master[k].dropna().unique() if str(v).strip()) for k in ['family','gender','subcategory','season','profile','invent_color','invent_size','design']} | {'stores':json_records(master[['location_id','store_name']].drop_duplicates().sort_values('store_name'))}
def asp_group(tx,keys):
    if tx.empty:return pd.DataFrame(columns=keys+['sold','sales_value','asp','status'])
    g=tx.groupby(keys,dropna=False,sort=False)
    q=g[['qty','sales']].sum(min_count=1).rename(columns={'qty':'sold','sales':'sales_value'})
    missing=g[['qty','sales']].agg(lambda x: (~np.isfinite(x.astype(float))).any()).any(axis=1)
    q.loc[missing,'sales_value']=np.nan
    q['asp']=q.sales_value/q.sold.where(q.sold.gt(0)&q.sales_value.ge(0))
    q['status']=np.select([missing,q.sold.le(0),q.sales_value.lt(0)],['Incomplete data','No positive net units','Negative sales'],default='Eligible')
    return q.reset_index()
