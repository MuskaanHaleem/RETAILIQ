"""V94 campaign aggregation on the original Main edition archive, before display."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from .campaign import campaign71_totals,campaign76_prior,campaign82_rate,year84_plan,C72_GROUP
from .data import ROOT,MODE,json_records,read_csv
import hashlib,os,json
PACKAGE=Path(__file__).resolve().parents[2]

def run_path():
    if MODE=='demo':return PACKAGE/'demo/campaign_run'
    base=ROOT/'reports/campaign_seasonality/v70_runs'
    explicit=os.getenv('IDEAS_CAMPAIGN_RUN')
    if explicit:
        q=base/explicit
        if Path(explicit).name!=explicit:raise ValueError('Invalid campaign run name.')
        if (q/'catalog.csv').is_file():return q
    for q in sorted(base.glob('*'),reverse=True):
        if all((q/x).is_file() for x in ['catalog.csv','events.csv','event_coverage.csv','manifest.json']):
            try:
                m=json.loads((q/'manifest.json').read_text())
                if m.get('run_id')==q.name:return q
            except (ValueError,OSError):continue
    raise ValueError('No campaign run in the original project reports/campaign_seasonality/v70_runs.')

@lru_cache(maxsize=8)
def read_run(path,code,stamp):
    fields={k:str for k in C72_GROUP+['store_name','event_id']}
    h=pd.read_csv(path/code/'historical.csv.gz',dtype=fields,keep_default_na=False)
    f=pd.read_csv(path/code/'forecast.csv.gz',dtype=fields,keep_default_na=False)
    d=pd.read_csv(path/code/'daily_actual.csv.gz',dtype=fields,keep_default_na=False,parse_dates=['sales_date'])
    for c in ['actual_units','matched_sales','matched_abs','absolute_sales','closing_onhand','stock_keys']:
        h[c]=pd.to_numeric(h[c],errors='coerce')
    for c in f:
        if c.startswith(('expected_','gap_')) or c=='recorded_physical_stock':f[c]=pd.to_numeric(f[c],errors='coerce')
    d['net_units']=pd.to_numeric(d.net_units,errors='coerce')
    return h,f,d

def photo_master():
    path=PACKAGE/'demo/campaign_product_master.csv' if MODE=='demo' else ROOT/'data/campaign_seasonality/inputs/product_master.csv'
    if not path.is_file():return pd.DataFrame()
    p=read_csv(path).rename(columns={'ITEMID':'item_id','Season':'season','Sub-Category':'gender','Sub-Category -1':'family','Sub-Category -3':'detail_subcategory','COLOR':'color','SIZE':'size','PRODUCTSEARCHNAME':'design'})
    return p

def photo_url(item,images):
    url=images.get(str(item))
    if url and MODE=='demo' and (PACKAGE/'demo/photos'/(hashlib.sha256(url.encode()).hexdigest()+'.jpg')).is_file():return '/api/demo-photo/'+str(item)
    return url

def rows(family,level,campaign,sub,colour,size,store,edition,horizon,method,season,year,images):
    p=run_path()
    e=pd.read_csv(p/'events.csv',keep_default_na=False)
    a=pd.read_csv(p/'event_coverage.csv',keep_default_na=False)
    cat=pd.read_csv(p/'catalog.csv',keep_default_na=False)
    cat=cat[cat.phase.eq('Main') & cat.year_end.astype(str).str.lower().eq(str(year).lower())]
    if campaign:cat=cat[cat.campaign_family.eq(campaign)]
    valid=a.loc[a.close_stock_rows.gt(0)&a.source_days.eq(a.calendar_days),'event_id']
    pm=photo_master()
    if not pm.empty:
        pm=pm[pm.family.eq(family)&pm.item_id.isin(images)]
        if season!='All seasons':pm=pm[pm.season.eq(season)]
    out=[];options=[]
    for c in cat.itertuples():
        q=p/c.code
        h,f,d=read_run(p,c.code,tuple((q/n).stat().st_mtime_ns for n in ['historical.csv.gz','forecast.csv.gz','daily_actual.csv.gz']))
        ed=e[e.campaign_key.eq(c.campaign_key)&e.phase.eq('Main')].sort_values('start',ascending=False)
        if year:ed=ed[pd.to_datetime(ed.end).lt(pd.Timestamp('2026-12-19'))].head(2)
        if ed.empty:continue
        r=ed.iloc[0]
        if year:
            if len(ed)!=2 or r.event_id not in set(valid) or str(r.start)[:4]!='2025':raise ValueError('Both Main Year-End history editions, including complete 2025/26 stock, are required.')
            f=year84_plan(h[h.event_id.eq(r.event_id)],f,int(r.days))
            horizon=18
        target=ed[ed.event_id.eq(edition)] if edition else ed.iloc[:1]
        if target.empty:target=ed.iloc[:1]
        target=target.iloc[0]
        options=[{'value':str(x.event_id),'label':str(x.start)+' – '+str(x.end)+' · '+str(x.days)+' days'} for x in ed.itertuples()]
        filters={'family':family,'season':season if season!='All seasons' else '','detail_subcategory':sub,'color':colour,'size':size,'location_id':store}
        def select(x):
            for k,v in filters.items():
                if v:x=x[x[k].eq(v)]
            return x.copy()
        h,f,d=map(select,(h,f,d))
        h['_no_snapshot']=~h.event_id.isin(a.loc[a.close_stock_rows.gt(0),'event_id'])
        # Root campaign summary in V94 clips each historical stock row; drill-down uses the pooled stock.
        if level=='family' and not year:h['closing_onhand']=h.closing_onhand.fillna(0).clip(lower=0)
        keys={'family':['family'],'detail_subcategory':['family','detail_subcategory'],'color':['color'],'size':['size'],'store_name':['location_id']}[level]
        t=campaign71_totals(h[h.event_id.eq(target.event_id)],f,keys,horizon)
        if t.empty:continue
        t=t.merge(campaign76_prior(h,d,ed,a,target.event_id,keys),on=keys,how='left',validate='one_to_one')
        if year:
            old=campaign71_totals(h[h.event_id.eq(ed.iloc[1].event_id)],f.iloc[:0],keys,18)
            t=t.merge(old[keys+['actual_units','actual_st']].rename(columns={'actual_units':'older','actual_st':'older_st'}),on=keys,how='outer',validate='one_to_one')
            for col in ['expected_units','recorded_physical_stock','covered_sold','stock_gap']:t[col]=t[col].fillna(0)
            t['future']=campaign82_rate(t.actual_st,int(r.days),18)/100
            t['older_st']/=100
            t['older_days']=int(ed.iloc[1].days)
        elif method=='latest':
            latest=campaign71_totals(h[h.event_id.eq(r.event_id)],f.iloc[:0],keys,horizon)
            rate=t[keys].merge(latest[keys+['actual_st']],on=keys,how='left',validate='one_to_one').actual_st
            t['future']=campaign82_rate(rate,int(r.days),horizon).where(t.recorded_physical_stock.gt(0)&bool(r.event_id in set(valid)))/100
            t['expected_units']=t.future*t.recorded_physical_stock
        else:t['future']=t.projected_st/100
        t['actual_st']/=100;t['prior_st']/=100;t['stock_limited_st']=t.projected_st/100
        t['level']=level;t['campaign']=c.campaign_family;t['start']=str(target.start);t['end']=str(target.end);t['days']=int(target.days);t['horizon']=horizon;t['latest_days']=int(r.days)
        if level=='store_name':
            names=pd.concat([f[['location_id','store_name']],h[['location_id','store_name']]]).drop_duplicates('location_id').set_index('location_id').store_name
            t['store_name']=t.location_id.map(names).fillna(t.location_id)
        records=json_records(t.sort_values(['expected_units','actual_units'],ascending=False,na_position='last',kind='stable'))
        for rr in records:
            if level in ('detail_subcategory','color'):
                match=pm
                cc=rr.get('detail_subcategory',sub)
                if not pm.empty:
                    match=match[match.detail_subcategory.eq(cc)]
                    if level=='color':match=match[match.color.eq(rr['color'])]
                    if not match.empty:
                        # Prefer a bundled photo for an exact matched group, then the original mapped URL.
                        ids=match.item_id.astype(str).tolist();ids.sort(key=lambda i:not str(photo_url(i,images)).startswith('/api/'))
                        rr['photo']=photo_url(ids[0],images);rr['photo_item']=ids[0]
                if level=='detail_subcategory':
                    rr['colours']=pd.concat([h.loc[h.detail_subcategory.eq(cc),'color'],f.loc[f.detail_subcategory.eq(cc),'color']]).drop_duplicates().tolist()
            out.append(rr)
    if level=='family':out.sort(key=lambda x:x['end'],reverse=True)
    return {'rows':out,'editions':options if campaign else [],'run':json.loads((p/'manifest.json').read_text()).get('run_id',p.name)}
