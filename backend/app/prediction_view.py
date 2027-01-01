"""Use V94's frozen December run when present. Never invent a forecast."""
from functools import lru_cache
from .data import ROOT,MODE,json_records,read_csv,unique_map
from .v94_predictions import latest_dec15_run,sw22_load,SW22_MODES,dec81_rows,dec64_summaries,dec62_status
import pandas as pd
import numpy as np

@lru_cache(maxsize=2)
def load_run(run,stamp):
    import json
    meta=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    d,_=sw22_load(ROOT,run,meta,SW22_MODES[0],None)
    d=dec81_rows(d)
    u,_=sw22_load(ROOT,run,meta,SW22_MODES[3],'full')
    d=d[d.location_id.ne('__UNALLOCATED__')].copy()
    u=u.loc[u.location_id.ne('__UNALLOCATED__'),['item_id','location_id','remaining_predicted_units','projected_units']]
    d=d.merge(u,on=['item_id','location_id'],how='left',validate='one_to_one')
    d['design_key']=d.product_search_name.where(d.product_search_name.str.strip().ne(''),'Item '+d.item_id)
    return d

def scoped_run(f):
    run,meta=latest_dec15_run(ROOT) if MODE!='demo' else (None,None)
    if run is None or f.start!='2026-12-01' or f.end!='2026-12-15':return None,None
    stamp=tuple((x.name,x.stat().st_mtime_ns) for x in sorted(run.glob('*.csv')))+(('manifest', (run/'manifest.json').stat().st_mtime_ns),)
    d=load_run(run,stamp)
    return scope_rows(d,f),run

def scope_rows(d,f):
    # Family/gender/date and original report identities follow V94 directly.
    # Extra React filters use the product/store master, never restrict an unfiltered report to current stock rows.
    def ids(x):return x.astype('string').str.strip().str.replace(r'\.0+$','',regex=True).str.upper()
    if any(f.filters.get(k,'All')!='All' for k in ('season','subcategory')):
        pm=read_csv(ROOT/'data/campaign_seasonality/inputs/product_master.csv')
        pm['id']=ids(pm.ITEMID)
    if f.filters.get('profile','All')!='All':profiles=read_csv(ROOT/'data/store_asp/store_profiles.csv')
    for k,v in f.filters.items():
        if not v or v=='All':continue
        if k=='season':q=ids(d.item_id).map(unique_map(pm.assign(Season=pm.Season.str.strip().str.title()),'id','Season'))
        elif k=='subcategory':q=ids(d.item_id).map(unique_map(pm,'id','Sub-Category -3')).replace('',pd.NA).fillna(d.level_4)
        elif k=='profile':q=d.location_id.str.upper().map(unique_map(profiles,'Store ID','Store profile')).fillna('Unclassified')
        elif k=='design':q=d.design_key
        else:q=d[k]
        d=d[q.astype(str).eq(v)]
    return d

def cards(f,by,master,images,source,photo_url,search,sort,status,page,limit,mode,pace='All movers'):
    d,run=scoped_run(f)
    if run is None:return None
    from .movement import movers
    d=movers(d,by,pace,True)
    if d.empty:return {'rows':[],'total':0,'forecast_available':True,'source_run':run.name}
    if search:
        hit=d[['product_name','product_search_name','item_id','invent_color']].astype(str).apply(lambda s:s.str.contains(search,case=False,regex=False)).any(axis=1)
        if by=='design':hit=d.design_key.isin(d.loc[hit,'design_key'])
        d=d.loc[hit]
    if d.empty:return {'rows':[],'total':0,'forecast_available':True,'source_run':run.name}
    t,info=dec64_summaries(d,by=='design')
    if status!='All products':
        t=t[t['Sold 1–15 Dec'].eq(0)] if status=='No net sales' else t[t.apply(dec62_status,axis=1).eq(status)]
    col={'sold':'Sold 1–15 Dec','expected':'Expected 1–15 Dec (allocated)','gap':'Gap (pp)','remaining':'Forecast 16–31 Dec (known)','sell_through':'Actual ST'}.get(sort,'Sold 1–15 Dec')
    t=t.sort_values(col,ascending=sort=='gap',na_position='last',kind='stable')
    result=[]
    for idx,r in t.iloc[(page-1)*limit:page*limit].iterrows():
        a=info[idx];v=a['representative'];pics=[]
        for x in a['candidates']:
            item=str(x['item_id']);url=photo_url(item,images)
            if url and not any(z['url']==url for z in pics):pics.append(dict(item_id=item,source_item_id=str(source.get(item,item)),url=url,colour=str(x['invent_color']),size=str(x['invent_size'])))
        result.append(dict(key=str(r['Design'] if by=='design' else r['Item ID']),name=v['product_name'],design=r['Design'],family=r['Category'],item_id=v['item_id'],colour=v['invent_color'],size=v['invent_size'],retail_price=v['retail_price'],images=pics,sold=r['Sold 1–15 Dec'],on_hand=r['On hand (known net)'],receiving=a['matched_supply'],sell_through=r['Actual ST'],expected_st=r['Expected ST (known)'],expected_units=r['Expected 1–15 Dec (allocated)'],gap=r['Gap (pp)'],remaining_st=r['Remaining ST (matched positive stock)'],remaining_units=r['Forecast 16–31 Dec (known)'],forecast_pairs=r['Pairs with forecast'],recorded_pairs=r['Recorded pairs'],future_pairs=r['Future forecast pairs'],status=dec62_status(r)))
    return {'rows':json_records(pd.DataFrame(result)),'total':len(t),'forecast_available':True,'source_run':run.name}

def detail(f,key,by):
    d,run=scoped_run(f)
    if run is None:return None
    d=d[d['design_key' if by=='design' else 'item_id'].astype(str).eq(key)]
    from .v94_predictions import dec81_base
    def pooled(keys):
        if d.empty:return []
        g=d.groupby(keys,dropna=False,sort=False)
        t=g[['actual_units','predicted_units','onhand','remaining_predicted_units']].sum(min_count=1).reset_index()
        den=dec81_base(t.actual_units,t.onhand)
        t['sell_through']=t.actual_units/den
        t['expected_st']=t.predicted_units/den
        t['gap']=(t.sell_through-t.expected_st)*100
        t=t.rename(columns={'actual_units':'sold','predicted_units':'expected_units','onhand':'on_hand','remaining_predicted_units':'remaining_units','store':'store_name'})
        return json_records(t.sort_values('sold',ascending=False))
    return {'variants':pooled(['item_id','invent_color','invent_size']),'stores':pooled(['location_id','store']),'forecast_available':True}

def store_rows(f,master):
    d,run=scoped_run(f)
    if run is None:return None
    if d.empty:return []
    from .v94_predictions import dec81_base
    g=d.groupby(['location_id','store'],sort=False,dropna=False)
    t=g[['actual_units','onhand','predicted_units']].sum(min_count=1)
    t['forecast_pairs']=g.predicted_units.count()
    t['recorded_pairs']=g.size()
    t['receiving']=dec81_base(t.actual_units,t.onhand)
    t['sell_through']=t.actual_units/t.receiving
    t['expected_st']=t.predicted_units/t.receiving
    t['gap']=(t.sell_through-t.expected_st)*100
    t['source_run']=run.name
    t=t.reset_index().rename(columns={'store':'store_name','actual_units':'sold','onhand':'on_hand','predicted_units':'expected_units'})
    t['profile']=t.location_id.map(unique_map(master,'location_id','profile')).fillna('Unclassified')
    return json_records(t.sort_values('sold',ascending=False,kind='stable'))
