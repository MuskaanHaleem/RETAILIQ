from pathlib import Path
from datetime import datetime
from html import escape
from urllib.parse import urlparse
import os, io, base64
import numpy as np
import pandas as pd
def family(s):
    s = s.astype('string').fillna('').str.lower()
    bag = s.str.contains(r'bag|wallet|clutch|card holder|pouch',regex=True)
    shoe = s.str.contains(r'footwear|shoe|flat|khussa|kolah?puri|kolhapuri|kohlapuri|peshawari|sandal|slipper|heel|mule|slingback|mocass|loafer|pump',regex=True)
    return np.select([bag,shoe],['Bags','Shoes'],default='Other / review')

def resolved_family(level4, product_name):
    """Prefer explicit product names; retain source categories for joins.
    Unknown names fall back to the category. Packaging stays outside both families.
    """
    source=pd.Series(family(level4),index=level4.index)
    name=product_name.astype('string').fillna('').str.lower()
    # Normalise observed spelling variations and additional footwear terms.
    name=name.str.replace(r'\bsandles?\b','sandal',regex=True)
    name=name.str.replace(r'\bslides?\b','slipper',regex=True)
    inferred=pd.Series(family(name),index=level4.index)
    out=inferred.where(inferred.ne('Other / review'),source)
    packaging=(level4.astype('string').str.contains(r'empty\s+box',case=False,regex=True,na=False)
               | name.str.contains(r'\bempty\b.*\bbox\b',regex=True,na=False))
    return out.mask(packaging,'Other / review')

def load_gender_catalogue(path):
    return perf_memo('load_gender_catalogue',perf_file_stamp(path),lambda: _load_gender_catalogue_uncached(path))

def _load_gender_catalogue_uncached(path):
    d=pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    if not {'item_id','gender'}<=set(d) or d.item_id.duplicated().any() or d.item_id.eq('').any():
        raise ValueError('Invalid gender catalogue.')
    if not d.gender.isin(['Ladies','Gents','Unisex','Other / review']).all():
        raise ValueError('Unexpected gender catalogue values.')
    return d.set_index('item_id').gender.to_dict()

def itemwise_gender(d, mapping):
    """Presentation metadata only: explicit product-master gender takes precedence."""
    x=d.copy()
    known=x.item_id.astype(str).map(mapping)
    category=x.level_4.astype('string').str.extract(r'(?i)^\s*(?:FA[\s-]+)?(Ladies|Gents)\b',expand=False).str.title()
    # No inference from product name (some names contain both Ladies and Gents).
    x['gender']=known.fillna(category).fillna('Other / review')
    x['gender_source']=np.select([known.notna(),category.notna()],['Product master','Category fallback'],default='Unclassified')
    x['design_key']=x.product_search_name.astype('string').fillna('').str.strip().str.upper()
    return x

def perf_file_stamp(path):
    p=Path(path)
    try:
        v=p.stat(); return (str(p),v.st_size,v.st_mtime_ns,v.st_ctime_ns)
    except OSError: return (str(p),None)

def perf_files_stamp(paths):
    return tuple(perf_file_stamp(p) for p in paths)

def perf_memo(namespace,key,compute,ttl=None):
    import time, pickle
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is None: return compute()
        state=st.session_state
    except ImportError: return compute()
    cache=state.setdefault('_ideas_v67_cache',{})
    token=(namespace,key)
    now=time.monotonic()
    hit=cache.pop(token,None)
    if hit is not None and (ttl is None or now-hit[0]<ttl):
        cache[token]=hit
        return pickle.loads(hit[1])
    result=compute()
    elapsed=time.monotonic()-now
    if elapsed>=0.5: print(f'[IDEAS V67] {namespace}: {elapsed:.2f}s (cache miss)',flush=True)
    try: payload=pickle.dumps(result,protocol=5)
    except (TypeError,pickle.PicklingError,AttributeError): return result
    # Bound session memory: 20 entries and 160 MiB serialized payloads, no shared user data.
    if len(payload)<=160*1024*1024:
        cache[token]=(now,payload)
        while len(cache)>20 or sum(len(v[1]) for v in cache.values())>160*1024*1024:
            cache.pop(next(iter(cache)))
    return result

def latest_dec15_run(root):
    import json
    base=root/'reports'/'outcome_1'/'storewise_sell_through'/'runs'
    for path in sorted(base.glob('*/manifest.json'),reverse=True):
        try:
            m=json.loads(path.read_text(encoding='utf-8'))
            if m.get('status')=='complete' and m.get('run_id')==path.parent.name and m.get('refresh_kind')=='dec15_adaptive' and m.get('updated_as_of')=='2026-12-15':
                return path.parent,m
        except (OSError,ValueError):continue
    return None,None

def dec81_base(sales,stock):
    """Aggregate signed quantities first, then validate the reporting group's base."""
    return (sales+stock).where((sales>=0)&(stock>=0)&((sales+stock)>0)) if isinstance(sales,pd.Series) else (
        sales+stock if pd.notna(sales) and pd.notna(stock) and sales>=0 and stock>=0 and sales+stock>0 else np.nan)

def dec81_rows(raw):
    d=raw.copy()
    allocated=d.location_id.ne('__UNALLOCATED__')
    if not d.loc[allocated,'onhand'].notna().any():
        raise ValueError('December closing inventory snapshot unavailable')
    if d.loc[allocated,'actual_units'].isna().any():
        raise ValueError('Incomplete December sales export')
    d['stock_imputed']=allocated & d.onhand.isna()
    d.loc[d.stock_imputed,'onhand']=0.
    den=dec81_base(d.actual_units,d.onhand)
    d['supply_base']=den
    d['ratio_valid']=den.notna()
    d['actual_st']=d.actual_units/den
    d['expected_st']=d.predicted_units/den
    d['gap_pp']=100*(d.actual_st-d.expected_st)
    return d

def dec62_status(r):
    a,e,g=r['Actual ST'],r['Expected ST (known)'],r['Gap (pp)']
    if pd.isna(a) or pd.isna(e) or pd.isna(g):return 'Data review'
    if not (0<=a<=1 and 0<=e<=1):return 'Data review'
    return 'Above expectation' if g>5 else 'Below expectation' if g<-5 else 'On expectation'

def dec64_summaries(d,by_design):
    """Pool all recorded net quantities independently of forecast coverage."""
    keys=['family','design_key'] if by_design else ['item_id']
    if d.empty:
        return pd.DataFrame(), []
    # Group IDs follow the original first-appearance order; card_info indexes stay aligned.
    gid=d.groupby(keys,sort=False,dropna=False).ngroup()
    z=pd.DataFrame({'group':gid},index=d.index)
    scope=d.in_reporting_scope.eq(True) if 'in_reporting_scope' in d else pd.Series(True,index=d.index)
    pair=scope & d.predicted_units.notna()
    pv=d.onhand.gt(0)&d.remaining_predicted_units.notna()&d.remaining_predicted_units.ge(0)
    good=d.onhand.ge(0)&d.remaining_predicted_units.notna()&d.remaining_predicted_units.ge(0)
    z['sold']=d.actual_units.where(scope); z['stock']=d.onhand.where(scope)
    z['expected']=d.predicted_units.where(scope)
    z['remaining']=d.remaining_predicted_units; z['projected']=d.projected_units
    z['pair']=pair; z['future']=d.remaining_predicted_units.notna(); z['good']=good

    z['positive_stock']=d.onhand.where(pv,0)
    z['positive_forecast']=d.remaining_predicted_units.where(pv,0)
    z['closing']=(d.onhand-d.remaining_predicted_units).clip(lower=0).where(good)
    z['gap']=(d.remaining_predicted_units-d.onhand).clip(lower=0).where(good)
    g=z.groupby('group',sort=False)
    a=g.sum(min_count=1)
    a['matched_sold']=a.sold
    a['matched_stock']=a.stock
    a['matched_expected']=a.expected
    a['matched_supply']=dec81_base(a.sold,a.stock)
    first=d.loc[~gid.duplicated()].reset_index(drop=True)
    den=a.matched_supply.where(a.matched_supply.gt(0))
    aa=a.matched_sold/den; ee=a.matched_expected/den
    item_count=d.item_id.groupby(gid,sort=False).nunique()
    t=pd.DataFrame({
        'Design':first.design_key,'Category':first.family,'Item count':item_count.to_numpy(),
        'Sold 1–15 Dec':a.sold.to_numpy(),'On hand (known net)':a.stock.to_numpy(),
        'Expected 1–15 Dec (allocated)':a.expected.to_numpy(),'Actual ST':aa.to_numpy(),
        'Expected ST (known)':ee.to_numpy(),'Gap (pp)':((aa-ee)*100).to_numpy(),
        'Pairs with forecast':a.pair.to_numpy(),'Recorded pairs':g.size().to_numpy(),
        'Forecast 16–31 Dec (known)':a.remaining.to_numpy(),'Projected December (known forecast)':a.projected.to_numpy(),
        'Remaining ST (matched positive stock)':(a.positive_forecast/a.positive_stock.where(a.positive_stock.gt(0))).to_numpy(),
        'Future forecast pairs':a.future.to_numpy()})
    if not by_design:
        t['Item ID']=first.item_id; t['Colour']=first.invent_color; t['Size']=first.invent_size
    photo_fields=['item_id','product_name','product_search_name','level_4','invent_color','invent_size','retail_price','gender']
    v=d[photo_fields].copy(); v['_group']=gid.to_numpy(); v['_sales']=d.actual_units.to_numpy()
    vs=v.groupby(['_group','item_id'],sort=False)['_sales'].sum(min_count=1).rename('_variant_sales').reset_index()
    v=v.drop_duplicates(['_group','item_id']).drop(columns='_sales').merge(vs,on=['_group','item_id'],how='left',validate='one_to_one',sort=False)
    v=v.sort_values(['_group','_variant_sales'],ascending=[True,False],na_position='last',kind='stable')
    candidates=[[] for _ in range(len(t))]
    for row in v[['_group']+photo_fields].itertuples(index=False,name=None):
        candidates[int(row[0])].append(dict(zip(photo_fields,row[1:])))
    card_info=[]
    for i,row in enumerate(a.itertuples(index=False)):
        valid=row.matched_supply>0
        card_info.append(dict(closing_stock=row.closing,future_gap=row.gap,future_valid_pairs=int(row.good),
                              representative=candidates[i][0],candidates=candidates[i],
                              matched_sold=row.matched_sold,
                              matched_expected=row.matched_expected,
                              matched_supply=row.matched_supply if valid else np.nan,
                              matched_stock=row.matched_stock))
    return t.sort_values('Sold 1–15 Dec',ascending=False,na_position='last'),card_info

def storewise_add_assortment(d, snapshot, stock_col, updated=False, elapsed=False):
    """Add observed stock-only pairs, never impute future predictions."""
    keys=['location_id','item_id']
    snap=snapshot.loc[snapshot.onhand.notna(),keys+['onhand']].rename(columns={'onhand':stock_col})
    if snap.duplicated(keys).any() or d.duplicated(keys).any(): raise ValueError('Duplicate store assortment keys')
    check=d[keys+[stock_col]].merge(snap,on=keys,suffixes=('_saved','_snapshot'))
    if len(check) and not np.allclose(check[stock_col+'_saved'],check[stock_col+'_snapshot'],equal_nan=True):
        raise ValueError('Saved forecasts and inventory snapshots disagree; rerun Notebook 15')
    extras=snap.merge(d[keys].assign(_present=True),on=keys,how='left')
    extras=extras.loc[extras._present.isna()].drop(columns='_present').copy()
    if updated:
        # Outer join in Notebook 15 already includes all observed sales keys.
        # Missing pairs here have no sales records through cutoff, assuming complete export.
        extras['actual_to_cutoff']=0.
        if elapsed: extras['projected_units']=0.; extras['remaining_predicted_units']=0.; extras['value_type']='actual_to_horizon'
    extras['assortment_only']=True
    d=d.copy(); d['assortment_only']=False
    return pd.concat([d,extras],ignore_index=True)

def storewise_enrich(d, attrs, master):
    fields=['product_name','product_search_name','level_4','invent_color','invent_size','retail_price']
    if attrs.item_id.duplicated().any(): raise ValueError('Duplicate item metadata')
    x=d.merge(attrs[['item_id']+fields],on='item_id',how='left',validate='many_to_one')
    if master is not None:
        if master.item_id.duplicated().any(): raise ValueError('Duplicate product catalogue IDs')
        x=x.merge(master,on='item_id',how='left',suffixes=('','_master'),validate='many_to_one')
        for c in fields[:-1]:
            x[c]=x[c].replace('',np.nan).fillna(x.pop(c+'_master').replace('',np.nan))
    for c in fields[:-1]: x[c]=x[c].fillna('').astype(str)
    x['retail_price']=pd.to_numeric(x.retail_price,errors='coerce')
    return x

SW22_MODES=['December performance to date','November performance','December original forecast','December updated forecast']

SW22_KEYS=['location_id','item_id']

SW22_ACTUAL=SW22_MODES[:2]

SW24_REPORT_SHA = "88c040443b8451ae3a61b3b531bd4271973bf49b585c771eaa060abd620867d9"

def sw25_normalize_locations(d, keys=None):
    x=d.copy()
    if 'location_id' not in x: return x
    x['location_id']=x.location_id.astype('string').str.strip().str.upper().replace('__UNALLOCATED__','__UNALLOCATED__')
    if x.location_id.isna().any() or x.location_id.eq('').any(): raise ValueError('Missing location identifier')
    if keys and x.duplicated(keys).any(): raise ValueError('Location normalization produces duplicate keys. Reconcile the source location IDs before using these forecasts.')
    return x

def sw25_location_role(name):
    t=str(name).casefold()
    if 'closed' in t: return 'Closed / review'
    if any(k in t for k in ('corporate sales','warehouse','agency ','online store','e-commerce')): return 'Non-retail / review'
    return 'Branch / unverified'

def sw24_reporting_merge(d, path):
    import hashlib
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SW24_REPORT_SHA:
        raise ValueError('November reporting snapshot changed. Re-extract the V24 package.')
    r=pd.read_csv(path,dtype={'item_id':str,'location_id':str},keep_default_na=False,na_values=[''])
    if len(r)!=27095 or r.duplicated(SW22_KEYS).any(): raise ValueError('Invalid November reporting snapshot keys')
    for col in ['reporting_actual','reporting_onhand','reporting_stock_records']:
        r[col]=pd.to_numeric(r[col],errors='raise')
    if not np.isclose(r.reporting_actual.sum(),2885) or not np.isclose(r.reporting_onhand.sum(),28820): raise ValueError('November reporting snapshot totals disagree')
    r=sw25_normalize_locations(r,SW22_KEYS); d=sw25_normalize_locations(d,SW22_KEYS)
    # Do not mix dated and fixed stock in a single headline. Preserve the original readings for audit.
    z=d.rename(columns={'actual_units':'historical_actual_units','onhand':'dated_onhand'}).merge(r,on=SW22_KEYS,how='outer',validate='one_to_one',indicator='_report_merge')
    z['in_reporting_scope']=z._report_merge.ne('left_only')
    z['identity_conflict']=z.identity_conflict.astype(str).str.strip().str.lower().isin(['true','1','1.0'])
    z['actual_units']=z.reporting_actual
    z['onhand']=z.reporting_onhand
    z['inventory_basis']='Power BI reporting snapshot (date unconfirmed)'
    z['stock_source']=np.select([~z.in_reporting_scope,z.identity_conflict,z.onhand.isna()],['Outside reporting snapshot','Conflicting variant identity','Stock unknown'],default='Reporting snapshot')
    z['supply_base']=z.actual_units+z.onhand
    valid=z.in_reporting_scope & ~z.identity_conflict & z.actual_units.ge(0)&z.onhand.ge(0)&z.supply_base.gt(0)
    z['actual_st']=(z.actual_units/z.supply_base.where(valid)).where(valid)
    z['expected_st']=(z.predicted_units/z.supply_base.where(valid)).where(valid)
    z['gap_pp']=100*(z.actual_st-z.expected_st)
    z['shortfall_units']=(z.predicted_units-z.actual_units).clip(lower=0)
    z['stock_observed']=z.onhand.notna(); z['ratio_valid']=valid
    z['horizon_end']='2026-11-30'; z['assortment_only']=z.predicted_units.isna()
    return z.drop(columns='_report_merge')

def sw29_forecast_coverage(d,root,meta,mode):
    if mode not in SW22_ACTUAL: return d
    x=d.copy()
    missing=x.predicted_units.isna()
    x['forecast_reason']=np.where(missing,'No saved store forecast (national roster unverified)','Forecast available')
    if not missing.any(): return x
    try:
        import json
        model_id=meta['model_run_id']
        if not isinstance(model_id,str) or not model_id or Path(model_id).name!=model_id or model_id in ('.','..'): raise ValueError('Invalid run ID')
        folder=root/'reports'/'outcome_1'/'itemwise_sell_through'/'model_runs'/model_id
        man=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        if man.get('status')!='complete' or man.get('run_id')!=model_id or man.get('forecast_level')!='item_id_across_stores': raise ValueError('Unverified model run')
        nov=mode==SW22_MODES[1]; name='november_monthly_predictions.csv' if nov else 'december_monthly_predictions.csv'
        forecast=pd.read_csv(folder/name,dtype={'item_id':str,'as_of_date':str,'target_month':str},usecols=['item_id','as_of_date','target_month','predicted_units'])
        if len(forecast)!=man['files'][name] or forecast.item_id.isna().any() or not forecast.item_id.is_unique or not forecast.as_of_date.eq('2026-10-31' if nov else '2026-11-30').all() or not forecast.target_month.eq('2026-11' if nov else '2026-12').all(): raise ValueError('Unverified forecast roster')
        pred=pd.to_numeric(forecast.predicted_units,errors='raise')
        if not np.isfinite(pred).all() or pred.lt(0).any(): raise ValueError('Invalid forecast roster')
        x.loc[missing & x.item_id.isin(forecast.item_id),'forecast_reason']='National forecast exists; no store allocation'
        x.loc[missing & ~x.item_id.isin(forecast.item_id),'forecast_reason']='Outside national forecast cohort'
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        pass # Do not infer cold-start from a missing or invalid roster file.
    return x

def sw22_load(root,run,meta,mode,horizon):
    import json
    files=['manifest.json','december_mtd_item_store.csv','november_item_store_horizons.csv','december_original_item_store.csv','december_updated_item_store.csv','item_metadata.csv','store_names.csv']
    paths=[run/n for n in files]+[root/'data'/'metadata'/n for n in ['storewise_product_catalogue.csv','itemwise_gender_catalogue.csv','november_store_reporting_snapshot.csv','november_store_reporting_snapshot_manifest.json']]
    model_id=meta.get('model_run_id','')
    if isinstance(model_id,str) and model_id and Path(model_id).name==model_id and model_id not in ('.','..'):
        folder=root/'reports'/'outcome_1'/'itemwise_sell_through'/'model_runs'/model_id
        paths += [folder/n for n in ['manifest.json','november_monthly_predictions.csv','december_monthly_predictions.csv']]
    key=(mode,horizon,json.dumps(meta,sort_keys=True),perf_files_stamp(paths))
    return perf_memo('sw22_load',key,lambda:_sw22_load_uncached(root,run,meta,mode,horizon))

def _sw22_load_uncached(root,run,meta,mode,horizon):
    def read(name):
        if meta.get('refresh_kind')=='dec15_adaptive':
            import hashlib
            if hashlib.sha256((run/name).read_bytes()).hexdigest()!=meta['sha256'][name]:raise ValueError('Changed refreshed file: '+name)
        d=pd.read_csv(run/name,dtype={'item_id':str,'location_id':str,'horizon':str},keep_default_na=False,na_values=[''])
        if len(d)!=meta['files'][name]: raise ValueError('Unexpected row count: '+name)
        if {'item_id','location_id'}<=set(d):
            if d[['item_id','location_id']].isna().any().any() or d[['item_id','location_id']].eq('').any().any(): raise ValueError('Missing store/SKU keys: '+name)
            keys=SW22_KEYS+(['horizon'] if 'horizon' in d else [])
            if d.duplicated(keys).any(): raise ValueError('Duplicate store/SKU/horizon keys: '+name)
            if 'horizon' in d and set(d.horizon)!={'7','15','30','full'}: raise ValueError('Missing horizon: '+name)
            for c in ['actual_units','onhand','predicted_units','opening_stock','current_stock','remaining_predicted_units','projected_units','actual_to_cutoff','actual_st','expected_st','predicted_st','remaining_st','supply_base','gap_pp','shortfall_units','projected_remaining_stock']:
                if c in d:
                    d[c]=pd.to_numeric(d[c],errors='raise')
                    if np.isinf(d[c]).any(): raise ValueError('Nonfinite '+c+' in '+name)
            for c in ['predicted_units','remaining_predicted_units']:
                if c in d and d[c].dropna().lt(0).any(): raise ValueError('Negative forecasts in '+name)
        if 'location_id' in d:
            d=sw25_normalize_locations(d,keys if {'item_id','location_id'}<=set(d) else None)
        return d
    files=dict(zip(SW22_MODES,['december_mtd_item_store.csv','november_item_store_horizons.csv','december_original_item_store.csv','december_updated_item_store.csv']))
    d=read(files[mode]); d=d.copy() if mode==SW22_MODES[0] else d.loc[d.horizon.eq(horizon)].copy()
    if d.duplicated(SW22_KEYS).any(): raise ValueError('Duplicate store-SKU rows')
    d['assortment_only']=False
    if mode==SW22_MODES[2]:
        snap=read('november_item_store_horizons.csv'); d=storewise_add_assortment(d,snap.loc[snap.horizon.eq('full')],'opening_stock')
    if mode==SW22_MODES[3]:
        if not meta.get('assume_complete_sales_export'): raise ValueError('Complete sales export required for zero actuals')
        d=storewise_add_assortment(d,read('december_mtd_item_store.csv'),'current_stock',updated=True,elapsed=horizon=='7')
    if mode==SW22_MODES[1] and horizon in ('30','full'):
        d=sw24_reporting_merge(d,root/'data'/'metadata'/'november_store_reporting_snapshot.csv')
        d['horizon']=horizon
    mp=root/'data'/'metadata'/'storewise_product_catalogue.csv'; gp=root/'data'/'metadata'/'itemwise_gender_catalogue.csv'
    if not mp.is_file() or not gp.is_file(): raise ValueError('Missing product or gender catalogue. Extract the full V29 ZIP into the project root.')
    master=pd.read_csv(mp,dtype=str,keep_default_na=False,encoding='utf-8-sig'); attrs=read('item_metadata.csv')
    d=storewise_enrich(d,attrs,master)
    names=read('store_names.csv').drop_duplicates('location_id').set_index('location_id').store_name.fillna('').to_dict()
    if 'reporting_store' in d:
        names.update({k:v for k,v in d.dropna(subset=['reporting_store']).drop_duplicates('location_id').set_index('location_id').reporting_store.items() if not names.get(k)})
    d['store']=d.location_id.map(names).replace('',np.nan).fillna(d.location_id)
    d['location_role']=d.store.map(sw25_location_role)
    if meta.get('refresh_kind')=='dec15_adaptive':
        d.loc[~d.location_id.str.startswith('IDS'),'location_role']='Non-retail / review'
    d['family']=resolved_family(d.level_4,d.product_name)
    d=itemwise_gender(d,load_gender_catalogue(gp))
    d=sw29_forecast_coverage(d,root,meta,mode)
    return d, names

def dec81_values(x):
    sold=x.actual_units.sum(min_count=1)
    stock=x.onhand.sum(min_count=1)
    den=dec81_base(sold,stock)
    return sold/den,x.predicted_units.sum(min_count=1)/den,den

def sw22_sum(s):
    return pd.to_numeric(s,errors='coerce').sum(min_count=1)

def sw24_actual_scope(g):
    # Reporting rows define the official reporting universe. Forecast-only rows
    # stay visible but cannot contribute an invented actual or stock quantity.
    return g.loc[g.in_reporting_scope.eq(True)] if 'in_reporting_scope' in g else g

def sw22_metrics(g,mode,horizon):
    actual=mode in SW22_ACTUAL
    updated=mode==SW22_MODES[3]
    fc='projected_units' if updated else 'predicted_units'
    sc='onhand' if actual else 'current_stock' if updated else 'opening_stock'
    ac='actual_units' if actual else 'actual_to_cutoff' if updated and horizon!='7' else None
    out=dict(items=g.item_id.nunique(),pairs=len(g),stock=sw22_sum(g[sc]),stock_count=int(g[sc].notna().sum()),forecast=sw22_sum(g[fc]),forecast_count=int(g[fc].notna().sum()),actual=sw22_sum(g[ac]) if ac else np.nan,actual_st=np.nan,expected_st=np.nan,paired_actual_st=np.nan,comparable=0,gap=np.nan)
    if actual:
        q=sw24_actual_scope(g); out['actual_scope_pairs']=len(q)
        out['outside_scope']=len(g)-len(q)
        out['outside_scope_forecast']=sw22_sum(g.loc[~g.index.isin(q.index),'predicted_units'])
        out['actual']=sw22_sum(q.actual_units); out['stock']=sw22_sum(q.onhand)
        out['supply']=out['actual']+out['stock']
        out['zero_sales_stock']=sw22_sum(q.loc[q.actual_units.eq(0)&q.onhand.gt(0),'onhand'])
        out['zero_sales_stock_pairs']=int((q.actual_units.eq(0)&q.onhand.gt(0)).sum())
        out['stock_count']=int(q.onhand.notna().sum())
        out['forecast']=sw22_sum(q.predicted_units)
        out['forecast_count']=int(q.predicted_units.notna().sum())
        if 'forecast_reason' in q:
            reasons=q.loc[q.predicted_units.isna(),'forecast_reason'].value_counts()
            out['forecast_missing_detail']='; '.join(f'{k}: {v}' for k,v in reasons.items())
        # A full-scope actual ratio uses all signed net sales, not just forecasted SKUs.
        # Negative stock or ambiguous identity blocks the full ratio. Zero stock is valid.
        bad=q.onhand.isna() | q.onhand.lt(0) | q.actual_units.isna()
        if 'identity_conflict' in q: bad=bad|q.identity_conflict.eq(True)
        out['missing_or_invalid_stock']=int(bad.sum())
        out['valid_stock_count']=int((~bad).sum())
        out['negative_sales_pairs']=int(q.actual_units.lt(0).sum())
        den=out['actual']+out['stock']
        out['reporting_arithmetic_st']=out['actual']/den if 'in_reporting_scope' in g and pd.notna(den) and den>0 and q.onhand.notna().all() and q.actual_units.notna().all() else np.nan
        av=q.loc[q.actual_st.notna()&q.supply_base.gt(0)]
        avden=av.supply_base.sum()
        out['observed_subset_actual_st']=av.actual_units.sum()/avden if avden>0 else np.nan
        out['observed_subset_sales']=sw22_sum(av.actual_units)
        out['observed_subset_supply']=float(avden)
        out['observed_subset_pairs']=len(av)
        positive_total=q.actual_units.clip(lower=0).sum()
        out['observed_sales_coverage']=float(av.actual_units.clip(lower=0).sum()/positive_total) if positive_total>0 else np.nan
        if len(q) and not bad.any() and pd.notna(den) and den>0 and out['actual']>=0:
            out['actual_st']=out['actual']/den
        p=q.loc[q.actual_st.notna() & q.expected_st.notna() & q.supply_base.gt(0) & q.predicted_units.notna()]
        pden=p.supply_base.sum()
        out['comparable_sales_share']=p.actual_units.clip(lower=0).sum()/q.actual_units.clip(lower=0).sum() if q.actual_units.clip(lower=0).sum()>0 else np.nan
        out['comparable']=len(p); out['paired_sales']=sw22_sum(p.actual_units); out['paired_forecast']=sw22_sum(p.predicted_units); out['paired_supply']=pden
        out['subset_actual_st']=p.actual_units.sum()/pden if pden>0 else np.nan
        out['subset_expected_st']=p.predicted_units.sum()/pden if pden>0 else np.nan
        # Zero supply and zero predicted sales need no ratio; all other in-scope rows must be comparable.
        neutral=q.actual_units.eq(0)&q.onhand.eq(0)&(q.predicted_units.isna()|q.predicted_units.eq(0))&~bad
        complete=(q.index.isin(p.index)|neutral).all()
        if complete and pd.notna(out['actual_st']) and pden>0 and np.isclose(pden,den):
            out.update(paired_actual_st=out['actual_st'],expected_st=p.predicted_units.sum()/pden)
            out['gap']=100*(out['paired_actual_st']-out['expected_st'])
        if mode==SW22_MODES[0]:
            a,e,base=dec81_values(q)
            if 'stock_imputed' in q: out['stock_count']=int((~q.stock_imputed).sum())
            out.update(actual_st=a,expected_st=e,paired_actual_st=a,subset_actual_st=a,subset_expected_st=e,
                       observed_subset_actual_st=a,observed_subset_sales=out['actual'],observed_subset_supply=base,
                       observed_subset_pairs=len(q),observed_sales_coverage=1. if positive_total>0 else np.nan,
                       paired_sales=out['actual'],paired_supply=base,paired_forecast=out['forecast'],
                       comparable=out['forecast_count'],gap=100*(a-e))
    elif not (updated and horizon=='7'):
        rr='remaining_st' if updated else 'predicted_st'; nn='remaining_predicted_units' if updated else fc
        good=g[sc].notna() & g[sc].ge(0) & g[nn].notna() & g[nn].ge(0)
        p=g.loc[good & g[sc].gt(0)]; den=p[sc].sum()
        out.update(supply=sw22_sum(g[sc]),valid_stock_count=int((g[sc].notna()&g[sc].ge(0)).sum()),missing_or_invalid_stock=int((g[sc].isna()|g[sc].lt(0)).sum()),comparable=len(p),subset_expected_st=p[nn].sum()/den if den>0 else np.nan)
        out['observed_subset_supply']=float(den)
        out['observed_subset_pairs']=len(p)
        out['scenario_shortfall_units']=sw22_sum((g.loc[good,nn]-g.loc[good,sc]).clip(lower=0))
        out['zero_stock_with_demand']=int((good & g[sc].eq(0) & g[nn].gt(0)).sum())
        # Full group supply conversion must include the entire forecast/assortment scope.
        # Positive forecast against zero stock is a shortage, not an invented individual ratio.
        if len(g) and good.all() and out['supply']>0:
            out['expected_st']=g[nn].sum()/out['supply']
    else:
        out['supply']=np.nan; out['valid_stock_count']=int((g[sc].notna()&g[sc].ge(0)).sum())
    return out

def sw22_group(d,cols,mode,horizon):
    rows=[]
    for key,g in d.groupby(cols,sort=False,dropna=False):
        if not isinstance(key,tuple): key=(key,)
        rows.append(dict(zip(cols,key))|sw22_metrics(g,mode,horizon))
    result=pd.DataFrame(rows)
    if 'store' in result: result['location_role']=result.store.map(sw25_location_role)
    return result

def sw28_rank_data(groups,mode,horizon):
    """Rank on a consistent stock-valid subset, independent of forecast coverage for actuals.
    Does not alter the underlying matched comparison or transfer logic.
    """
    x=groups.copy()
    actual=mode in SW22_ACTUAL
    elapsed=mode==SW22_MODES[3] and horizon=='7'
    col='observed_subset_actual_st' if actual else 'subset_expected_st'
    x['ranking_st']=pd.to_numeric(x[col],errors='coerce') if col in x and not elapsed else np.nan
    x['ranking_supply']=pd.to_numeric(x['observed_subset_supply'],errors='coerce') if 'observed_subset_supply' in x else np.nan
    x['ranking_units']=pd.to_numeric(x['observed_subset_sales'] if actual else x['forecast'],errors='coerce')
    x['ranking_pairs']=x['observed_subset_pairs'] if 'observed_subset_pairs' in x else 0
    x['ranking_scope']=x['actual_scope_pairs'] if actual else x['pairs']
    x['ranking_stock_coverage']=x['ranking_pairs']/x['ranking_scope'].replace(0,np.nan)
    valid=x.ranking_st.between(0,1)&x.ranking_supply.gt(0)
    # Zero actual sales on a subset must not be ranked as zero store performance if other SKUs sold.
    if actual:
        valid &= ~(x.ranking_st.eq(0)&x.actual.gt(0))
    x['ranking_valid']=valid
    x.loc[~valid,'ranking_st']=np.nan
    return x

def sw28_store_leaders(groups,mode,horizon,n=5):
    x=sw28_rank_data(groups,mode,horizon)
    eligible=x.ranking_valid & x.ranking_supply.ge(100)
    if 'location_role' in x: eligible &= x.location_role.eq('Branch / unverified')
    e=x.loc[eligible].copy()
    order=e.sort_values(['ranking_st','ranking_units','ranking_supply','location_id'],ascending=[False,False,False,True],kind='stable')
    # Do not promote zero-conversion stores as leaders. Keep bottom list disjoint.
    positive=order.loc[order.ranking_st.gt(0)]
    k=min(n,max(1,len(order)//2))
    top=positive.head(k)
    bottom=order.loc[~order.index.isin(top.index)].sort_values(['ranking_st','ranking_units','location_id'],ascending=[True,True,True],kind='stable').head(n)
    return top,bottom,len(e)

def sw26_display(m,mode,horizon):
    """Presentation only: both sides of a comparison must share a denominator."""
    actual=mode in SW22_ACTUAL
    if mode==SW22_MODES[0]:
        note='Partial forecast' if m['forecast_count']<m['pairs'] else 'Complete comparison'
        if pd.isna(m['actual_st']):note='No valid supply'
        elif pd.isna(m['expected_st']):note='Actual only'
        return m['actual_st'],m['expected_st'],'Actual ST','Expected ST · known',note
    if actual:
        a,p=m.get('actual_st',np.nan),m.get('expected_st',np.nan)
        if pd.notna(a) and pd.notna(p):
            return a,p,'Actual sell-through','Expected sell-through','Complete comparison'
        a,p=m.get('subset_actual_st',np.nan),m.get('subset_expected_st',np.nan)
        if pd.notna(a) and pd.notna(p):
            return a,p,'Actual ST · matched','Expected ST · matched','Matched SKUs only'
        a=m.get('actual_st',np.nan)
        if pd.notna(a): return a,np.nan,'Actual sell-through','Expected sell-through','No comparable forecast'
        a=m.get('reporting_arithmetic_st',np.nan)
        if pd.notna(a): return a,np.nan,'Reporting actual ST','Expected sell-through','Reporting includes exceptions; no paired forecast'
        a=m.get('observed_subset_actual_st',np.nan)
        return a,np.nan,'Actual ST · observed','Expected sell-through','Observed stock only' if pd.notna(a) else 'No valid stock ratio'
    if mode==SW22_MODES[3] and horizon=='7':
        return m['forecast'],m['stock'],'Recorded first 7 days','Stock at cutoff','Actual period only'
    a=m.get('expected_st',np.nan); note='Complete forecast scenario'
    if pd.isna(a):
        a=m.get('subset_expected_st',np.nan); note='Matched positive-stock SKUs only' if pd.notna(a) else 'No valid forecast ratio'
    return a,m['forecast'],'Remaining ST' if mode==SW22_MODES[3] else 'Predicted ST','Projected sales' if mode==SW22_MODES[3] else 'Predicted sales',note
