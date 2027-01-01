"""Adapters for V94 store ranking. Saved month exports take precedence."""
import numpy as np
import pandas as pd
from .v94_metrics import KEY
from .data import json_records,ROOT,MODE
from .prediction_view import scoped_run,scope_rows
from .v94_predictions import sw22_group,sw28_store_leaders,SW22_MODES,sw28_rank_data,sw22_load,latest_dec15_run

def inputs(f,live):
    d,run=scoped_run(f)
    if run is not None:return d,SW22_MODES[0],None,'December IDS · '+run.name
    periods={'2026-11-07':'7','2026-11-15':'15','2026-11-30':'full'}
    if MODE!='demo' and f.start=='2026-11-01' and f.end in periods:
        run,meta=latest_dec15_run(ROOT)
        if run and (run/'november_item_store_horizons.csv').exists():
            h=periods[f.end]
            d,_=sw22_load(ROOT,run,meta,SW22_MODES[1],h)
            d=d.loc[d.location_id.ne('__UNALLOCATED__')].copy()
            d['design_key']=d.product_search_name.where(d.product_search_name.str.strip().ne(''),'Item '+d.item_id)
            return scope_rows(d,f),SW22_MODES[1],h,'November · '+run.name
    data=live()
    d=data[0].rename(columns={'sold':'actual_units','on_hand':'onhand','store_name':'store'}).copy()
    d['store']=d.store.fillna(d.location_id)
    source='Recorded sales · valid stock subset'
    if len(data)>1:
        tx=data[1]
        missing=tx.attrs.get('missing_days')
        if missing is None:raise ValueError('Sales coverage unavailable')
        if missing:
            from fastapi import HTTPException
            raise HTTPException(422,f'Ranking paused. Sales data is missing for {missing} day(s). Select a complete period.')
        # Only absence of a transaction counts as zero movement. A recorded
        # null quantity or missing stock must never be converted to zero.
        stock_only=d.actual_units.isna() & d.onhand.gt(0) & ~pd.MultiIndex.from_frame(d[KEY]).isin(pd.MultiIndex.from_frame(tx[KEY]))
        d.loc[stock_only,'actual_units']=0.
        source='Recorded sales · includes unsold stock'
    d['supply_base']=d.actual_units+d.onhand
    valid=d.actual_units.ge(0)&d.onhand.ge(0)&d.supply_base.gt(0)
    d['actual_st']=d.actual_units/d.supply_base.where(valid)
    d['predicted_units']=d['expected_st']=np.nan
    return d,SW22_MODES[1],None,source

def leaderboard(d,mode,h,source):
    result=dict(top=[],bottom=[],eligible=0,total=0,source=source,excluded={})
    if d.empty:return result
    g=sw22_group(d,['location_id','store'],mode,h)
    result['total']=len(g)
    if mode==SW22_MODES[0]:g=g[g.location_id.astype(str).str.startswith('IDS')]
    a,b,n=sw28_store_leaders(g,mode,h)
    ranked=sw28_rank_data(g,mode,h)
    branch=ranked.location_role.eq('Branch / unverified')
    result['excluded']={
        'Outside branch scope':int(result['total']-branch.sum()),
        'Invalid or unavailable sell-through':int((branch & ~ranked.ranking_valid).sum()),
        'Below 100 units':int((branch & ranked.ranking_valid & ranked.ranking_supply.lt(100)).sum())}
    fields=['location_id','store','ranking_st','ranking_units','ranking_supply','ranking_pairs','ranking_scope','missing_or_invalid_stock']
    result.update(top=json_records(a[fields]),bottom=json_records(b[fields]),eligible=int(n))
    return result
