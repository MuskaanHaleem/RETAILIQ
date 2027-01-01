import json
from .data import ROOT, json_records, read_csv, unique_map
from .v94_predictions import latest_dec15_run,sw22_load,SW22_MODES
from .v94_metrics import sw22_ist

def saved_plan(f):
    run,meta=latest_dec15_run(ROOT)
    if run is None:
        for path in sorted((ROOT/'reports/outcome_1/storewise_sell_through/runs').glob('*/manifest.json'),reverse=True):
            try:m=json.loads(path.read_text(encoding='utf-8'))
            except (OSError,ValueError):continue
            if m.get('status')=='complete' and m.get('run_id')==path.parent.name:
                run,meta=path.parent,m
                break
    if run is None:raise ValueError('No saved transfer run. Check the Notebook 15 exports.')
    if not meta.get('assume_complete_sales_export') or not meta.get('no_net_receipts_scenario'):
        raise ValueError('Unsupported saved forecast assumptions')
    d,names=sw22_load(ROOT,run,meta,SW22_MODES[0],None)
    u,_=sw22_load(ROOT,run,meta,SW22_MODES[3],'full')
    for frame in (d,u):
        if not frame.as_of_date.dropna().astype(str).eq(meta['updated_as_of']).all():raise ValueError('Cutoffs differ')
    plan,_=sw22_ist(d,u)
    if plan.empty:return []
    plan['source']=plan.from_store.map(names).fillna(plan.from_store)
    plan['destination']=plan.to_store.map(names).fillna(plan.to_store)
    plan['cutoff']=meta['updated_as_of']
    plan=plan.merge(d[['item_id','product_name','product_search_name']].drop_duplicates('item_id'),on='item_id',validate='many_to_one')
    for k,v in f.filters.items():
        if v in ('','All'):continue
        if k in ('location_id','profile'):
            a,b=plan.from_store,plan.to_store
            if k=='profile':
                profiles=unique_map(read_csv(ROOT/'data/store_asp/store_profiles.csv'),'Store ID','Store profile')
                a,b=[x.map(profiles).fillna('Unclassified') for x in (a,b)]
            plan=plan[a.eq(v)|b.eq(v)]
        else:
            if k in ('season','subcategory'):
                pm=read_csv(ROOT/'data/campaign_seasonality/inputs/product_master.csv')
                values=d.item_id.map(unique_map(pm,'ITEMID','Season' if k=='season' else 'Sub-Category -3')).replace('',None).fillna('Unmapped' if k=='season' else d.level_4)
            else:values=d['product_search_name' if k=='design' else k]
            d=d[values.astype(str).eq(v)]
    plan=plan[plan.item_id.isin(d.item_id)].sort_values(['units','item_id','from_store','to_store'],ascending=[False,True,True,True])
    return json_records(plan[['item_id','product_name','product_search_name','source','destination','units','from_actual_st','to_actual_st','from_stock_after','to_stock_after','uncovered_need_after','cutoff']])
