"""Compare snapshot results and saved predictions to the supplied Streamlit V94 source."""
from pathlib import Path
import ast, os, sys, numpy as np, pandas as pd
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'backend'))
demo='--snapshot' in sys.argv
if not __debug__:raise RuntimeError('Run verification without Python optimization')
if '--live' in sys.argv:
    if demo or os.getenv('IDEAS_MODE')!='live':raise RuntimeError('Live mode required')
else:os.environ.update(IDEAS_MODE='demo' if demo else 'local',IDEAS_DATA_ROOT=str(here if demo else here.parent),IDEAS_PUBLIC_ORIGIN='http://127.0.0.1:5173')
from app import main as api, prediction_view as pv
from app.v94_metrics import KEY
from types import SimpleNamespace
src=ast.parse((here/'reference94.py').read_text(encoding='utf-8-sig'))
# Use original module calculations without UI imports or the Streamlit entrypoint.
nodes=[n for n in src.body if isinstance(n,(ast.FunctionDef,ast.Assign,ast.Import,ast.ImportFrom)) and 'plotly' not in ast.unparse(n)]
nodes += [n for n in ast.walk(src) if isinstance(n,ast.FunctionDef) and n.name in ('adaptive_sales_rate','finish_register')]
ctx={'__name__':'reference94','__file__':str(here/'reference94.py')}
exec(compile(ast.Module(body=nodes,type_ignores=[]),'reference94','exec'),ctx)
ref=SimpleNamespace(**ctx)
raw,master,_,_,meta=api.load()
end=meta['last_date']
start=max(meta['first_date'],str((pd.Timestamp(end)-pd.Timedelta(days=14)).date()))
print('Sales window',start,end,'using', 'bundled data' if demo else 'local data')
oldraw,oldmaster=ref.prepare(raw)
def compare(label,x,y,cols):
    assert len(x)>0 and x.index.is_unique and y.index.is_unique,label
    x=x.sort_index(); y=y.sort_index()
    assert x.index.tolist()==y.index.tolist(),label
    ok=np.ones(len(x),dtype=bool)
    for a,b in cols:
        ok &= np.isclose(x[a].astype(float),y[b].astype(float),equal_nan=True,rtol=0,atol=1e-8)
    print(label,ok.sum(),'/',len(x),'matched, including equal blanks',flush=True)
    if not ok.all():
        print('First differences',x.index[~ok][:8].tolist())
        raise ValueError(label)
def check_leaders(f,rows,mode):
    g=ref.sw22_group(rows,['location_id','store'],mode,None)
    if mode==ref.SW22_MODES[0]:g=g[g.location_id.str.startswith('IDS')]
    top,bottom,count=ref.sw28_store_leaders(g,mode,None)
    result=api.store_leaders(f,None)
    assert count==result['eligible']
    for key,expected in [('top',top),('bottom',bottom)]:
        assert expected.location_id.tolist()==[i['location_id'] for i in result[key]],key
        for col in ['ranking_st','ranking_supply','ranking_units','ranking_pairs']:
            np.testing.assert_allclose(expected[col].astype(float),[i[col] for i in result[key]],rtol=0,atol=1e-8)
    print(f.filters['family'],result['source'],'V94 store order and values matched, eligible',count)
for fam in ['Shoes','Bags']:
    f=api.Filters(start,end,fam)
    old=ref.calculate(oldmaster[oldmaster.family.eq(fam)],oldraw,start,end)[0]
    new=api.scoped(f)[0]
    compare(fam+' stock and sales',old.set_index(KEY),new.set_index(KEY),[(k,k) for k in ['sold','on_hand','receiving','sell_through','sales_value']])
    if demo or (pv.scoped_run(f)[1] is None and start!='2026-11-01'):
        rows=old.rename(columns={'sold':'actual_units','on_hand':'onhand','store_name':'store'}).copy()
        rows['store']=rows.store.fillna(rows.location_id)
        dated=oldraw.loc[oldraw.sales_date.between(pd.Timestamp(start),pd.Timestamp(end))]
        # Reconstruct separately from the raw signed transactions at V94 grain.
        assert dated.sales_date.nunique()==len(pd.date_range(start,end))
        sales=dated.groupby(KEY).qty.sum(min_count=1)
        volume=sales.reindex(pd.MultiIndex.from_frame(rows[KEY]),fill_value=0).to_numpy()
        rows['actual_units']=np.where(rows.onhand.gt(0),volume,rows.actual_units)
        rows['supply_base']=rows.actual_units+rows.onhand
        rows['actual_st']=(rows.actual_units/rows.supply_base).where(rows.actual_units.ge(0)&rows.onhand.ge(0)&rows.supply_base.gt(0))
        rows['predicted_units']=rows['expected_st']=np.nan
        check_leaders(f,rows,ref.SW22_MODES[1])
    x=old.set_index(KEY).copy()
    for n in [15,30,60]:
        dates=pd.date_range(end=end,periods=n)
        tx=oldraw[oldraw.sales_date.isin(dates)]
        x[f'complete_{n}d']=tx.sales_date.nunique()==n
        x[f'l{n}d_net_units']=tx.groupby(KEY).qty.sum().reindex(x.index,fill_value=0) if tx.sales_date.nunique()==n else np.nan
    x['known_stock']=x.on_hand.where(x.on_hand.ge(0))
    x['stock_complete']=x.known_stock.notna()
    expected=ref.finish_register(ref.adaptive_sales_rate(x.reset_index()),15,['item_id','location_id']).set_index(KEY)
    out=pd.DataFrame(api.analysis('demand',f,15,None)).set_index(KEY)
    assert out.on_hand.gt(0).astype(int).is_monotonic_decreasing
    compare(fam+' 15-day demand',expected,out,[('avg_sale_daily','daily'),('gross_demand','demand'),('stock_required','gap'),('stock_days_display','cover')])
    print('Rows with known demand',out.demand.notna().sum())
    # Check all six actual ranking dimensions against the original grouped measures.
    for kind,col in [('store','location_id'),('colour','invent_color'),('design','design'),('item','item_id'),('subcategory','subcategory')]+([('size','invent_size')] if fam=='Shoes' else []):
        raw_groups=new[new[col].notna()&new[col].str.strip().ne('')]
        if kind=='size':raw_groups=raw_groups[~raw_groups[col].str.lower().isin(['none','nan','n/a','-'])]
        if raw_groups.empty:continue
        refgroups=ref.classify(ref.summary(raw_groups,[col])).set_index(col)
        result=pd.DataFrame(api.rankings(f,kind,'All',None)).set_index('id')
        compare(fam+' '+kind,refgroups,result,[('sold','sold'),('on_hand','on_hand'),('sales_value','sales_value'),('receiving','supply'),('sell_through','st'),('missing_stock','missing_stock'),('negative_stock','negative_stock')])
        assert refgroups.performance.sort_index().tolist()==result.performance.sort_index().tolist()
    sales=api.scoped(f)[1].copy()
    if not sales.empty:
        from app.data import asp_group
        sales['missing']=~np.isfinite(sales.qty)|~np.isfinite(sales.sales)
        check=ref.asp86_summary(sales,['location_id']).set_index('location_id')
        compare(fam+' ASP',check,asp_group(sales,['location_id']).set_index('location_id'),[('Net units','sold'),('Net sales (PKR)','sales_value'),('ASP (PKR)','asp')])
if meta['first_date']<='2026-11-17' and meta['last_date']>='2026-12-01':
    for group,clr in [('store','Black'),('colour','All')]:
        f=api.Filters('2026-11-17','2026-12-01','Bags',colour=clr)
        data=api.rankings(f,group,'All',None)
        for r in data:
            if r['id'] in ('IDS040','Black','Maroon','Tan','Beige','Brown'):
                print('17 Nov - 1 Dec',r['id'], 'sold',r['sold'],'stock',r['on_hand'],'ST',r['st'],'missing',r['missing_stock'],'negative',r['negative_stock'])
    print("The colour and store values above use the latest imported stock. Compare with the same date and filters.")
if demo:sys.exit()
run,info=ref.latest_dec15_run(pv.ROOT)
if run is None:sys.exit('No complete December 15 saved run. Expected ST unverified.')
print('Saved run',run.name)
d=ref.dec81_rows(ref.sw22_load(pv.ROOT,run,info,ref.SW22_MODES[0],None)[0])
d=d[d.location_id.ne('__UNALLOCATED__')].copy()
d['design_key']=d.product_search_name.where(d.product_search_name.str.strip().ne(''),'Item '+d.item_id)
for family in ['Shoes','Bags']:
    f=api.Filters('2026-12-01','2026-12-15',family)
    a=d[d.family.eq(family)]
    check_leaders(f,a,ref.SW22_MODES[0])
    b,actual_run=pv.scoped_run(f)
    assert run==actual_run
    for key in ['location_id','design_key','item_id']:
        def pooled(frame):
            t=frame.groupby(key)[['actual_units','onhand','predicted_units']].sum(min_count=1)
            den=ref.dec81_base(t.actual_units,t.onhand)
            return t.assign(actual=t.actual_units/den,expected=t.predicted_units/den)
        orig=pooled(a)
        if key=='location_id':
            result=pd.DataFrame(pv.store_rows(f,master)).set_index(key).rename(columns={'sell_through':'actual','expected_st':'expected','sold':'actual_units','on_hand':'onhand','expected_units':'predicted_units'})
        else:
            result=pv.dec64_summaries(b,key=='design_key')[0].set_index('Design' if key=='design_key' else 'Item ID').rename_axis(key).rename(columns={'Actual ST':'actual','Expected ST (known)':'expected','Sold 1–15 Dec':'actual_units','On hand (known net)':'onhand','Expected 1–15 Dec (allocated)':'predicted_units'})
        compare(family+' '+key,orig,result,[(k,k) for k in orig.columns])
        print('Expected ST available',result.expected.notna().sum(),'of',len(result))
