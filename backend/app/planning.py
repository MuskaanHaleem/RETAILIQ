"""Read-only retail plans. Never allocate against imputed closing stock."""
from math import ceil
import numpy as np
import pandas as pd
from .data import json_records
from .v94_metrics import sw25_location_role
from .demand7 import adaptive_sales_rate, finish_register

PAIR=['location_id','item_id']
SKU=['family','item_id','invent_color','invent_size']

def frozen_frame(d):
    x=d.assign(sold=d.actual_units,store_name=d.store,design=d.design_key,on_hand=d.onhand)
    x.loc[x.stock_imputed,'on_hand']=np.nan
    x['branch']=x.location_id.str.startswith('IDS') & x.store_name.fillna('').map(sw25_location_role).eq('Branch / unverified')
    return x

def routes(d,visible=None,audit=None):
    x=d.loc[d.branch & d.on_hand.ge(0) & d.sold.ge(0) & d.on_hand.mod(1).eq(0)].copy()
    if 'sales_issue' in x:x=x[~x.sales_issue]
    x=x.loc[~x.duplicated(PAIR,keep=False) & x.item_id.notna() & x.item_id.ne('')]
    if 'missing_sale_row' in x:x=x.loc[~x.missing_sale_row].copy()
    x['st']=x.sold/(x.sold+x.on_hand).replace(0,np.nan)
    x['reserve']=np.ceil(x.sold*1.25).clip(lower=1)
    x['need']=np.ceil(1.25*x.sold)-x.on_hand
    if audit is not None:
        audit.update(checked=len(x),excluded=int(d.branch.sum()-len(x)),donors=int((x.on_hand>x.reserve).sum()),receivers=int((x.need>0).sum()))
    x=x.loc[x.st.notna() & ((x.on_hand>x.reserve)|(x.need>0))]
    x=x.sort_values(['st','on_hand','location_id'],ascending=[True,False,True])
    out=[]
    x=x[x.duplicated(SKU,keep=False)]
    for _,g in x.groupby(SKU,sort=False,dropna=False):
        if len(g)<2:continue
        donors=[[r,int(r.on_hand)] for r in g.itertuples() if r.on_hand>r.reserve]
        for b in reversed(list(g.itertuples())):
            if b.need<=0:continue
            stock=int(b.on_hand)
            for pair in donors:
                a,balance=pair
                if a.st>=b.st or balance<=stock:continue
                units=min(balance-int(a.reserve),ceil(1.25*b.sold)-stock,(balance-stock+1)//2)
                if units<=0:continue
                pair[1]-=units
                stock+=units

                out.append(dict(sender_id=a.location_id,receiver_id=b.location_id,item_id=a.item_id,design=a.design,colour=a.invent_color,size=a.invent_size,
                    source=f'{a.store_name} ({a.location_id})',destination=f'{b.store_name} ({b.location_id})',
                    units=units,from_actual_st=a.st,to_actual_st=b.st,
                    from_sold=int(a.sold),to_sold=int(b.sold),
                    from_stock=int(a.on_hand),to_stock=int(b.on_hand),
                    reserve=int(a.reserve),target=ceil(1.25*b.sold),
                    review='Zero net sales at sender' if a.sold==0 else 'Sender has sales',
                    from_before=balance,
                    from_after=pair[1],to_before=stock-units,to_after=stock))
                if stock>=1.25*b.sold:break
    totals={}
    for r in out:
        for field in ('sender_id','receiver_id'):
            key=(r['item_id'],r[field])
            totals[key]=totals.get(key,0)+r['units']
    for r in out:
        r['total_out']=totals[r['item_id'],r['sender_id']]
        r['total_in']=totals[r['item_id'],r['receiver_id']]
        r['sender_final']=r['from_stock']-r['total_out']
        r['receiver_final']=r['to_stock']+r['total_in']
    if visible is not None:
        out=[r for r in out if {r['sender_id'],r['receiver_id']}&visible]
    return sorted(out,key=lambda r:(r['from_sold'] is None,r['to_stock']>0,-r['to_actual_st'],-r['units']))

def register(d,raw,end,h,grain,frozen):
    x=d.loc[d.branch].copy()
    if x.empty:return []
    if x.duplicated(PAIR).any():raise ValueError('Multiple variants for one store and item ID. Review the product mapping.')
    x['known_stock']=x.on_hand.where(x.on_hand.ge(0))
    x['stock_complete']=x.known_stock.notna()
    cut=pd.Timestamp(end)
    for n in (15,30,60):
        col=f'l{n}d_net_units'
        stop=cut-pd.Timedelta(days=15 if frozen else 0)
        part=raw.loc[raw.sales_date.between(cut-pd.Timedelta(days=n-1),stop)]
        days=n-(15 if frozen else 0)
        if part.sales_date.nunique()!=days:
            x[col]=np.nan
        else:
            totals=part.groupby(PAIR).qty.sum(min_count=1)
            x[col]=totals.reindex(pd.MultiIndex.from_frame(x[PAIR]),fill_value=0).to_numpy()
            if frozen:x[col]+=x.sold
        x[f'complete_{n}d']=x[col].notna()
    keys={'design':['design'],'item':['item_id','design','invent_color','invent_size'],
          'detail':['item_id','design','invent_color','invent_size','location_id','store_name'],
          'store':['location_id','store_name']}[grain]
    agg={'known_stock':('known_stock',lambda s:s.sum(min_count=1)),'stock_complete':('stock_complete','all'),
         'items':('item_id','nunique'),'photo_id':('item_id','first')}
    for n in (15,30,60):
        col=f'l{n}d_net_units'
        agg[col]=(col,lambda s:s.sum(min_count=1))
        flag=f'complete_{n}d'
        agg[flag]=(flag,'all')
    if grain=='detail':
        t=x.assign(items=1,photo_id=x.item_id)
    else:
        t=x.groupby(keys,dropna=False).agg(**agg).reset_index()
    t=finish_register(adaptive_sales_rate(t),h,keys)
    t['_stock']=np.select([t.known_stock.gt(0),t.known_stock.eq(0)],[0,1],default=2)
    t=t.sort_values(['_stock','l15d_net_units'],ascending=[True,False],kind='stable')
    return json_records(t[keys+['photo_id','items','known_stock','l60d_net_units','l30d_net_units','l15d_net_units',
        'avg_sale_daily','sales_basis','rounded_avg_sale','stock_days_display','gross_demand','stock_required','business_status']])

def check_snapshot_sales(d,run):
    """Validate zeroes against the exact staged export, never against a different cutoff."""
    import json,hashlib
    path=run/'december_sales_staged.csv'
    d=d.copy()
    d['missing_sale_row']=True
    d['sales_issue']=False
    if not path.is_file():
        return d,'Staged sales unavailable. Transfers paused.'
    meta=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    expected=meta.get('sha256',{}).get(path.name)
    if not expected or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        return d,'Sales file unverified. Transfers paused.'
    t=pd.read_csv(path,dtype={'item_id':str,'location_id':str},usecols=PAIR+['sales_date','net_units'])
    if len(t)!=meta.get('files',{}).get(path.name):
        return d,'Sales file row count differs. Transfers paused.'
    dates=pd.to_datetime(t.sales_date,errors='coerce').dt.normalize()
    for k in PAIR:t[k]=t[k].str.strip().str.upper()
    t['net_units']=pd.to_numeric(t.net_units,errors='coerce')
    if (not dates.between('2026-12-01','2026-12-15').all() or
        not np.isfinite(t.net_units).all() or t[PAIR].isna().any().any() or t[PAIR].eq('').any().any()):
        return d,'Invalid staged transactions. Transfers paused.'
    complete=(meta.get('status')=='complete' and meta.get('run_id')==run.name
              and meta.get('sales_through')=='2026-12-15'
              and meta.get('assume_complete_sales_export') is True and dates.nunique()==15)
    keys=pd.MultiIndex.from_frame(d[PAIR])
    units=t.groupby(PAIR).net_units.sum(min_count=1)
    recorded=units.reindex(keys,fill_value=0 if complete else np.nan).to_numpy()
    d['missing_sale_row']=pd.isna(recorded)
    d['sales_issue']=~d.missing_sale_row & ~np.isclose(d.sold,recorded,rtol=0,atol=1e-8)
    if not complete:
        return d,'Only matched sales rows are eligible. Export completeness could not be confirmed.'
    stock=run/'december_inventory_staged.csv'
    if meta.get('refresh_kind')=='dec15_adaptive':
        if (meta.get('inventory_through')!='2026-12-15' or not stock.is_file() or
            hashlib.sha256(stock.read_bytes()).hexdigest()!=meta['sha256'].get(stock.name)):
            d['on_hand']=np.nan
            return d,'Closing inventory could not be verified. Transfers paused.'
        inv=pd.read_csv(stock,dtype={k:str for k in PAIR},usecols=PAIR+['inventory_date','onhand'])
        if len(inv)!=meta['files'].get(stock.name):raise ValueError('Unexpected inventory row count')
        inv['inventory_date']=pd.to_datetime(inv.inventory_date).dt.normalize()
        for k in PAIR:inv[k]=inv[k].str.strip().str.upper()
        if inv.duplicated(PAIR+['inventory_date']).any():raise ValueError('Duplicate daily inventory')
        observed=inv[inv.inventory_date.between('2026-12-01','2026-12-15') & inv.onhand.ge(0)]
        daily=observed.assign(available=observed.onhand.gt(0)).groupby(PAIR).available.agg(['count','sum'])
        d['stock_days']=daily['sum'].where(daily['count'].eq(15)).reindex(keys).to_numpy()
        inv=inv[inv.inventory_date.eq('2026-12-15')]
        actual=inv.set_index(PAIR,verify_integrity=True).onhand.reindex(keys).to_numpy()
        d.loc[~np.isclose(d.on_hand,actual,rtol=0,atol=1e-8),'on_hand']=np.nan
    last=t.assign(day=dates).groupby(PAIR+['day']).net_units.sum().reset_index()
    d['last_sale']=last[last.net_units.gt(0)].groupby(PAIR).day.max().reindex(keys).to_numpy()
    return d,'Complete sales export checked for 1–15 Dec. No transaction means zero net sales. Conflicting totals and missing stock are excluded.'

def store_evidence(d):
    x=d[d.branch].copy()
    if x.empty:return []
    x['unverified']=x.get('missing_sale_row',False)
    x['issue']=x.get('sales_issue',False)
    bad=x.on_hand.isna()|x.on_hand.lt(0)|x.on_hand.mod(1).ne(0)|x.sold.lt(0)|x.issue|x.duplicated(PAIR,keep=False)
    x['net_sold']=x.sold.mask(x.unverified|x.issue)
    supply=x.net_sold+x.on_hand
    x['st']=x.net_sold/supply.where(supply.gt(0)&~bad)
    x['target']=np.ceil(1.25*x.net_sold).where(~bad)
    x['reason']=np.select([x.issue,bad,x.unverified,x.on_hand.lt(x.target),x.on_hand.gt(x.target.clip(lower=1))],
        ['Sales mismatch','Check stock or sales','Check source sales','Below target','Surplus'],default='No shortage')
    return json_records(x.sort_values(['net_sold','on_hand'],ascending=False)[['store_name','location_id','net_sold','on_hand','st','target','reason']])


def decision_context(rows,d,raw,start,end,frozen):
    if not rows:return
    cut=pd.Timestamp(end)
    first=pd.Timestamp(start)
    days=(cut-first).days+1
    facts=d.set_index(PAIR)
    if not frozen:
        period=raw[raw.sales_date.between(first,cut)]
        daily=period.groupby(PAIR+['sales_date']).qty.sum(min_count=1).reset_index()
        facts['last_sale']=daily[daily.qty.gt(0)].groupby(PAIR).sales_date.max()
    for n in (30,60):
        begin=cut-pd.Timedelta(days=n-1)
        stop=first-pd.Timedelta(days=1) if frozen else cut
        part=raw[raw.sales_date.between(begin,stop)]
        if part.sales_date.nunique()==(stop-begin).days+1 and part.qty.notna().all():
            totals=part.groupby(PAIR).qty.sum().reindex(facts.index,fill_value=0)
            facts[str(n)]=totals+facts.sold if frozen else totals
    facts=facts[~facts.index.duplicated(keep=False)].to_dict('index')
    for r in rows:
        r.update(period_start=str(start),period_end=str(end),period_days=days)
        for side,field,final in [('from','sender_id','sender_final'),('to','receiver_id','receiver_final')]:
            info=facts[r[field],r['item_id']]
            last=info.get('last_sale')
            r[side+'_last_sale']=None if pd.isna(last) else str(pd.Timestamp(last).date())
            for col,key in [('30','30d'),('60','60d'),('stock_days','stock_days'),('remaining_predicted_units','forecast')]:
                val=info.get(col)
                r[side+'_'+key]=None if pd.isna(val) else float(val)
            sold=r[side+'_sold']
            for suffix,units in [('cover',r[side+'_stock']),('final_cover',r[final])]:
                r[side+'_'+suffix]=round(units*days/sold,1) if sold else None
        forecast=r['from_forecast']
        if forecast is not None and forecast>r['sender_final']:
            decision='Review sender forecast'
        elif r['to_stock']==0:decision='Stockout'
        elif r['to_sold']==1:decision='Review low volume'
        else:decision='Replenishment'
        r['decision']=decision
