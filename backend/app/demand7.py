"""V94 demand calculations and React register projection."""
import numpy as np
import pandas as pd

def adaptive_sales_rate(x):
    """Shortest complete positive net-sales window; fall back only from known zero.
    A negative or missing window is a review condition, not a zero.
    Select the rate after pooling sales at the displayed reporting grain.
    """
    v15=x.l15d_net_units; v30=x.l30d_net_units; v60=x.l60d_net_units
    c15=x.complete_15d & np.isfinite(v15)
    c30=x.complete_30d & np.isfinite(v30)
    c60=x.complete_60d & np.isfinite(v60)
    use15=c15 & v15.gt(0)
    try30=c15 & v15.eq(0)
    use30=try30 & c30 & v30.gt(0)
    try60=try30 & c30 & v30.eq(0)
    use60=try60 & c60 & v60.gt(0)
    zero=try60 & c60 & v60.eq(0)
    x['avg_sale_daily']=np.select([use15,use30,use60,zero],[v15/15,v30/30,v60/60,0.0],default=np.nan)
    x['sales_basis']=np.select([use15,use30,use60,zero],['15 days','30 days','60 days','No net sales'],default='Check sales')
    x['rate_complete']=x.avg_sale_daily.notna()
    return x


def finish_register(x,h,tie_keys):
    rate=x.avg_sale_daily; stock=x.known_stock
    usable=np.isfinite(stock) & stock.ge(0)
    ok=x.stock_complete & x.rate_complete & usable
    # A partial known-stock subtotal is a provisional estimate only.
    partial=~x.stock_complete & x.rate_complete & rate.gt(0) & usable
    x['stock_estimated']=partial
    x['rounded_avg_sale']=np.floor(rate+0.5).mask(rate.gt(0)&rate.lt(1),1.0)
    gross=rate*h
    x['gross_demand']=np.floor(gross+0.5)
    x['stock_days_display']=np.floor(stock.div(rate.where(rate.gt(0)))+0.5).where(ok|partial)
    x['stock_required']=np.floor((gross-stock).clip(lower=0)+0.5).where(ok|partial)
    x['business_status']=np.select([~x.rate_complete,partial,~x.stock_complete|~usable,rate.eq(0),stock.eq(0)&rate.gt(0),x.stock_required.gt(0)],['Check sales','Partial stock / estimate','Check stock','No recorded demand','Out of stock','Refill needed'],default='Stock sufficient')
    # Preserve completeness-first and descending L15D sales within each group.
    full=ok & np.isfinite(x.stock_days_display) & rate.gt(0)
    positive=rate.gt(0)|x.l15d_net_units.gt(0)
    zero=ok & rate.eq(0)
    x['_display_priority']=np.select([full,partial,positive,zero],[0,1,2,3],default=4)
    return x.sort_values(['_display_priority','l15d_net_units']+tie_keys,ascending=[True,False]+[True]*len(tie_keys),na_position='last',kind='stable').drop(columns='_display_priority')

def demand_register(q,h):
    x=q.copy()
    for n in (15,30,60):
        x[f'l{n}d_net_units']=x[f'L{n}']
        x[f'complete_{n}d']=np.isfinite(x[f'L{n}'])
    x['stock_complete']=np.isfinite(x.on_hand)&x.on_hand.ge(0)
    x['known_stock']=x.on_hand.where(x.stock_complete)
    x=finish_register(adaptive_sales_rate(x),h,['item_id','location_id'])
    x['daily']=x.avg_sale_daily
    x['basis']=x.sales_basis
    x['demand']=x.gross_demand
    x['gap']=x.stock_required
    x['cover']=x.stock_days_display
    x['status']=x.business_status
    x['_bucket']=np.select([x.on_hand.gt(0),x.on_hand.eq(0)],[0,1],default=2)
    x=x.sort_values(['_bucket','L15','on_hand','location_id','item_id'],ascending=[True,False,False,True,True],na_position='last',kind='stable')
    return x[['location_id','item_id','invent_color','invent_size','design','store_name','on_hand','daily','basis','L15','L30','L60','demand','gap','cover','status']]
