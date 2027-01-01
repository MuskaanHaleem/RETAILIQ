"""V94 movement classification, reused at item and pooled design level."""
import numpy as np
import pandas as pd
def itemwise_movers(d, future=False):
    """Relative sales volume, computed on the full horizon before product filters.
    Actual movement is independent of forecast availability and of the sell-through ratio.
    Slow stock requires valid remaining inventory. Forecast movement is a scenario only.
    """
    x=d.copy(); units=x.predicted_units if future else x.sold
    x['movement_units']=units
    x['movement_low_cutoff']=np.nan; x['movement_high_cutoff']=np.nan
    x['mover']='Needs review'
    if future:
        # Do not classify missing stock or impossible supply scenarios as reliable movement.
        eligible=x.valid & x.expected.between(0,1) & units.notna() & units.ge(0)
        remaining=x.remaining
    else:
        eligible=units.notna() & units.ge(0)
        remaining=x.stock
    zero=eligible & units.eq(0)
    x.loc[units.eq(0) & x.stock.eq(0),'mover']='Inactive'
    x.loc[zero & x.valid & remaining.gt(0),'mover']='Slow movers'
    positive=eligible & units.gt(0)
    x.loc[positive,'mover']='Steady movers'
    for _,g in x.loc[positive].groupby('family',dropna=False):
        if len(g)<4: continue
        u=g.movement_units
        low,high=u.quantile([.25,.75]).tolist()
        x.loc[g.index,'movement_low_cutoff']=low
        x.loc[g.index,'movement_high_cutoff']=high
        # Do not split identical sales values across classes; tied cutoffs use strict tails.
        fast=u.ge(high) if high>low else u.gt(high)
        slow=u.le(low) if high>low else u.lt(low)
        x.loc[g.index[fast],'mover']='Fast movers'
        slow_ids=g.index[slow & x.loc[g.index,'valid'] & remaining.loc[g.index].gt(0)]
        x.loc[slow_ids,'mover']='Slow movers'
    return x

def movers(d,by,pace,saved=False):
    if pace=='All movers' or d.empty:return d
    key=('design_key' if saved else 'design') if by=='design' else 'item_id'
    keys=['family',key]
    sales,stock=('actual_units','onhand') if saved else ('sold','on_hand')
    base=d[d.in_reporting_scope.eq(True)] if 'in_reporting_scope' in d else d
    if base.empty:return d.iloc[:0]
    grouped=base.groupby(keys,dropna=False,sort=False)
    x=grouped[[sales,stock]].sum(min_count=1).reset_index().rename(columns={sales:'sold',stock:'stock'})
    x['valid']=x.stock.gt(0)&x.sold.ge(0)&grouped[stock].min().reset_index(drop=True).ge(0)
    x=itemwise_movers(x)
    return d.merge(x.loc[x.mover.eq(pace),keys],on=keys,how='inner',validate='many_to_one')
