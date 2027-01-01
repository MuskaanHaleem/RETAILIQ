import pandas as pd,numpy as np
C72_GROUP = ['location_id','season','family','gender','subcategory','detail_subcategory','color','size']
def campaign71_totals(h,f,keys,horizon):
    """Pool additive numerators/denominators, not ST percentages.
    Absent item/store balances are zero within supplied snapshots. Preserve unknown forecasts."""
    keys=list(keys)
    h=h.copy(); f=f.copy()
    if not keys:
        h['_total']='All';f['_total']='All';keys=['_total']
    hn=['actual_units','matched_sales','matched_abs','absolute_sales','closing_onhand','stock_keys']
    exp=f'expected_{horizon}';gap=f'gap_{horizon}'
    sold=f'expected_st_sold_{horizon}';supply=f'expected_st_supply_{horizon}'
    h=h[keys+hn+(['_no_snapshot'] if '_no_snapshot' in h else [])]
    a=h.groupby(keys,dropna=False,sort=False)[hn].sum(min_count=1).reset_index()
    a['closing_onhand']=a.closing_onhand.fillna(0).clip(lower=0)
    if '_no_snapshot' in h.columns:
        missing=h.groupby(keys,dropna=False,sort=False)['_no_snapshot'].any().to_numpy()
        a.loc[missing,'closing_onhand']=np.nan
    base=a.actual_units+a.closing_onhand
    a['actual_st']=100*a.actual_units/base.where(base.gt(0)&a.actual_units.ge(0))
    # Rebuild scenario columns from raw forecasts and available units, before pooling.
    stock=f.recorded_physical_stock.fillna(0).clip(lower=0)
    f['recorded_physical_stock']=stock
    f[supply]=stock.where(f[exp].notna())
    f[sold]=np.minimum(f[exp],stock)
    f[gap]=(f[exp]-stock).clip(lower=0)
    f['covered_expected']=f[exp].where(f[supply].notna())
    f['forecast_count']=f[exp].notna().astype(int)
    f['known_count']=f[gap].notna().astype(int)
    f['forecast_missing']=f[exp].isna().astype(int)
    f['stock_missing']=f[supply].isna().astype(int)
    fn=[exp,gap,sold,supply,'recorded_physical_stock','covered_expected','forecast_count','known_count','forecast_missing','stock_missing']
    b=f.groupby(keys,dropna=False,sort=False)[fn].sum(min_count=1).reset_index()
    b['projected_st']=100*b[sold]/b[supply].where(b[supply].gt(0))
    b['stock_coverage']=100*b[sold]/b[exp].where(b[exp].gt(0))
    b['coverage_days']=b[supply]/(b.covered_expected/horizon).where(b.covered_expected.gt(0))
    b['daily_sales']=b[exp]/horizon
    b=b.rename(columns={exp:'expected_units',gap:'stock_gap',supply:'usable_stock',sold:'covered_sold'})
    t=a.merge(b,on=keys,how='outer',validate='one_to_one')
    # Zero stock gap is not a confirmation of coverage when any group is unobserved.
    t['status']=np.select(
        [t.expected_units.isna(),t.stock_gap.isna(),t.stock_gap.gt(0),t.stock_missing.gt(0)|t.forecast_missing.gt(0)],
        ['Forecast unavailable','Stock unavailable','Stock gap · review','Partial coverage · review'],
        default='No measured gap')
    t.loc[t.expected_units.notna()&t.forecast_missing.gt(0),'status']='Partial forecast · review'
    # A single positive gap may still be partially measured; coverage columns stay visible.
    return t
def campaign82_rate(actual,days,horizon):
    """Constant daily conversion on the latest edition's original supply."""
    return np.minimum(100.,actual*horizon/days)
def campaign76_prior(hist,daily,events,audit,target,keys):
    # The target contributes only campaign identity and its scheduled duration.
    row=events.loc[events.event_id.eq(target)].iloc[0]
    days=int(row.days)
    valid=audit.loc[audit.close_stock_rows.gt(0)&audit.source_days.eq(audit.calendar_days),'event_id']
    prior=events.loc[events.campaign_key.eq(row.campaign_key)&events.phase.eq('Main')&
                     (pd.to_datetime(events.end)<pd.Timestamp(row.start))&events.event_id.isin(valid)]
    if row.campaign_key!='Year-End Sale | Main':
        prior=prior.loc[pd.to_datetime(prior.start).dt.year.eq(pd.Timestamp(row.start).year-1)].sort_values('start').tail(1)
    keys=list(keys)
    if not keys:
        keys=['_total']
        hist=hist.assign(_total='All')
        daily=daily.assign(_total='All')
    by=keys+['event_id']
    past=hist.loc[hist.event_id.isin(prior.event_id)]
    q=past.groupby(by,sort=False,dropna=False)[['actual_units','closing_onhand']].sum().reset_index()
    window=daily.loc[daily.event_id.isin(prior.event_id)&daily.event_day.le(days)]
    sold=window.groupby(by,sort=False,dropna=False).net_units.sum().reset_index()
    q=q.merge(sold,on=by,how='left',validate='one_to_one')
    q['units']=q.net_units.fillna(0)
    q['base']=q.actual_units+q.closing_onhand
    q['span']=q.event_id.map(prior.set_index('event_id').days).astype(float).clip(upper=days)
    q=q.loc[q.base.gt(0)&q.actual_units.ge(0)&q.span.gt(0)].copy()
    q['exposure']=q.base*q.span
    result=q.groupby(keys,sort=False,dropna=False).agg(net=('units','sum'),weight=('exposure','sum'),prior_count=('event_id','size')).reset_index()
    result['prior_st']=(100*days*result.net/result.weight).clip(0,100)
    return result[keys+['prior_st','prior_count']]
def year84_plan(history, assortment, days):
    """Same daily pace over the 18-day Main sale. Compute once before any display filters."""
    f=assortment.copy().reset_index(drop=True)
    if not len(history) or not len(f) or not f.recorded_physical_stock.notna().any():
        raise ValueError('Year-End history or current assortment is missing.')
    if history.duplicated(C72_GROUP).any() or f.duplicated(C72_GROUP).any():
        raise ValueError('Duplicate Year-End store and attribute rows.')
    if history.actual_units.isna().any():
        raise ValueError('Incomplete Year-End sales totals.')
    stock=f.recorded_physical_stock.fillna(0).clip(lower=0)
    keys=[x for x in C72_GROUP if x!='location_id']
    def pooled(frame,cols,values):
        if not cols:return pd.Series(values.sum(),index=frame.index)
        return values.groupby([frame[c] for c in cols],dropna=False,sort=False).transform('sum')
    # Store scores split the plan only. Their absolute magnitude cannot create demand.
    weight=f.expected_18.fillna(0).clip(lower=0)
    weight=weight.where(pooled(f,keys,weight)>0,stock)
    total=pooled(f,keys,weight)
    units=weight/total.where(total.gt(0))
    units=units.fillna(1/pooled(f,keys,pd.Series(1.,index=f.index)))
    if not days>0:raise ValueError('Invalid Year-End campaign duration')
    # Estimate demand independently of inventory. Stock limits fulfilled units only.
    def limit(cols):
        if not cols:return pd.Series(max(0,history.actual_units.sum())*18/days,index=f.index)
        totals=history.groupby(cols,sort=False,dropna=False).actual_units.sum().reset_index()
        sold=f[cols].merge(totals,on=cols,how='left',sort=False,validate='many_to_one').actual_units
        return sold.fillna(0).clip(lower=0)*18/days
    units=units*limit(keys)
    # Preserve returns at parent levels. A net-zero colour cannot inherit positive size forecasts.
    base=['family','detail_subcategory']
    for cols in [base+['color','size'],base+['color'],base, ['family'],[],]:
        tot=pooled(f,cols,units)
        units*= (limit(cols)/tot.where(tot.gt(0))).fillna(0).clip(0,1)
    f['expected_18']=units
    f['gap_18']=(units-stock).clip(lower=0)
    f['expected_st_supply_18']=stock
    f['expected_st_sold_18']=np.minimum(units,stock)
    return f