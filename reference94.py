"""IDEAS Retail Intelligence | read-only PostgreSQL dashboard + notebook forecasts.
Launch from project root: python -m streamlit run app/sell_through_app_v94.py --theme.base light --server.address localhost
"""
from pathlib import Path
from datetime import datetime
import os
from html import escape
import base64
import io
from urllib.parse import urlparse
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

KEY = ['location_id','item_id','invent_color','invent_size']
FKEY = ['location_id','store_name','level_4','product_search_name']
ATTR = ['store_name','product_name','product_search_name','level_1','level_2','level_3','level_4','retail_price']
TEXT = list(dict.fromkeys(KEY+FKEY+ATTR[:-1]))
NUM = ['qty','sales','onhand_quantity','available_onhand_quantity','retail_price']
COLS = list(dict.fromkeys(['sales_date']+TEXT+NUM))
GREEN='#296A64'; TEAL='#548BA8'; INK='#1C2D46'; GOLD='#BD8952'; GREY='#8391A6'; PALE='#E9EEF7'


CATEGORY_FIELDS = {'level_2', 'level_3', 'level_4'}

def display_category(value):
    """Presentation only; never change the source value or forecast join keys."""
    if isinstance(value, str) and value.startswith('FA-'):
        return value[3:]
    return value


def display_composite(value):
    if not isinstance(value, str):
        return value
    return ' | '.join(display_category(v) for v in value.split(' | '))


def display_table(data):
    view = data.copy()
    for c in CATEGORY_FIELDS.intersection(view.columns):
        view[c] = view[c].map(lambda v: ' / '.join(display_category(x) for x in v.split(' / ')) if isinstance(v,str) else v)
    if 'label' in view.columns:
        view['label'] = view['label'].map(display_composite)
    return view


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


def forecast_families(p, master):
    # Use the same resolved family for saved forecasts without changing FKEY.
    mapping=master.groupby(FKEY,dropna=False)['family'].agg(
        lambda x: x.iloc[0] if x.nunique()==1 else 'Other / review'
    ).reset_index()
    out=p.drop(columns=['family'],errors='ignore').merge(mapping,on=FKEY,how='left',validate='many_to_one')
    out['family']=out.family.fillna('Other / review')
    return out


def prepare(raw):
    missing=set(COLS)-set(raw.columns)
    if missing: raise ValueError(f'Missing database columns: {sorted(missing)}')
    d=raw[COLS].copy()
    d['sales_date']=pd.to_datetime(d.sales_date,errors='raise').dt.normalize()
    for c in TEXT: d[c]=d[c].astype('string')
    for c in NUM: d[c]=pd.to_numeric(d[c],errors='raise')
    if d[KEY].isna().any().any() or d[KEY].eq('').any().any(): raise ValueError('Missing inventory identity. Review Notebook 01 before aggregating.')
    if d.loc[d.sales_date.isna(),'qty'].notna().any() or d.loc[d.sales_date.notna(),'qty'].isna().any(): raise ValueError('Unexpected missing or undated sales quantity. Review source data.')
    g=d.groupby(KEY,dropna=False,sort=False)
    if g.onhand_quantity.count().gt(1).any() or g.available_onhand_quantity.count().gt(1).any(): raise ValueError('Repeated inventory records detected. Cannot safely sum stock; review the inventory grain first.')
    conflicts=[c for c in ATTR if g[c].nunique().gt(1).any()]
    if conflicts: raise ValueError(f'Conflicting product/store attributes: {conflicts}. Resolve before aggregation.')
    master=g[ATTR].first().join(g[['onhand_quantity','available_onhand_quantity']].sum(min_count=1)).reset_index().rename(columns={'onhand_quantity':'on_hand','available_onhand_quantity':'available_onhand'})
    master['family']=resolved_family(master.level_4,master.product_name)
    # If future imports disagree about one item, keep it out of both families.
    ambiguous=master.groupby('item_id')['family'].transform('nunique').gt(1)
    master.loc[ambiguous,'family']='Other / review'
    return d,master


def calculate(master, raw, start, end):
    # Filter dates on sales only; inventory remains the latest imported snapshot.
    tx=raw.loc[raw.sales_date.between(pd.Timestamp(start),pd.Timestamp(end))].merge(master[KEY+['family']],on=KEY,how='inner',validate='many_to_one')
    sold=tx.groupby(KEY,dropna=False)[['qty','sales']].sum(min_count=1).rename(columns={'qty':'sold','sales':'sales_value'}).reset_index()
    detail=master.merge(sold,on=KEY,how='left',validate='one_to_one')
    detail['receiving']=detail[['sold','on_hand']].sum(axis=1,min_count=1)
    detail['sell_through']=detail.sold/detail.receiving.where(detail.receiving.ne(0))
    detail['missing_stock']=detail.on_hand.isna()
    detail['negative_stock']=detail.on_hand.lt(0)
    return detail,tx


def summary(detail, dims):
    g=detail.groupby(dims,dropna=False,sort=False)
    s=g[['sold','on_hand','available_onhand','sales_value']].sum(min_count=1).reset_index()
    s['missing_stock']=g.missing_stock.sum().to_numpy()
    s['negative_stock']=g.negative_stock.sum().to_numpy()
    s['negative_sales']=g.sold.agg(lambda x: x.lt(0).sum()).to_numpy()
    s['receiving']=s[['sold','on_hand']].sum(axis=1,min_count=1)
    s['sell_through']=s.sold/s.receiving.where(s.receiving.ne(0))
    return s


def totals(d):
    sold,stock,available,revenue=d[['sold','on_hand','available_onhand','sales_value']].sum(min_count=1)
    receiving=pd.Series([sold,stock]).sum(min_count=1)
    return dict(sold=sold,on_hand=stock,available_onhand=available,sales_value=revenue,receiving=receiving,sell_through=sold/receiving if pd.notna(receiving) and receiving!=0 else np.nan,asp=revenue/sold if pd.notna(sold) and sold>0 else np.nan)


def fmt(v, kind='num'):
    if pd.isna(v): return '—'
    if kind=='pct': return f'{v:.2%}'
    if kind=='money': return f'PKR {v:,.0f}'
    return f'{v:,.2f}'.rstrip('0').rstrip('.')


def style(fig,height=330):
    fig.update_layout(height=height,margin=dict(l=12,r=18,t=18,b=18),paper_bgcolor='white',plot_bgcolor='white',font=dict(family='Arial',size=12,color=INK),legend=dict(orientation='h',y=1.06,x=0),hoverlabel=dict(bgcolor='white',font_color=INK),colorway=[GREEN,TEAL,GOLD,GREY])
    fig.update_xaxes(showgrid=False,zeroline=False,automargin=True)
    fig.update_yaxes(gridcolor='#E7EBF3',zeroline=False,automargin=True)
    return fig


def monthly(tx, start, end):
    m=tx.groupby(tx.sales_date.dt.to_period('M'))[['sales','qty']].sum(min_count=1).reindex(pd.period_range(start,end,freq='M')).fillna(0)
    m.index=m.index.to_timestamp()
    f=make_subplots(specs=[[{'secondary_y':True}]])
    f.add_trace(go.Bar(x=m.index,y=m.sales,name='Net sales incl. tax',marker_color=TEAL,hovertemplate='%{x|%b %Y}<br>PKR %{y:,.2f}<extra></extra>'),secondary_y=False)
    f.add_trace(go.Scatter(x=m.index,y=m.qty,name='Net units',mode='lines+markers',line=dict(color=INK,width=3),hovertemplate='%{x|%b %Y}<br>%{y:,.0f} units<extra></extra>'),secondary_y=True)
    f.update_yaxes(title='Sales (PKR)',secondary_y=False); f.update_yaxes(title='Net units',secondary_y=True,showgrid=False)
    f.update_xaxes(tickformat='%b %Y'); return style(f,350)


def rank_chart(d, dim, measure, n=12):
    a=summary(d,[dim]).dropna(subset=[measure]).nlargest(n,measure).sort_values(measure)
    labels=a[dim].fillna('(Missing)').astype(str)
    bar_labels=[fmt(x,'pct' if measure=='sell_through' else 'money' if measure=='sales_value' else 'num') for x in a[measure]]
    f=go.Figure(go.Bar(x=a[measure],y=labels,orientation='h',marker_color=TEAL,text=bar_labels,textposition='auto',customdata=a[['sold','on_hand','receiving','sell_through','sales_value']].to_numpy(),hovertemplate='%{y}<br>Sold: %{customdata[0]:,.0f}<br>On hand: %{customdata[1]:,.0f}<br>Receiving: %{customdata[2]:,.0f}<br>Flush out: %{customdata[3]:.2%}<br>Sales: PKR %{customdata[4]:,.2f}<extra></extra>'))
    if measure=='sell_through': f.update_xaxes(tickformat='.0%')
    f.update_yaxes(type='category')
    if dim in CATEGORY_FIELDS:
        clean = labels.map(display_category)
        f.update_yaxes(tickmode='array', tickvals=labels.tolist(), ticktext=clean.tolist())
        f.update_traces(hovertext=clean.tolist(), hovertemplate=f.data[0].hovertemplate.replace('%{y}', '%{hovertext}'))
    return style(f,max(300,24*len(a)+65))



DIMENSIONS = {
    'Size': ['invent_size'], 'Colour': ['invent_color'],
    'Store': ['location_id','store_name'],
    'Design': ['level_4','product_search_name'],
    'Price band': ['price_band'],
    'Product name': ['product_name'], 'Item ID': ['item_id'],
    'Detailed category': ['level_4'], 'Product family': ['family'],
}

def price_bands(d):
    d=d.copy()
    price=d.retail_price.where(d.retail_price.gt(0))
    d['price_band']=pd.cut(price,bins=[0,4000,6000,8000,np.inf],labels=['Up to 4,000','Over 4,000 to 6,000','Over 6,000 to 8,000','Above 8,000']).astype('string').fillna('Unknown / invalid')
    return d


def classify(s, low=.30, high=.70, min_receiving=10):
    if not 0 <= low < high <= 1: raise ValueError('Risk threshold must be below winning threshold.')
    s=s.copy()
    invalid=(s.missing_stock.gt(0)|s.negative_stock.gt(0)|s.negative_sales.gt(0)|s.receiving.isna()|s.receiving.le(0)|s.sell_through.lt(0)|s.sell_through.gt(1))
    # NULL sales = no recorded sales in the selected extract, not a verified zero.
    # Keep these rows visible separately and do not assign a fabricated ratio.
    blank=s.sold.isna()
    s['performance']=np.select([invalid,blank & s.on_hand.gt(0),blank,s.receiving.lt(min_receiving),s.sell_through.ge(high),s.sell_through.lt(low)&s.on_hand.gt(0)],['Review data','No recorded sales / stock remains','No recorded sales','Low volume','Winning','At risk'],default='Average')
    return s


def rank_data(s, metric, n, ascending=False):
    valid=s[s[metric].notna()].copy()
    if metric=='sell_through':
        valid=valid[~valid.performance.eq('Review data')]
    return valid.sort_values([metric,'label'],ascending=[ascending,True],kind='stable').head(n)


def comparison_chart(s,metric):
    x=s.sort_values(metric,ascending=True)
    colors={'Winning':GREEN,'At risk':'#B34F51','Average':GOLD,'Low volume':GREY,'Review data':'#9D785A','No recorded sales / stock remains':'#8A819D','No recorded sales':GREY}
    fig=go.Figure(go.Bar(x=x[metric],y=x.label,orientation='h',marker_color=[colors.get(v,TEAL) for v in x.performance],text=[fmt(v,'pct' if metric=='sell_through' else 'money' if metric=='sales_value' else 'num') for v in x[metric]],textposition='auto',customdata=x[['sold','on_hand','receiving','sell_through','performance']].to_numpy(),hovertemplate='%{y}<br>Sold: %{customdata[0]}<br>On hand: %{customdata[1]}<br>Receiving: %{customdata[2]}<br>Flush out: %{customdata[3]:.2%}<br>Status: %{customdata[4]}<extra></extra>'))
    if metric=='sell_through': fig.update_xaxes(tickformat='.0%')
    fig.update_yaxes(type='category')
    clean = x.label.map(display_composite)
    fig.update_yaxes(tickmode='array', tickvals=x.label.tolist(), ticktext=clean.tolist())
    fig.update_traces(hovertext=clean.tolist(), hovertemplate=fig.data[0].hovertemplate.replace('%{y}', '%{hovertext}'))
    return style(fig,max(300,30*len(x)+65))


def valid_image_url(value):
    if not isinstance(value,str): return False
    try:
        u=urlparse(value)
        return u.scheme=='https' and u.hostname=='cdn.shopify.com' and not u.username and not u.password and u.port in (None,443)
    except ValueError:
        return False


def retail_price_label(values):
    """Display source retail price; never sum or average prices across stores."""
    prices=pd.to_numeric(values,errors='coerce').dropna()
    prices=prices[np.isfinite(prices) & prices.gt(0)]
    if prices.empty:
        return 'Retail price: Not available'
    def money(v):
        return 'PKR '+f'{v:,.2f}'.rstrip('0').rstrip('.')
    lo,hi=prices.min(),prices.max()
    if lo==hi:
        return 'Retail price: '+money(lo)
    return 'Retail price: '+money(lo)+' – '+money(hi)


def catalogue_data(detail, images):
    # Aggregate at item level BEFORE attaching the unique image mapping.
    # This preserves store, colour and size filters and avoids multiplying stock/sales.
    cols=['item_id','product_name','family','level_4','product_search_name']+(['workspace_gender'] if 'workspace_gender' in detail else [])
    def joined(v):
        return ' / '.join(sorted(set(v.dropna().astype(str))))
    meta=detail.groupby('item_id',dropna=False)[cols[1:]].agg(joined).reset_index()
    cat=summary(detail,['item_id']).merge(meta,on='item_id',validate='one_to_one')
    cat=cat.merge(images[['item_id','image_url']],on='item_id',how='left',validate='one_to_one')
    cat['has_image']=cat.image_url.map(valid_image_url)
    return cat


def reporting_design_ids(d):
    """Identical design identity to V12; shared with variant filter."""
    def norm(s): return s.astype('string').fillna('').str.strip().str.upper().str.replace(r'\s+',' ',regex=True)
    n=norm(d.product_name); code=norm(d.product_search_name)
    return pd.Series(np.where(~code.isin(['','NULL','N/A','NONE','NAN']),n+' | '+code,'ITEM | '+d.item_id.astype(str).str.strip()),index=d.index)


def select_matching_variants(detail, design_ids, colours=(), sizes=()):
    """Filter source-grain rows, never apportion or duplicate a design forecast."""
    d=detail.copy()
    d['design_id']=reporting_design_ids(d)
    d=d[d.design_id.isin(design_ids)]
    if colours: d=d[d.invent_color.astype(str).isin(colours)]
    if sizes: d=d[d.invent_size.astype(str).isin(sizes)]
    return d



def resolve_design_photo(variants, design_id, representative_item, sources, colours=(), sizes=()):
    """Prefer mapped selected variants; never borrow an image from a different design."""
    rows=variants[variants.design_id.eq(design_id)].copy()
    if rows.empty:
        key=str(representative_item)
        return sources.get(key), key if key in sources else None, 'Forecast representative SKU'
    rows['item_key']=rows.item_id.astype(str)
    rows=rows[rows.item_key.isin(sources)].copy()
    if rows.empty: return None,None,''
    rows['colour_match']=rows.invent_color.astype(str).isin(colours) if colours else True
    rows['size_match']=rows.invent_size.astype(str).isin(sizes) if sizes else True
    rows['representative']=rows.item_key.eq(str(representative_item))
    rows=rows.sort_values(['colour_match','size_match','representative','item_key'],ascending=[False,False,False,True])
    r=rows.iloc[0]; key=r.item_key
    note=f'Photo: SKU {key} · {r.invent_color} / {r.invent_size}'
    if colours and not r.colour_match: note+=' · representative colour, not selected colour'
    elif sizes and not r.size_match: note+=' · representative size, not selected size'
    return sources[key],key,note


def prediction_reporting_join(detail, q, is_future):
    """Attach forecasts without altering the existing actual measure or source grain."""
    d=detail.copy()
    d['design_id']=reporting_design_ids(d)
    g=d.groupby('design_id',dropna=False,sort=False)
    live=g[['sold','on_hand']].sum(min_count=1).join(g[['family','level_4','retail_price','item_id']].first()).join(g[['missing_stock','negative_stock']].sum()).reset_index().rename(columns={'retail_price':'live_price','item_id':'live_item','family':'live_family','level_4':'live_level_4'})
    live['in_reporting']=True
    out=live.merge(q.rename(columns={'actual_net_units':'history_actual_units'}),on='design_id',how='outer',validate='one_to_one')
    out['in_reporting']=out.in_reporting.eq(True)
    for c,l in [('family','live_family'),('level_4','live_level_4'),('price','live_price'),('representative_item_id','live_item')]: out[c]=out[l].combine_first(out[c])
    out['reporting_supply']=out[['sold','on_hand']].sum(axis=1,min_count=1) if not is_future else np.nan
    den=out.reporting_supply.where(out.reporting_supply.ne(0)); out['reporting_actual_ratio']=out.sold/den
    valid=out.in_reporting & out.reporting_supply.gt(0)&out.missing_stock.eq(0)&out.negative_stock.eq(0)
    out['reporting_expected_ratio']=(out.predicted_net_units/den).where(valid)
    out['reporting_gap_pp']=100*(out.reporting_actual_ratio-out.reporting_expected_ratio).where(valid)
    out['scenario_supply']=out.on_hand.where(out.in_reporting & out.on_hand.gt(0)&out.missing_stock.eq(0)&out.negative_stock.eq(0))
    out['scenario_ratio']=out.predicted_net_units/out.scenario_supply
    out['verified_expected_ratio']=out.predicted_net_units/out.verified_supply.where(out.verified_supply.gt(0))
    return out



# Presentation-only helpers. No model, database or sell-through calculation changes.
PREDICTIVE_CARD_CSS = """<style>
.pred-grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:12px 0 20px;font-family:inherit;}
.pred-card {background:#fff;border:1px solid #DBE3EE;border-radius:18px;overflow:hidden;box-shadow:0 5px 18px rgba(23,52,46,.045);color:#17342e;display:flex;flex-direction:column;min-width:0;}
.pred-card * {box-sizing:border-box;}
.pred-head {display:grid;grid-template-columns:140px minmax(0,1fr);gap:16px;padding:18px 18px 15px;align-items:center;}
.pred-photo {height:165px;width:140px;display:flex;align-items:center;justify-content:center;background:#F5F7FA;border:1px solid #E9EDF4;border-radius:12px;overflow:hidden;}
.pred-photo img {width:100%;height:100%;object-fit:contain;display:block;}
.pred-photo span {font-size:11px;line-height:1.4;text-align:center;color:#63738A;padding:10px;}
.pred-kicker {font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.10em;color:#566982;}
.pred-name {font-size:16px;font-weight:700;line-height:1.35;margin:5px 0;overflow-wrap:anywhere;}
.pred-code {font-size:11px;color:#63738A;overflow-wrap:anywhere;}
.pred-meta {font-size:12px;color:#63738A;margin-top:7px;line-height:1.45;overflow-wrap:anywhere;}
.pred-price {font-size:14px;font-weight:650;color:#233D63;margin-top:6px;}
.pred-status {display:inline-flex;align-items:center;gap:6px;font-size:11px;line-height:1.4;font-weight:650;padding:5px 9px;border-radius:6px;margin-top:9px;}
.pred-status.good {background:#e7f3eb;color:#236345;}.pred-status.bad {background:#fcece9;color:#a33732;}.pred-status.neutral {background:#EDF1F7;color:#586982;}.pred-status.warn {background:#fff2df;color:#895a20;}
.pred-body {padding:0 18px 17px;flex:1;}
.pred-hero {display:grid;grid-template-columns:1fr 1fr;border-top:1px solid #E2E8F0;padding:16px 0 12px;gap:14px;}
.pred-hero > div + div {border-left:1px solid #E2E8F0;padding-left:16px;}
.pred-label {font-size:11px;color:#52637C;font-weight:600;line-height:1.4;}
.pred-value {font-size:clamp(23px,2.15vw,33px);font-weight:750;line-height:1.2;letter-spacing:-.055em;margin:5px 0;color:#235A78;font-variant-numeric:tabular-nums;}
.pred-value.actual {color:#21344F;}.pred-detail {font-size:12px;color:#60718A;line-height:1.4;}
.pred-bar-row {margin:10px 0;}.pred-bar-top {display:flex;justify-content:space-between;align-items:center;font-size:11px;color:#586982;gap:8px;margin-bottom:5px;}.pred-bar-top b {font-size:12px;color:#17342e;font-variant-numeric:tabular-nums;}
.pred-track {height:9px;border-radius:20px;background:#E9EDF4;overflow:hidden;}.pred-fill {height:100%;border-radius:20px;}.pred-fill.expected {background:#296B84;}.pred-fill.actual {background:#8B9EB9;}
.pred-strip {display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;background:#F5F7FA;border:1px solid #E9EDF4;border-radius:10px;padding:12px;margin-top:16px;}
.pred-small-value {font-weight:700;font-size:19px;line-height:1.3;margin-top:4px;font-variant-numeric:tabular-nums;overflow-wrap:anywhere;}.pred-small-value.good {color:#236345;}.pred-small-value.bad {color:#ad3831;}.pred-small-value.warn {color:#895a20;}
.pred-note {font-size:11px;color:#63738A;line-height:1.5;margin:11px 0 0;overflow-wrap:anywhere;}
@media(max-width:1050px){.pred-grid{grid-template-columns:1fr;}.pred-head{grid-template-columns:140px minmax(0,1fr);}}
@media(max-width:520px){.pred-head{grid-template-columns:86px minmax(0,1fr);gap:10px;padding:14px;}.pred-photo{width:86px;height:110px;}.pred-body{padding:0 14px 14px;}.pred-strip{gap:6px;padding:9px;}.pred-small-value{font-size:16px;}.pred-hero>div+div{padding-left:10px;}}
</style>"""


def predictive_card_html(v, is_future, supply, exp, act, gap, photo_src=None, scenario=False, photo_note=""):
    """Render existing values only. Missing values remain blank (em dash)."""
    def esc(x): return escape(str(x), quote=True) if pd.notna(x) else '—'
    def num(x): return esc(fmt(x))
    def pct(x): return esc(fmt(x,'pct'))
    def stat(label,value,cls=''):
        return f'<div><div class="pred-label">{esc(label)}</div><div class="pred-small-value {cls}">{value}</div></div>'
    def bar(label,x,cls):
        if pd.isna(x): return f'<div class="pred-bar-row"><div class="pred-bar-top"><span>{esc(label)}</span><b>—</b></div><div class="pred-track"></div></div>'
        if not np.isfinite(x) or not 0<=x<=1:
            return f'<div class="pred-bar-row"><div class="pred-bar-top"><span>{esc(label)} · review ratio</span><b>{pct(x)}</b></div></div>'
        return f'<div class="pred-bar-row"><div class="pred-bar-top"><span>{esc(label)}</span><b>{pct(x)}</b></div><div class="pred-track"><div class="pred-fill {cls}" style="width:{float(x)*100:.4f}%"></div></div></div>'
    design=str(v.design_id); name,sep,code=design.partition(' | ')
    pred=v.predicted_net_units; expected=v[exp]; stock=v[supply]; actual=v[act]
    if pd.isna(pred): status,cl='No forecast available','neutral'
    elif pd.isna(expected): status,cl='Stock base unavailable','warn'
    elif not 0<=expected<=1 or (not is_future and pd.notna(actual) and not 0<=actual<=1): status,cl='Review stock / sales','warn'
    elif is_future: status,cl=('Conditional stock scenario' if scenario else 'Experimental forecast'),'warn'
    elif pd.isna(v[gap]): status,cl='No comparable actual ratio','neutral'
    elif v[gap]>5: status,cl='Above expectation','good'
    elif v[gap]<-5: status,cl='Below expectation','bad'
    else: status,cl='On expectation','neutral'
    photo=f'<img src="{esc(photo_src)}" alt="{esc(name)}" loading="lazy">' if photo_src else '<span>Product photo<br>not mapped</span>'
    price=esc(fmt(v.price,'money')) if pd.notna(v.price) else 'Price not available'
    head=f'<div class="pred-head"><div class="pred-photo">{photo}</div><div><div class="pred-kicker">{esc(v.family)} · Design performance</div><div class="pred-name">{esc(name)}</div><div class="pred-code">{esc(code) if sep else ""}</div><div class="pred-meta">{esc(display_category(v.level_4))}</div><div class="pred-price">{price}</div><div class="pred-status {cl}">{esc(status)}</div></div></div>'
    if photo_note and photo_src:
        head=head[:-12]+f'<div class="pred-meta">{esc(photo_note)}</div>'+head[-12:]
    if pd.notna(v.get('matched_colours',np.nan)) or pd.notna(v.get('matched_sizes',np.nan)):
        match=f'<div class="pred-meta">Matching variants: {esc(v.get("matched_colours"))} · Size: {esc(v.get("matched_sizes"))}<br>Metrics cover the entire design.</div>'
        head=head[:-12]+match+head[-12:]
    if is_future:
        rem=stock-pred if pd.notna(stock) and pd.notna(pred) else np.nan
        remaining=max(0,rem) if pd.notna(rem) else np.nan
        short=max(0,-rem) if pd.notna(rem) else np.nan
        hero=f'<div class="pred-hero"><div><div class="pred-label">Predicted sell-through · {"scenario" if scenario else "verified supply"}</div><div class="pred-value">{pct(expected)}</div><div class="pred-detail">Experimental model</div></div><div><div class="pred-label">Predicted sales</div><div class="pred-value actual">{num(pred)}</div><div class="pred-detail">Recorded stock: {num(v.on_hand)}</div></div></div>'
        strip=stat('Supply base',num(stock))+stat('Conditional remaining',num(remaining))+stat('Potential stock shortfall',num(short),'bad' if pd.notna(short) and short>0 else '')
        bars=bar('Predicted',expected,'expected')
        note='Unverified recorded stock; assumes no receipts or transfers.' if scenario else ('Experimental forecast · using verified supply.' if pd.notna(stock) and stock>0 else 'Experimental forecast; verified supply required for sell-through.')
        if pd.isna(pred): note+=' Outside forecast roster.'
    else:
        g=v[gap]; short=pred-v.sold if pd.notna(pred) and pd.notna(v.sold) else np.nan
        hero=f'<div class="pred-hero"><div><div class="pred-label">Expected sell-through</div><div class="pred-value">{pct(expected)}</div><div class="pred-detail">{num(pred)} expected units</div></div><div><div class="pred-label">Actual sell-through</div><div class="pred-value actual">{pct(actual)}</div><div class="pred-detail">{num(v.sold)} recorded units</div></div></div>'
        gap_txt=f'{g:+.2f} pp' if pd.notna(g) else '—'
        gap_cl='good' if pd.notna(g) and g>5 else 'bad' if pd.notna(g) and g<-5 else ''
        strip=stat('Supply base',num(stock))+stat('Performance gap',gap_txt,gap_cl)+stat('Sales shortfall' if pd.isna(short) or short>=0 else 'Sales above expected',num(abs(short)) if pd.notna(short) else '—','bad' if pd.notna(short) and short>0 else 'good' if pd.notna(short) and short<0 else '')
        bars=bar('Expected',expected,'expected')+bar('Actual',actual,'actual')
        # Actual/expected methodology is stated once on the page; do not repeat
        # the same benchmark disclaimer on every actual-performance card.
        note=''
    foot=f'<p class="pred-note">{esc(note)}</p>' if note else ''
    return f'<article class="pred-card">{head}<div class="pred-body">{hero}{bars}<div class="pred-strip">{strip}</div>{foot}</div></article>'


# Item-wise workspace (Notebook 13 exports only; does not alter design forecasting).
def sw25_check_values(actual, expected, label):
    a=pd.to_numeric(actual,errors='raise').to_numpy(dtype=float)
    b=pd.to_numeric(expected,errors='raise').to_numpy(dtype=float)
    if not np.allclose(a,b,rtol=1e-7,atol=1e-8,equal_nan=True):
        raise ValueError('Saved calculation does not reconcile: '+label+'; verify the notebook export.')


def itemwise_load_export(folder, month):
    name='december_itemwise_sell_through.csv' if month=='2026-12' else 'november_itemwise_sell_through.csv'
    return perf_memo('archived_itemwise',(month,perf_files_stamp([folder/'manifest.json',folder/name])),lambda:_itemwise_load_export_uncached(folder,month))

def _itemwise_load_export_uncached(folder, month):
    import json
    meta=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    if meta.get('status')!='complete' or meta.get('run_id')!=folder.name or meta.get('forecast_level')!='item_id_across_stores' or meta.get('ratio_units')!='decimal':
        raise ValueError('Incompatible or incomplete Notebook 13 run.')
    future=month=='2026-12'
    name='december_itemwise_sell_through.csv' if future else 'november_itemwise_sell_through.csv'
    d=pd.read_csv(folder/name,dtype=str,keep_default_na=False)
    if len(d)!=meta['files'][name] or d.duplicated(['item_id','horizon']).any() or d.item_id.eq('').any() or set(d.horizon)!={'7','15','30','full'}:
        raise ValueError('Invalid row count or Item ID/horizon keys.')
    if not d.target_month.eq(month).all() or not d.as_of_date.eq('2026-11-30' if future else '2026-10-31').all():
        raise ValueError('Invalid forecast dates.')
    expected_end={h:f'{month}-{(31 if future else 30) if h=="full" else int(h):02d}' for h in ['7','15','30','full']}
    if not d.horizon_end.eq(d.horizon.map(expected_end)).all(): raise ValueError('Invalid horizon end dates.')
    common=['predicted_units','retail_price']
    if future:
        numeric=common+['opening_stock_proxy','scenario_supply_base','scenario_predicted_st','scenario_remaining_units','scenario_stock_shortfall_units']
        bools=['scenario_ratio_valid','scenario_prediction_exceeds_supply']
    else:
        numeric=common+['reporting_actual_units','reporting_onhand','reporting_supply_base','reporting_actual_st','reporting_expected_st','reporting_gap_pp','reporting_shortfall_units','legacy_flush_out','actual_net_units','signed_onhand','supply_base_proxy','dated_actual_st','dated_expected_st','dated_gap_pp','dated_shortfall_units']
        bools=['reporting_ratio_valid','dated_ratio_valid','forecast_available']
    for c in numeric:
        d[c]=pd.to_numeric(d[c].replace('',np.nan),errors='raise')
        if np.isinf(d[c].to_numpy(dtype=float)).any(): raise ValueError('Non-finite values: '+c)
    for c in bools:
        t=d[c].str.lower()
        if not t.isin(['true','false']).all(): raise ValueError('Invalid boolean: '+c)
        d[c]=t.eq('true')
    if d.predicted_units.dropna().lt(0).any(): raise ValueError('Negative forecasts.')
    # Check saved ratios from their numerator, denominator and validity flags before rendering.
    if future:
        den=d.scenario_supply_base.where(d.scenario_ratio_valid & d.scenario_supply_base.gt(0))
        sw25_check_values(d.scenario_predicted_st,d.predicted_units/den,'December item expected ST')
        sw25_check_values(d.scenario_remaining_units,(d.scenario_supply_base-d.predicted_units).clip(lower=0),'December projected stock')
        sw25_check_values(d.scenario_stock_shortfall_units,(d.predicted_units-d.scenario_supply_base).clip(lower=0),'December stock shortfall')
    else:
        for prefix,ac,sc,base in [('reporting','reporting_actual_units','reporting_onhand','reporting_supply_base'),('dated','actual_net_units','signed_onhand','supply_base_proxy')]:
            valid=d[prefix+'_ratio_valid']
            sw25_check_values(d[base],d[ac]+d[sc],prefix+' supply base')
            if (valid & ~(d[ac].ge(0)&d[sc].ge(0)&d[base].gt(0))).any(): raise ValueError('Invalid saved ratio flags: '+prefix)
            den=d[base].where(valid)
            sw25_check_values(d[prefix+'_actual_st'],d[ac]/den,prefix+' actual ST')
            sw25_check_values(d[prefix+'_expected_st'],d.predicted_units/den,prefix+' expected ST')
            sw25_check_values(d[prefix+'_gap_pp'],100*(d[prefix+'_actual_st']-d[prefix+'_expected_st']),prefix+' gap')
            sw25_check_values(d[prefix+'_shortfall_units'],(d.predicted_units-d[ac]).clip(lower=0),prefix+' shortfall')
    d['family']=resolved_family(d.level_4,d.product_name)
    return d,meta


def itemwise_view(d,mode):
    x=d.copy()
    if mode=='future':
        mapping={'stock':'opening_stock_proxy','supply':'scenario_supply_base','expected':'scenario_predicted_st','valid':'scenario_ratio_valid','remaining':'scenario_remaining_units','shortfall':'scenario_stock_shortfall_units'}
    elif mode=='reporting':
        mapping={'sold':'reporting_actual_units','stock':'reporting_onhand','supply':'reporting_supply_base','actual':'reporting_actual_st','expected':'reporting_expected_st','gap':'reporting_gap_pp','shortfall':'reporting_shortfall_units','valid':'reporting_ratio_valid'}
    else:
        mapping={'sold':'actual_net_units','stock':'signed_onhand','supply':'supply_base_proxy','actual':'dated_actual_st','expected':'dated_expected_st','gap':'dated_gap_pp','shortfall':'dated_shortfall_units','valid':'dated_ratio_valid'}
    for k,v in mapping.items(): x[k]=x[v]
    for c in ['sold','actual','gap','remaining']:
        if c not in x: x[c]=np.nan
    x['status']='No comparable ratio'
    if mode=='future':
        x['status']=np.where(x.valid,'Forecast available','Inventory unavailable / invalid')
        x.loc[x.scenario_prediction_exceeds_supply,'status']='Forecast exceeds supply'
    else:
        good=x.actual.notna()&x.expected.notna()
        x.loc[good,'status']='On expectation'
        x.loc[good&x.gap.gt(5),'status']='Above expectation'
        x.loc[good&x.gap.lt(-5),'status']='Below expectation'
        x.loc[x.valid&x.sold.eq(0),'status']='No recorded sales'
        x.loc[x.predicted_units.isna(),'status']='Forecast unavailable'
    return x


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


def itemwise_photo_catalogue(path):
    from types import SimpleNamespace
    return perf_memo('itemwise_photo_catalogue',perf_file_stamp(path),lambda: {k:SimpleNamespace(**v._asdict()) for k,v in _itemwise_photo_catalogue_uncached(path).items()})

def _itemwise_photo_catalogue_uncached(path):
    d=pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    required={'item_id','source_item_id','design','colour','name','image_url'}
    if not required.issubset(d) or d.item_id.duplicated().any(): raise ValueError('Invalid item-wise image catalogue')
    d=d.loc[d.image_url.map(valid_image_url)&d.item_id.ne('')&d.source_item_id.ne('')]
    return {r.item_id:r for r in d.itertuples(index=False)}



def load_demand_photo_catalogue(root, loader=None):
    """Load existing verified catalogue mappings without requiring a live DB.
    The dedicated item catalogue takes precedence; the campaign catalogue fills
    omissions. A missing or malformed file must not disable the other source.
    No forecast, stock, or sales data is modified.
    """
    root=Path(root)
    loader=loader or itemwise_photo_catalogue
    paths=(root/'data'/'campaign_seasonality'/'inputs'/'campaign_photo_catalogue.csv',
           root/'data'/'images'/'itemwise_image_catalogue.csv')
    candidates={}
    for path in paths:
        if not path.is_file():continue
        try:
            for item,rec in loader(path).items():
                if valid_image_url(rec.image_url):
                    candidates.setdefault(item,[]).insert(0,rec)
        except (OSError,ValueError,KeyError):continue
    return candidates

def itemwise_dashboard_charts(st,d,future):
    palette={'Fast movers':'#235A78','Steady movers':'#80B1B5','Slow movers':'#C58B54','Inactive':'#D4DCE8','Needs review':'#A45149'}
    a,b=st.columns(2)
    with a:
        st.markdown('**Expected movement mix**' if future else '**Actual movement mix**')
        counts=d.mover.value_counts().reindex(list(palette)).dropna(); counts=counts[counts.gt(0)]
        fig=go.Figure(go.Pie(labels=counts.index,values=counts.values,hole=.65,sort=False,textinfo='percent',marker=dict(colors=[palette[k] for k in counts.index]),hovertemplate='%{label}<br>%{value:,} SKUs (%{percent})<extra></extra>'))
        fig.add_annotation(text=f'<b>{len(d):,}</b><br>SKUs',x=.5,y=.5,showarrow=False,font_size=17)
        style(fig,340); fig.update_layout(legend=dict(orientation='h',y=-.10),margin=dict(l=10,r=10,t=10,b=65))
        st.plotly_chart(fig,width="stretch",key='iw17_mover_mix',config={'displayModeBar':False})
    with b:
        st.markdown('**Prediction availability**')
        labels=['Forecast + valid ratio','Forecast, ratio unavailable','No forecast']
        mask=d.predicted_units.notna(); n=[int((mask&d.expected.notna()).sum()),int((mask&d.expected.isna()).sum()),int((~mask).sum())]
        fig=go.Figure(go.Pie(labels=labels,values=n,hole=.65,sort=False,textinfo='percent',marker=dict(colors=['#296B84','#C58B54','#A3AFC2']),hovertemplate='%{label}<br>%{value:,} SKUs (%{percent})<extra></extra>'))
        fig.add_annotation(text=f'<b>{n[0]:,}</b><br>Comparable',x=.5,y=.5,showarrow=False,font_size=16)
        style(fig,340); fig.update_layout(legend=dict(orientation='h',y=-.10),margin=dict(l=10,r=10,t=10,b=65))
        st.plotly_chart(fig,width="stretch",key='iw17_coverage_mix',config={'displayModeBar':False})
    if not future:
        st.markdown('**Recorded vs. expected sales by product category**')
        paired=d.loc[d.sold.notna()&d.predicted_units.notna()]
        if len(paired):
            g=paired.groupby('family',dropna=False)[['sold','predicted_units']].sum()
            fig=go.Figure([go.Bar(name='Recorded units',x=g.index,y=g.sold,marker_color='#8B9EB9'),go.Bar(name='Expected units',x=g.index,y=g.predicted_units,marker_color='#296B84')]); style(fig,280); fig.update_layout(barmode='group',yaxis_title='Net units / forecast units')
            st.plotly_chart(fig,width="stretch",key='iw17_category_sales',config={'displayModeBar':False})
            st.caption(f'Comparable sales only: {len(paired):,} SKUs with both actuals and predictions. Products without forecasts are excluded from this chart, not counted as zero.')
    else:
        st.markdown('**Expected sales by product category**')
        g=d.groupby('family').predicted_units.sum(min_count=1).dropna()
        fig=go.Figure(go.Bar(x=g.index,y=g.values,marker_color='#296B84')); style(fig,280); fig.update_layout(yaxis_title='Expected units')
        st.plotly_chart(fig,width="stretch",key='iw17_category_sales',config={'displayModeBar':False})
    st.caption('Movement compares sales units within each product family for this period, not sell-through. Fast: upper sales quartile; slow: lower sales quartile with valid stock remaining, or zero net sales with valid stock. Ties stay together. December movement is forecast-based, under the no-net-receipts scenario. Rules are provisional.')


def itemwise_card_html(v, future, photo_src=None, photo_note=''):
    def safe(x): return escape(str(x),quote=True) if pd.notna(x) and str(x)!='' else '—'
    def num(x): return safe(fmt(x))
    def pct(x): return safe(fmt(x,'pct'))
    def stat(label,value,small=False,cls=''):
        return f'<div class="iw-stat"><div class="iw-label">{safe(label)}</div><div class="{"iw-small" if small else "iw-big"} {cls}">{value}</div></div>'
    def bar(label,x,colour):
        width=0 if pd.isna(x) else min(100,max(0,float(x)*100))
        return f'<div class="iw-barlabel"><span>{safe(label)}</span><span>{pct(x)}</span></div><div class="iw-track"><div style="width:{width:.5f}%;background:{colour};height:100%;border-radius:12px"></div></div>'
    photo=f'<img src="{safe(photo_src)}" alt="Product photograph" loading="lazy">' if photo_src else '<span>Product photo<br>not mapped</span>'
    status=v.status; mover=getattr(v,'mover',''); mover=('Predicted '+mover.lower()) if future and mover in ('Fast movers','Steady movers','Slow movers') else mover; cls='iw-red' if status in ('Below expectation','Forecast exceeds supply') else 'iw-green' if status=='Above expectation' else ''
    variant=safe(v.invent_color)
    gender=getattr(v,'gender','')
    if gender: variant=safe(gender)+' · '+variant
    if pd.notna(v.invent_size) and str(v.invent_size).strip().lower() not in ('none','nan',''): variant+=' · Size '+safe(v.invent_size)
    head=f'<div class="iw-head"><div class="iw-photo">{photo}</div><div class="iw-info"><div class="iw-name">{safe(v.product_name)}</div><div class="iw-muted">Design: {safe(v.product_search_name)}</div><b>Item ID: {safe(v.item_id)}</b><div class="iw-muted">{variant}</div><b>{safe(fmt(v.retail_price,"money"))}</b><div class="iw-status {cls}">{safe(status)}</div><div class="iw-muted iw-note">{safe(mover) if mover else ""}</div><div class="iw-muted iw-note">{safe(photo_note) if photo_note else ""}</div></div></div>'
    if future:
        stats=stat('Opening stock (proxy)',num(v.stock),True)+stat('Supply base (scenario)',num(v.supply),True)+stat('Predicted units',num(v.predicted_units),True)
        ratios=stat('Predicted sell-through',pct(v.expected),cls='iw-green')+stat('Projected remaining stock',num(v.remaining))
        bars=bar('Predicted',v.expected,'#296B84')
        bottom=stat('Projected stock shortfall',num(v.shortfall),True)+stat('Forecast origin','30 Nov 2026',True)
        note='Assumes no additional net stock. Opening stock timing unconfirmed.'
        if pd.notna(v.predicted_units) and 0<v.predicted_units<1: note+=' Expected sales are less than one unit.'
    else:
        stats=stat('Recorded units',num(v.sold),True)+stat('On hand',num(v.stock),True)+stat('Supply base',num(v.supply),True)
        ratios=f'<div>{stat("Expected sell-through",pct(v.expected),cls="iw-green")}<div class="iw-muted">{("Less than 1 expected unit" if pd.notna(v.predicted_units) and 0<v.predicted_units<1 else num(v.predicted_units)+" expected units")}</div></div><div>{stat("Actual sell-through / Flush-out",pct(v.actual))}<div class="iw-muted">{num(v.sold)} recorded units</div></div>'
        bars=bar('Expected',v.expected,'#296B84')+bar('Actual',v.actual,'#8B9EB9')
        gp='—' if pd.isna(v.gap) else f'{v.gap:+.2f} pp'
        bottom=stat('Performance gap',gp,True,'iw-red' if pd.notna(v.gap) and v.gap<0 else '')+stat('Sales shortfall',num(v.shortfall)+' units' if pd.notna(v.shortfall) else '—',True)
        note='Expected and actual use the same stock base.'
        if pd.isna(v.predicted_units): note='This SKU is outside the saved forecast cohort. Actual sales are still shown.'
        elif v.stock==0 and v.sold==0: note='No stock or sales; sell-through is undefined.'
        if pd.notna(v.predicted_units) and 0<v.predicted_units<1: note+=' Expected sales are less than one unit.'
        if not v.valid: note+=' Sell-through unavailable: check sales and stock data.'
    if not future and pd.notna(v.actual) and np.isclose(v.actual,1) and v.stock==0 and v.sold>0:
        note+=' 100% = '+fmt(v.sold)+' net units sold with zero recorded stock; not necessarily high demand.'
    if pd.notna(v.supply) and 0<v.supply<10: note+=' Low stock base: interpret percentages carefully.'
    return f'<div class="iw-card">{head}<hr><div class="iw-three">{stats}</div><div class="iw-two iw-ratios">{ratios}</div>{bars}<hr><div class="iw-two">{bottom}</div><div class="iw-foot">{note}</div></div>'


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


def workspace_gender_label(value):
    """Recognize whole gender words, including source aliases such as FA-Ladies."""
    import re
    if pd.isna(value):return None
    text=str(value).strip().casefold()
    if re.search(r"\bunisex\b",text):return 'Unisex'
    ladies=bool(re.search(r"\b(?:ladies|lady|women|woman|female|girls?)\b",text))
    gents=bool(re.search(r"\b(?:gents|gent|men|man|male|boys?)\b",text))
    return 'Ladies' if ladies and not gents else 'Gents' if gents and not ladies else None


def workspace_gender_mapping(root):
    """Read authoritative product-master gender by Item ID; preserve conflicts as review."""
    root=Path(root)
    dedicated=root/'data'/'metadata'/'itemwise_gender_catalogue.csv'
    master=root/'data'/'campaign_seasonality'/'inputs'/'product_master.csv'
    def build():
        mapping={}
        try:
            mapping.update(load_gender_catalogue(dedicated))
        except (OSError,ValueError,KeyError):pass
        if master.is_file():
            try:
                data=pd.read_csv(master,dtype=str,keep_default_na=False,encoding='utf-8-sig')
                if 'ITEMID' in data and ('Gender Segment' in data or 'Sub-Category' in data):
                    for item,g in data.groupby('ITEMID',sort=False):
                        if not str(item).strip():continue
                        known=set()
                        for col in ['Gender Segment','Sub-Category']:
                            if col in g:
                                known.update(v for v in g[col].map(workspace_gender_label) if v is not None)
                        if known:
                            mapping[str(item).strip()]=next(iter(known)) if len(known)==1 else 'Other / review'
            except (OSError,ValueError,KeyError):pass
        return mapping
    return perf_memo('workspace_gender_mapping_v94',perf_files_stamp([dedicated,master]),build)


def resolve_workspace_gender(frame,mapping):
    """Filter at the original sales/stock grain using Item ID gender.
    Explicit product names protect against mislabeled sales categories if a
    master record is unavailable. Conflicting verified attributes are reviewed,
    not assigned to Ladies/Gents by a potentially stale source label.
    """
    x=frame.copy()
    known=x.item_id.astype(str).str.strip().map(mapping)
    name=x.product_name.map(workspace_gender_label)
    detail=x.level_4.map(workspace_gender_label)
    source=x.level_2.map(workspace_gender_label)
    chosen=known.fillna(name).fillna(detail).fillna(source).fillna('Other / review')
    # A master/name contradiction merits review unless the name is ambiguous.
    master_conflict=known.notna() & known.ne('Other / review') & name.notna() & known.ne(name)
    fallback_conflict=known.isna() & name.notna() & detail.notna() & name.ne(detail)
    chosen=chosen.mask(master_conflict | fallback_conflict,'Other / review')
    # A single Item ID cannot belong to two genders because different stores
    # have inconsistent metadata. Keep every row for review without changing data.
    inconsistent=chosen.groupby(x.item_id.astype(str).str.strip()).transform('nunique').gt(1)
    x['workspace_gender']=chosen.mask(inconsistent,'Other / review')
    return x


def design_options(d):
    """Exact design code, not a substring match; keep the full SKU count."""
    options={}
    for code,g in d.loc[d.design_key.ne('')].groupby('design_key',sort=True):
        names=sorted({str(n).strip() for n in g.product_name.dropna() if str(n).strip()})
        label=names[0] if len(names)==1 else ('Multiple product names' if names else 'Product name unavailable')
        options[str(code)]=f'{code} · {label} ({g.item_id.nunique()} items)'
    return options


def product_scope(st,q,prefix):
    """Cascading gender, family and exact design selection."""
    a,b=st.columns(2)
    with a:
        genders=['All','Ladies','Gents']
        if q.gender.eq('Unisex').any(): genders.append('Unisex')
        if q.gender.eq('Other / review').any(): genders.append('Other / review')
        gkey=prefix+'gender'
        if st.session_state.get(gkey,'All') not in genders: st.session_state[gkey]='All'
        gender=st.radio('Gender',genders,horizontal=True,key=gkey)
    with b:
        family_choice=st.radio('Products',['All','Shoes','Bags'],horizontal=True,key=prefix+'family')
    d=q.copy() if gender=='All' else q.loc[q.gender.eq(gender)].copy()
    if family_choice!='All': d=d.loc[d.family.eq(family_choice)].copy()
    labels=design_options(d)
    key=prefix+'design'
    if st.session_state.get(key) not in [None,*labels]: st.session_state[key]=None
    selected=st.selectbox('Design',[None,*labels],format_func=lambda v:'All designs' if v is None else labels[v],key=key)
    if selected is not None: d=d.loc[d.design_key.eq(selected)].copy()
    return d,selected


def iw25_order(d, future, view, order, orders):
    """Business default: on expectation first, then above, below, exceptions. Never round before classification."""
    x=d.copy()
    if order!='Recommended':
        col,asc=orders[order]
        return x.sort_values([col,'item_id'],ascending=[asc,True],na_position='last')
    if future:
        return x.sort_values(['stock' if view=='Slow movers' else 'predicted_units','item_id'],ascending=[False,True],na_position='last')
    priority={'On expectation':0,'Above expectation':1,'Below expectation':2,'No recorded sales':3,'Zero net sales':3,'Forecast unavailable':4,'No comparable ratio':5,'No stock or sales':6}
    x['_priority']=x.status.map(priority).fillna(7)
    x['_small_base']=~x.supply.ge(10)
    x['_abs_gap']=x.gap.abs()
    return x.sort_values(['_priority','_small_base','stock' if view=='Slow movers' else 'sold','_abs_gap','item_id'],ascending=[True,True,False,True,True],na_position='last').drop(columns=['_priority','_small_base','_abs_gap'])


def iw25_stock_audit(d):
    valid=d.valid & d.actual.notna() & d.stock.notna() & d.sold.notna()
    soldout=valid & d.stock.eq(0) & d.sold.gt(0) & np.isclose(d.actual.fillna(-1),1)
    return dict(items=len(d),valid=int(valid.sum()),positive=int((valid&d.sold.gt(0)).sum()),soldout=int(soldout.sum()),small=int((soldout & d.supply.lt(10)).sum()),one_two=int((soldout & d.sold.le(2)).sum()),soldout_units=sw22_sum(d.loc[soldout,'sold']))


# V64: session-local memoization. Never cache exceptions or change forecast formulas.
def perf_file_stamp(path):
    p=Path(path)
    try:
        v=p.stat(); return (str(p),v.st_size,v.st_mtime_ns,v.st_ctime_ns)
    except OSError: return (str(p),None)

def perf_files_stamp(paths):
    return tuple(perf_file_stamp(p) for p in paths)

def perf_frame_stamp(d):
    import hashlib, pickle
    return hashlib.sha256(pickle.dumps(d,protocol=5)).hexdigest()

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



DEC61_ITEM_CARD_CSS = '<style>\n    .iw-card{border:1px solid #D9E1ED;border-radius:15px;background:white;padding:20px;margin:0 0 16px;color:#1C2D46;min-height:475px;box-shadow:0 2px 5px #1C2D4609}.iw-card hr{border:0;border-top:1px solid #E2E8F0;margin:18px 0}.iw-head{display:flex;gap:15px;min-height:133px;align-items:flex-start}.iw-photo{width:112px;height:140px;flex-shrink:0;border-radius:12px;background:#F4F5F8;display:flex;align-items:center;justify-content:center;overflow:hidden;text-align:center;font-size:11px;color:#63738A}.iw-photo img{width:100%;height:100%;object-fit:contain}.iw-name{font-weight:700;font-size:17px;margin-bottom:4px;line-height:1.3}.iw-info{min-width:0;overflow-wrap:anywhere;line-height:1.5}.iw-muted,.iw-label{font-size:13px;color:#52637C}.iw-status{font-size:11px;font-weight:600;display:inline-block;padding:3px 7px;background:#EDF1F7;border-radius:5px;margin-top:4px}.iw-note{font-size:11px}.iw-three,.iw-two{display:grid;gap:12px;grid-template-columns:repeat(3,minmax(0,1fr))}.iw-two{grid-template-columns:repeat(2,minmax(0,1fr))}.iw-ratios{margin-top:17px;margin-bottom:18px}.iw-big{font-size:28px;font-weight:650;margin:5px 0}.iw-small{font-size:21px;font-weight:650;margin:5px 0}.iw-red{color:#a23b32}.iw-green{color:#296B84}.iw-barlabel{display:flex;justify-content:space-between;font-size:13px;margin:12px 0 4px}.iw-track{height:13px;background:#E9EDF4;border-radius:12px;overflow:hidden}.iw-foot{font-size:12px;color:#62718A;margin-top:12px}@media(max-width:650px){.iw-card{padding:12px}.iw-photo{width:78px;height:98px}.iw-big{font-size:22px}.iw-small{font-size:17px}}\n    </style>'
DEC61_CARD_CSS = """<style>
.dec61-extra{border-top:1px solid #E2E8F0;margin-top:14px;padding-top:12px;color:#233D63;}
.dec61-extra-title{font-weight:700;font-size:13px;margin:8px 0;color:#233D63;}
.dec61-figures{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;padding:10px;background:#F5F7FA;border-radius:10px;}
.dec61-figures b{display:block;font-size:19px;overflow-wrap:anywhere;}.dec61-figures small{display:block;color:#52637C;font-size:11px;}
.dec61-caption{font-size:11px;color:#63738A;margin:8px 0;line-height:1.5;}
</style>"""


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


def dec81_values(x):
    sold=x.actual_units.sum(min_count=1)
    stock=x.onhand.sum(min_count=1)
    den=dec81_base(sold,stock)
    return sold/den,x.predicted_units.sum(min_count=1)/den,den


def dec61_card_html(r, info, by_design, photo=None, photo_note=''):
    """Use pooled December totals in the existing card layout."""
    from types import SimpleNamespace
    a=r['Actual ST']; e=r['Expected ST (known)']; gap=r['Gap (pp)']
    sold=info['matched_sold']; expected=info['matched_expected']; supply=info['matched_supply']; stock=info['matched_stock']
    paired=pd.notna(a) and pd.notna(e)
    status=('No comparable ratio' if not paired else 'Review stock / sales' if not (0<=a<=1 and 0<=e<=1) else 'Above expectation' if gap>5 else 'Below expectation' if gap<-5 else 'On expectation')
    v=dict(info['representative']); v.update(sold=sold,stock=stock,supply=supply,expected=e,actual=a,gap=gap,predicted_units=expected,shortfall=max(0,expected-sold) if paired else np.nan,valid=paired,status=status,mover='')
    if by_design:
        v.update(design_id=(v['product_name'] or 'Product')+' | '+str(r['Design']),family=r['Category'],price=v['retail_price'],predicted_net_units=expected,on_hand=stock)
        html=predictive_card_html(pd.Series(v),False,'supply','expected','actual','gap',photo,False,photo_note)
        html=html.replace('Expected sell-through</div>','Expected ST · known</div>').replace('Actual sell-through / Flush-out</div>','Actual ST</div>').replace('Actual sell-through</div>','Actual ST</div>')
        close='</div></article>'
    else:
        html=itemwise_card_html(SimpleNamespace(**v),False,photo,photo_note)
        html=html.replace('Expected sell-through</div>','Expected ST · known</div>').replace('Actual sell-through / Flush-out</div>','Actual ST</div>').replace('Actual sell-through</div>','Actual ST</div>')
        i=html.index('<div class="iw-foot">'); j=html.index('</div>',i)+6; html=html[:i]+html[j:]
        close='</div>'
    def cells(values):
        return '<div class="dec61-figures">'+''.join('<div><small>'+escape(label)+'</small><b>'+escape(fmt(value,kind))+'</b></div>' for label,value,kind in values)+'</div>'
    extra='<div class="dec61-extra"><div class="dec61-extra-title">1–15 December · all recorded pairs</div>'
    extra+=cells([('Net units sold',r['Sold 1–15 Dec'],'num'),('Original expected · known',r['Expected 1–15 Dec (allocated)'],'num'),('15 Dec on hand · known net',r['On hand (known net)'],'num')])
    extra+=f'<p class="dec61-caption">Actual and expected ST share one supply base · {int(r["Pairs with forecast"]):,}/{int(r["Recorded pairs"]):,} recorded pairs with forecasts.</p>'
    extra+='<div class="dec61-extra-title">16–31 December · updated forecast</div>'
    extra+=cells([('Remaining forecast · known',r['Forecast 16–31 Dec (known)'],'num'),('Remaining ST · matched positive stock',r['Remaining ST (matched positive stock)'],'pct'),('Projected December · known forecast',r['Projected December (known forecast)'],'num')])
    extra+=f'<p class="dec61-caption">{int(r["Future forecast pairs"]):,}/{int(r["Recorded pairs"]):,} pairs with future forecasts. No-net-receipts scenario; ratios above 100% indicate potential shortage.</p></div>'
    assert html.endswith(close)
    return html[:-len(close)]+extra+close


def dec62_status(r):
    a,e,g=r['Actual ST'],r['Expected ST (known)'],r['Gap (pp)']
    if pd.isna(a) or pd.isna(e) or pd.isna(g):return 'Data review'
    if not (0<=a<=1 and 0<=e<=1):return 'Data review'
    return 'Above expectation' if g>5 else 'Below expectation' if g<-5 else 'On expectation'


def dec62_card(r,info,by_design,mode,photo=None,note=''):
    if mode=='Actual vs Expected':
        html=dec61_card_html(r,info,by_design,photo,note)
        # Retain the existing November-style comparison and its matching quantities.
        start=html.index('<div class="dec61-extra">')
        close='</div></article>' if by_design else '</div>'
        extra=f'<div class="dec61-extra"><p class="dec61-caption">{int(r["Pairs with forecast"]):,}/{int(r["Recorded pairs"]):,} pairs with forecasts · Total net sales: {escape(fmt(r["Sold 1–15 Dec"]))}</p></div>'
        return html[:start]+extra+close
    v=info['representative']
    def txt(x):return escape(str(x),quote=True) if pd.notna(x) else '—'
    pic=f'<img src="{txt(photo)}" alt="Product photograph" loading="lazy">' if photo else '<span>Product photo not mapped</span>'
    identity=txt(r['Design']) if by_design else 'Item '+txt(r['Item ID'])+' · '+txt(r['Design'])+' · '+txt(r['Colour'])+' · '+txt(r['Size'])
    ratio=r['Remaining ST (matched positive stock)']
    partial=r['Future forecast pairs']<r['Recorded pairs']
    value=txt(fmt(ratio,'pct'))
    status='Forecast unavailable' if pd.isna(ratio) else 'Partial forecast' if partial else ''
    badge=f'<div class="iw-status">{status}</div>' if status else ''
    detail=('No usable matched stock and forecast.' if pd.isna(ratio) else 'Based on matched positive stock.'+( ' Forecast data is incomplete.' if partial else ''))
    return f'<div class="iw-card" style="min-height:0"><div class="iw-head"><div class="iw-photo">{pic}</div><div class="iw-info"><div class="iw-name">{txt(v["product_name"])}</div><div class="iw-muted">{identity}</div>{badge}<div class="iw-muted">{txt(note)}</div></div></div><hr><div class="dec63-hero"><div class="iw-label">Expected sell-through</div><div class="dec63-value">{value}</div><div class="iw-muted">16–31 December 2026</div></div><p class="dec61-caption">{txt(detail)}</p></div>'


def dec62_detail(st,d,r,by_design,tag):
    g=(d.loc[d.family.eq(r['Category']) & d.design_key.eq(r['Design'])] if by_design else d.loc[d.item_id.eq(r['Item ID'])]).copy()
    if g.empty:
        st.info('No store or item records match this product in the current selection. Return to the catalogue and adjust the filters.')
        return
    # sw22_load enriches report rows with 'store', not 'store_name'.
    # Resolve the display label locally; keep location_id as the store identity.
    label=g.location_id.astype('string')
    for col in ('store_name','store'):
        if col in g.columns:
            candidate=g[col].astype('string').str.strip().replace('',pd.NA)
            label=candidate.fillna(label)
    g['_detail_store']=label
    def summaries(keys):
        rows=[]
        for k,x in g.groupby(keys,sort=False,dropna=False):
            if not isinstance(k,tuple):k=(k,)
            p=x.predicted_units.notna()
            a,e,den=dec81_values(x)
            rows.append(dict(zip(keys,k))|{'Actual units':sw22_sum(x.actual_units),'Expected units (known)':sw22_sum(x.predicted_units),'On hand (known net)':sw22_sum(x.onhand),'Actual ST':a,'Expected ST (known)':e,'Gap (pp)':(a-e)*100,'Remaining forecast (known)':sw22_sum(x.remaining_predicted_units),'Pairs with forecast':int(p.sum()),'Recorded pairs':len(x)})
        return pd.DataFrame(rows)
    st.subheader('Product details · '+str(r['Design'])+('' if by_design else ' · '+str(r['Item ID'])))
    cfg={k:st.column_config.NumberColumn(format='percent') for k in ['Actual ST','Expected ST (known)']}
    c=st.columns(3)
    for col,label,value in zip(c,['Actual sales · 1–15','Expected sales · 1–15 (known)','Forecast · 16–31 (known)'],[r['Sold 1–15 Dec'],r['Expected 1–15 Dec (allocated)'],r['Forecast 16–31 Dec (known)']]):col.metric(label,fmt(value))
    st.markdown('**Cross-store performance**')
    stores=summaries(['location_id','_detail_store']).rename(columns={'location_id':'Store ID','_detail_store':'Store'}).sort_values('Actual units',ascending=False)
    ideas_table88(st,stores,hide_index=True,width="stretch",column_config=cfg,height=360)
    if by_design:
        st.markdown('**Item and variant performance**')
        items=summaries(['item_id','invent_color','invent_size']).rename(columns={'item_id':'Item ID','invent_color':'Colour','invent_size':'Size'}).sort_values('Actual units',ascending=False)
        ideas_table88(st,items,hide_index=True,width="stretch",column_config=cfg,height=360)
    st.caption('Actual ST uses all net sales divided by net sales plus 15 December on hand. Expected ST uses known forecast units over the same supply. Check forecast coverage before interpreting the gap.')
    if r['Category'] in ('Shoes','Bags') and globals().get('_DEC62_DEMAND_PAGE') is not None:
        if st.button('Open demand planning →',key=tag+'_demand_link',type='primary'):
            st.session_state['_dec62_demand_request']=(str(r['Category']),bool(by_design),str(r['Design'] if by_design else r['Item ID']))
            st.switch_page(_DEC62_DEMAND_PAGE)
    else:st.caption('Use Demand Forecasting for Shoes and Bags replenishment and IST planning.')


def dec61_gallery(st,root,t,card_info,tag,by_design,photo_sources,thumbnail,mode,d):
    import hashlib
    st.markdown('### '+('Design' if by_design else 'Item')+' catalogue')
    if t.empty:st.info('No products match this performance filter.');return
    detail_key=tag+'_selected_detail'
    selected=st.session_state.get(detail_key)
    if selected in t.index:
        if st.button('← Back to products',key=tag+'_back_detail',type='primary'):
            st.session_state.pop(detail_key,None);website_request_top(st.session_state);st.rerun()
        dec62_detail(st,d,t.loc[selected],by_design,tag);return
    options=['Highest recorded sales','Highest expected sales','Largest below-expectation gap'] if mode=='Actual vs Expected' else ['Highest remaining forecast','Highest recorded sales']
    c=st.columns([2,1]); order=c[0].selectbox('Show first',options,key=tag+'_card_sort_'+mode)
    per=c[1].selectbox('Cards per page',[6,12,24],index=0,key=tag+'_card_count')
    sort_col={'Highest recorded sales':'Sold 1–15 Dec','Highest expected sales':'Expected 1–15 Dec (allocated)','Largest below-expectation gap':'Gap (pp)','Highest remaining forecast':'Forecast 16–31 Dec (known)'}[order]
    ordered=t.sort_values(sort_col,ascending=order=='Largest below-expectation gap',na_position='last',kind='stable')
    n=max(1,(len(ordered)+per-1)//per); token=hashlib.sha1((str(ordered.index.tolist())+'|'+order+'|'+str(per)).encode()).hexdigest()[:12]
    key=tag+'_card_page_'+token; pg=max(1,min(n,int(st.session_state.get(key,1))))
    st.session_state[key]=pg; start=(pg-1)*per
    shown=ordered.iloc[start:start+per]; st.caption(f'Showing {start+1:,}–{start+len(shown):,} of {len(ordered):,} products')
    sources=photo_sources() if photo_sources else {}; catalogue={}
    cp=root/'data'/'images'/'itemwise_image_catalogue.csv'
    if cp.is_file():
        try: catalogue=itemwise_photo_catalogue(cp)
        except (OSError,ValueError,KeyError) as exc:st.warning('Product image catalogue unavailable: '+str(exc))
    from types import SimpleNamespace
    cards=[]
    for idx,r in shown.iterrows():
        info=dict(card_info[idx]); photo=None; note=''
        # Exact Item ID first; catalogue fallback is restricted by storewise_photo to matching identity.
        for candidate in info['candidates']:
            photo,note=storewise_photo(SimpleNamespace(**candidate),sources,catalogue,thumbnail)
            if photo:
                info['representative']=candidate
                if by_design: note=(note+' · ' if note else '')+'Representative SKU '+str(candidate['item_id'])
                break
        cards.append((idx,dec62_card(r,info,by_design,mode,photo,note)))
    # A single HTML style block prevents Markdown from exposing adjacent CSS as text.
    css=''.join(x.replace('<style>','').replace('</style>','') for x in (PREDICTIVE_CARD_CSS,DEC61_ITEM_CARD_CSS,DEC61_CARD_CSS))
    css+=' .dec63-hero{text-align:center;padding:15px 10px;background:#F5F7FA;border-radius:10px}.dec63-value{font-size:36px;font-weight:750;color:#235A78;line-height:1.2;margin:6px 0;font-variant-numeric:tabular-nums}'
    style_html='<style>'+''.join(css.splitlines())+'</style>'
    if callable(getattr(st,'html',None)):
        st.html(style_html)
    else:
        st.markdown(style_html,unsafe_allow_html=True)
    for i,(idx,html) in enumerate(cards):
        if i%2==0:cols=st.columns(2)
        col=cols[i%2];col.markdown(html,unsafe_allow_html=True)
        if col.button('View product details →',key=tag+'_details_'+token+'_'+str(idx),type='primary',width="stretch"):
            st.session_state[detail_key]=idx;website_request_top(st.session_state);st.rerun()
    def move(target):
        st.session_state[key]=max(1,min(n,target)); website_request_top(st.session_state)
    if n>1:
        a,b,c=st.columns([1,2,1]);a.button('‹ Previous',key=tag+'_card_prev',disabled=pg<=1,on_click=move,args=(pg-1,));b.caption(f'Page {pg:,} of {n:,}');c.button('Next ›',key=tag+'_card_next',disabled=pg>=n,on_click=move,args=(pg+1,))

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


def dec67_coverage(d):
    """Non-overlapping reasons for unmatched December SKU/store observations.
    The matched mask is identical to the current card/report calculation."""
    matched=d.actual_st.notna()&d.expected_st.notna()&d.predicted_units.notna()&d.supply_base.gt(0)
    reasons=np.select(
        [matched,d.onhand.isna(),d.onhand.lt(0),d.actual_units.isna(),d.actual_units.lt(0),
         d.supply_base.isna()|d.supply_base.le(0),d.predicted_units.isna()],
        ['Comparable','Closing stock not recorded','Negative closing stock','Sales unavailable',
         'Negative net sales','Nonpositive or unknown supply','Original forecast not allocated'],
        default='Other invalid ratio')
    q=pd.DataFrame({'Reason':reasons,'Net sales':d.actual_units.to_numpy(),
                    'Expected units (known)':d.predicted_units.to_numpy(),
                    'Known on hand':d.onhand.to_numpy()})
    g=q.groupby('Reason',sort=False)
    result=g[['Net sales','Expected units (known)','Known on hand']].sum(min_count=1)
    result.insert(0,'SKU/store pairs',g.size())
    order=['Comparable','Closing stock not recorded','Negative closing stock','Sales unavailable',
           'Negative net sales','Nonpositive or unknown supply','Original forecast not allocated','Other invalid ratio']
    return result.reindex([k for k in order if k in result.index]).reset_index()


def season79_ids(series):
    return series.astype('string').str.strip().str.replace(r'\.0+$','',regex=True).str.upper()

def season79_master(root):
    path=root/'data'/'campaign_seasonality'/'inputs'/'product_master.csv'
    def read():
        data=pd.read_csv(path,dtype=str,keep_default_na=False,usecols=['ITEMID','Season','PRODUCTNAME','PRODUCTSEARCHNAME'])
        data=data.rename(columns={'ITEMID':'item_id','PRODUCTNAME':'product_name','PRODUCTSEARCHNAME':'product_search_name'})
        data['item_id']=season79_ids(data.item_id)
        data['season']=data.Season.str.strip().str.title()
        data=data.loc[data.item_id.ne('')].copy()
        data['design_id']=reporting_design_ids(data)
        ids=data.groupby('item_id').season
        mapping=ids.first().where(ids.nunique().eq(1))
        mixed=data.groupby('design_id').season.nunique().gt(1)
        return mapping, set(mixed[mixed].index)
    return perf_memo('season79_master',(str(path),path.stat().st_mtime_ns),read)

def season79_buttons(st,root,scope):
    key='season79_selected_'+scope
    try:
        mapping,mixed=season79_master(root)
    except (OSError,ValueError,KeyError):
        st.warning('Product season filters need data/campaign_seasonality/inputs/product_master.csv. Showing all products.')
        return 'All',None,set()
    choices=['All','Summer','Winter','Regular']
    chosen=st.session_state.get(key,'All')
    def select(value):
        st.session_state[key]=value
        for k in list(st.session_state):
            if k.startswith('dec60_'+scope) and k.endswith('_selected_detail'):
                st.session_state.pop(k,None)
    st.markdown("""<style>
    [class*="st-key-season79_btn_"] button{border-radius:9px!important;border:1px solid #b5cbe2!important;background:#f0f5fc!important;color:#285589!important;font-weight:600}
    [class*="st-key-season79_btn_"] button[kind="primary"]{background:#285589!important;border-color:#285589!important;color:white!important}
    [class*="st-key-season79_btn_"] button:hover{box-shadow:0 0 0 2px #b5cbe2}
    </style>""",unsafe_allow_html=True)
    st.markdown('**Product season**')
    for c,value in zip(st.columns(4),choices):
        c.button('All seasons' if value=='All' else value,key='season79_btn_'+scope+'_'+value,
                 type='primary' if value==chosen else 'secondary',width='stretch',on_click=select,args=(value,))
    return chosen,mapping,mixed

def season79_filter(rows,selection):
    value,mapping,_=selection
    if value=='All':return rows
    return rows.loc[season79_ids(rows.item_id).map(mapping).eq(value).fillna(False)].copy()

def season79_archive(detail,q,selection):
    value,mapping,mixed=selection
    if value=='All':return detail,q,0
    ids=reporting_design_ids(detail)
    selected=season79_ids(detail.item_id).map(mapping).eq(value).fillna(False)
    keep=set(ids[selected])
    unsafe=set(ids[~selected])|mixed
    # Saved design forecasts cannot be apportioned across seasons.
    direct=season79_ids(q.representative_item_id).map(mapping).eq(value).fillna(False)
    eligible=(q.design_id.isin(keep)|(direct&~q.design_id.isin(ids)))&~q.design_id.isin(unsafe)
    return detail.loc[selected].copy(),q.loc[eligible].copy(),len(keep&unsafe)

def dec15_national_workspace(st,root,by_design,photo_sources=None,thumbnail=None,selection=('All',None,None)):
    """December actual vs frozen expected and rolling projection, aggregated from same store/SKU rows."""
    run,meta=latest_dec15_run(root)
    if run is None:
        st.info('Run scripts/refresh_december_15.py --confirm-complete-sales from the project root to load December 15 actuals and forecasts.');return
    try:
        d,_=sw22_load(root,run,meta,SW22_MODES[0],None)
        d=dec81_rows(d)
        u,_=sw22_load(root,run,meta,SW22_MODES[3],'full')
    except (OSError,ValueError,KeyError,TypeError) as e:st.error('December refresh unavailable: '+str(e));return
    d=season79_filter(d,selection)
    tag='dec60_design' if by_design else 'dec60_item'
    st.caption('December 2026 · Actuals through 15 Dec · Original expectation frozen 30 Nov · Store-allocated forecasts')
    un=d.loc[d.location_id.eq('__UNALLOCATED__'),'predicted_units'].sum(min_count=1)
    if pd.notna(un) and un>0:st.caption(f'Unallocated expected units excluded from branch comparisons: {un:,.2f}')
    d=d.loc[d.location_id.ne('__UNALLOCATED__')].copy()
    u=u.loc[u.location_id.ne('__UNALLOCATED__'),['item_id','location_id','remaining_predicted_units','projected_units']]
    d=d.merge(u,on=['item_id','location_id'],how='left',validate='one_to_one')
    c=st.columns(3)
    fam=c[0].selectbox('Products',['All','Shoes','Bags','Other / review'],key=tag+'_family')
    gen=c[1].selectbox('Gender',['All','Ladies','Gents','Unisex','Other / review'],key=tag+'_gender')
    term=c[2].text_input('Search design or Item ID',key=tag+'_search').strip()
    if fam!='All':d=d.loc[d.family.eq(fam)]
    if gen!='All':d=d.loc[d.gender.eq(gen)]
    if term:
        hit=d.item_id.str.contains(term,case=False,regex=False)|d.product_search_name.str.contains(term,case=False,regex=False)
        if by_design:d=d.loc[d.product_search_name.isin(d.loc[hit,'product_search_name'])|hit]
        else:d=d.loc[hit]
    if d.empty:st.info('No matching December records.');return
    d['design_key']=d.product_search_name.where(d.product_search_name.str.strip().ne(''),'Item '+d.item_id)
    t,card_info=perf_memo('dec81_summaries',(by_design,perf_frame_stamp(d)),lambda:dec64_summaries(d,by_design))
    m=sw22_metrics(d,SW22_MODES[0],None);p=d.predicted_units.notna()
    st.subheader('December performance overview')
    c=st.columns(4)
    actual,expected=m['actual'],m['forecast']; future=d.remaining_predicted_units.sum(min_count=1); projected=d.projected_units.sum(min_count=1)
    delta=actual-expected if pd.notna(actual) and pd.notna(expected) else np.nan
    for col,label,val in zip(c,['Actual units · 1–15','Original expected · 1–15 (known)','Sales gap vs known forecast','Sales achievement vs known forecast'],[fmt(actual),fmt(expected),fmt(delta),fmt(actual/expected,'pct') if pd.notna(expected) and expected>0 else '—']):col.metric(label,val)
    c=st.columns(2);c[0].metric('Remaining forecast · 16–31 (known)',fmt(future));c[1].metric('Projected December (known forecast)',fmt(projected))
    with st.expander('Data coverage & calculation',expanded=False):
        st.caption('Actual ST = total net units sold ÷ (total net units sold + closing on hand). Returns and stock adjustments are included. Zero supply or negative totals have no valid rate.')
        st.caption('Expected ST uses known allocated forecasts over the same supply. Partial forecasts can affect the gap. Unallocated forecasts are excluded.')
        st.caption(f'{int(d.stock_imputed.sum()):,} item/store rows without closing stock treated as zero · {int((~p).sum()):,} without a forecast · {int(d.onhand.lt(0).sum()):,} negative stock rows')
    mode=st.radio('December view',['Actual vs Expected','Remaining December'],horizontal=True,key=tag+'_period')
    st.caption('1–15 December 2026 · all net sales and closing stock' if mode=='Actual vs Expected' else '16–31 December 2026 · Historical sales forecast updated using 1–15 December actuals · Assumes no net receipts')
    if mode=='Actual vs Expected':
        a,e,den=dec81_values(d)
        c=st.columns(3)
        for col,label,val in zip(c,['Actual ST','Expected ST · known','Pairs with forecast'],[fmt(a,'pct'),fmt(e,'pct'),f'{int(p.sum()):,} / {len(d):,}']):col.metric(label,val)
        filt=st.radio('Performance',['All products','Above expectation','On expectation','Below expectation','No net sales','Data review'],horizontal=True,key=tag+'_status')
    else:filt='All products'
    fields=(['Design','Category','Item count'] if by_design else ['Item ID','Design','Category','Colour','Size'])+[c for c in t if c not in ['Item ID','Design','Category','Colour','Size','Item count']]
    t=t[fields];cfg={k:st.column_config.NumberColumn(format='percent') for k in ['Actual ST','Expected ST (known)','Remaining ST (matched positive stock)']}
    visible=t if filt=='All products' else t.loc[t['Sold 1–15 Dec'].eq(0)] if filt=='No net sales' else t.loc[t.apply(dec62_status,axis=1).eq(filt)]
    import hashlib
    scope=hashlib.sha1(repr((run.name,fam,gen,term,mode,filt)).encode()).hexdigest()[:12]
    dec61_gallery(st,root,visible,card_info,tag+'_'+scope+'_'+selection[0],by_design,photo_sources,thumbnail,mode,d)
    if st.checkbox('View complete December comparison table',key=tag+'_show_table'):
        ideas_table88(st,t,hide_index=True,width="stretch",height=650,column_config=cfg)
    # Guard CSV cells against spreadsheet formula interpretation.
    safe=t.copy()
    for col in safe.select_dtypes(include=['object','string']):safe[col]=safe[col].map(lambda v: "'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v)
    st.download_button('Download December comparison',safe.to_csv(index=False).encode('utf-8-sig'),file_name=tag+'_actual_expected_forecast.csv',mime='text/csv',key=tag+'_dl')


def itemwise_workspace(st,root,photo_sources,thumbnail,multi):
    import json
    st.subheader('Item-wise Predictive Sell-through')
    selection=season79_buttons(st,root,'item')
    st.caption('Item ID performance · all recorded stores combined')
    if st.radio('Reporting workspace',['December · 1–15 actual vs expected / 16–31 forecast','Existing November / original forecast archive'],index=0,horizontal=True,key='dec60_iw_mode').startswith('December'):
        dec15_national_workspace(st,root,False,photo_sources,thumbnail,selection);return
    st.caption('Predictions are estimates based on historical sales and stock. Not approved for stock planning.')
    base=root/'reports'/'outcome_1'/'itemwise_sell_through'
    paths=[]
    for p in sorted((base/'horizon_runs').glob('*/manifest.json'),reverse=True):
        try:
            m=json.loads(p.read_text(encoding='utf-8'))
            if m.get('status')=='complete' and m.get('run_id')==p.parent.name and m.get('forecast_level')=='item_id_across_stores': paths.append(p.parent)
        except (OSError,ValueError): pass
    if not paths:
        st.info('No completed Notebook 13 export found. Execute the final export cell and confirm ITEM-WISE SELL-THROUGH HORIZONS COMPLETE.'); return
    # Latest completed export, with no technical run or inventory selector.
    run=paths[0]
    a,b=st.columns(2)
    with a: month=st.radio('Month',['2026-11','2026-12'],format_func=lambda x:'November · actual vs expected' if x=='2026-11' else 'December · forecast',horizontal=True,key='iw16_month')
    with b: horizon=st.radio('Period',['7','15','30','full'],index=3,format_func=lambda x:'Full month' if x=='full' else 'First '+x+' days',horizontal=True,key='iw16_horizon')
    future=month=='2026-12'
    try: all_rows,meta=itemwise_load_export(run,month)
    except (OSError,KeyError,ValueError) as e: st.error('Unable to read the latest prediction results: '+str(e)); return
    mode='future' if future else 'reporting'
    q=itemwise_view(all_rows.loc[all_rows.horizon.eq(horizon)],mode)
    q=season79_filter(itemwise_movers(q,future),selection)
    if q.empty:st.info('No items for this season and period.');return
    gender_path=root/'data'/'metadata'/'itemwise_gender_catalogue.csv'
    gender_mapping={}
    try:
        gender_mapping=load_gender_catalogue(gender_path)
    except (OSError,ValueError,KeyError) as e:
        st.warning('Product-master gender mapping unavailable. Extract the complete V19 package; category fallback is used for now.')
    q=itemwise_gender(q,gender_mapping)
    if not future:
        q.loc[q.stock.eq(0)&q.sold.eq(0),'status']='No stock or sales'
        if 'reporting_sales_recorded' in q:
            z=q.sold.eq(0)&q.stock.gt(0)&q['reporting_sales_recorded'].astype(str).str.lower().eq('true')
            q.loc[z & q.predicted_units.notna(),'status']='Zero net sales'
    st.caption(f"{month}-01 to {q.horizon_end.iloc[0]} · " + ('Forecast as of 30 Nov; no additional net stock assumed.' if future else 'Actuals use the same reporting stock as Power BI (saved snapshot).'))
    def reset_filters():
        st.session_state['season79_selected_item']='All'
        for k in ['iw19_gender','iw19_family','iw19_design','iw16_search','iw16_filter_invent_color','iw16_filter_invent_size','iw16_activity','iw18_mover_reporting','iw18_mover_future','iw18_sort_reporting','iw18_sort_future','iw25_sort_reporting','iw25_sort_future','iw19_mover_design_reporting','iw19_mover_design_future']:
            st.session_state.pop(k,None)
        for k in list(st.session_state):
            if k.startswith('iw19_mover_design_'): st.session_state.pop(k,None)
    with st.container(border=True):
        st.markdown('**Find products**')
        st.button('Clear filters',on_click=reset_filters,key='iw16_reset')
        d,selected_design=product_scope(st,q,'iw19_')
        design_items=d.copy()
        search=st.text_input('Search products',placeholder='Item ID, design code or product name',key='iw16_search').strip()
        if search:
            match=pd.Series(False,index=d.index)
            for c in ['item_id','product_search_name','product_name']: match|=d[c].str.contains(search,case=False,regex=False,na=False)
            d=d.loc[match].copy()
        a,b=st.columns(2)
        with a: d=multi(d,'invent_color','Colour','iw16_filter_')
        with b: d=multi(d,'invent_size','Size','iw16_filter_')
        orders={'Most expected sales':('predicted_units',False),'Highest stock':('stock',False),'Highest expected sell-through':('expected',False)}
        if not future: orders={'Best sellers':('sold',False),**orders,'Largest sales shortfall':('shortfall',False)}
        order=st.selectbox('Show first',['Recommended']+list(orders),key='iw25_sort_'+mode)
    if d.empty: st.info('No matching Item IDs. Adjust the filters.'); return
    if selected_design is not None:
        st.markdown(f'#### Design: {escape(selected_design)}')
        st.caption(f'{d.item_id.nunique():,} matching Item IDs out of {design_items.item_id.nunique():,} in this design within the selected month and gender/product scope. Each card below represents a single SKU; no design prediction is copied to an item.')
        with st.expander('Item IDs in this design',expanded=True):
            fields=['item_id','gender','product_name','invent_color','invent_size','retail_price','predicted_units','stock']
            if not future: fields.insert(-1,'sold')
            register=design_items[fields].sort_values(['invent_color','invent_size','item_id']).rename(columns={'item_id':'Item ID','gender':'Gender','product_name':'Product','invent_color':'Colour','invent_size':'Size','retail_price':'Price (PKR)','predicted_units':'Expected units','stock':'Opening stock' if future else 'On hand','sold':'Recorded units'})
            ideas_table88(st,register,hide_index=True,width="stretch")
            st.caption('This register includes every available Item ID for the selected design in the saved period, before colour, size, search and mover filters. A blank forecast remains unavailable.')
    c=st.columns(4)
    c[0].metric('Products',f'{len(d):,}')
    c[1].metric('Expected units',fmt(d.predicted_units.sum(min_count=1)))
    c[2].metric('Opening stock' if future else 'Recorded units',fmt(d.stock.sum(min_count=1) if future else d.sold.sum(min_count=1)))
    c[3].metric('Products with stock data' if future else 'On hand',f'{int(d.stock.notna().sum()):,}' if future else fmt(d.stock.sum(min_count=1)))
    matched=d.loc[d.valid & d.expected.notna() & (True if future else d.actual.notna())]
    denom=matched.supply.sum(min_count=1)
    with st.expander('Sell-through summary and totals'):
        if pd.notna(denom) and denom>0:
            e=matched.predicted_units.sum()/denom
            cc=st.columns(2 if future else 3)
            cc[0].metric('Expected ST · comparable SKUs',fmt(e,'pct'))
            if not future:
                a=matched.sold.sum()/denom; cc[1].metric('Actual ST · same SKUs',fmt(a,'pct')); cc[2].metric('Gap',f'{100*(a-e):+.2f} pp')
            else: cc[1].metric('Scenario supply',fmt(denom))
            st.caption(f'Comparison uses the same {len(matched):,} products with valid stock and forecasts; ratios are weighted by supply.')
        else: st.caption('No comparable stock and forecast values for this selection.')
        if not future:
            legacy=d.loc[d.reporting_actual_units.notna()]; sold=legacy.reporting_actual_units.sum(min_count=1); supply=legacy.reporting_supply_base.sum(min_count=1)
            st.caption(f'Existing Power BI reporting totals: sold {fmt(sold)} · on hand {fmt(legacy.reporting_onhand.sum(min_count=1))} · supply {fmt(supply)} · flush-out {fmt(sold/supply if pd.notna(supply) and supply!=0 else np.nan,"pct")}.')
    if not future:
        audit=iw25_stock_audit(d)
        with st.expander('Understand 100% sell-through & stock coverage',expanded=False):
            aa=st.columns(3)
            aa[0].metric('100% sell-through',f"{audit['soldout']:,}")
            aa[1].metric('Of these: supply below 10',f"{audit['small']:,}")
            aa[2].metric('Of these: 1–2 units sold',f"{audit['one_two']:,}")
            st.caption(f"{audit['soldout']:,} of {audit['valid']:,} valid SKU ratios ({audit['items']:,} total records). 100% means positive net sales and explicitly recorded zero stock under this reporting basis; one unit sold from one unit of calculated supply is also 100%. This is not proof of high demand or a confirmed stockout date.")
            st.caption('Counts use the selected product filters before the movement view. Unknown or invalid inventory is not assigned a zero stock value.')
    itemwise_dashboard_charts(st,d,future)
    with st.expander('How fast and slow movers are identified'):
        st.write('We compare sales units among positive-selling SKUs in the same product family and time period. The upper quartile is fast; the lower quartile with valid remaining stock is slow. Zero net sales with valid remaining stock is also slow. Other positive sellers are steady. Ties are kept together; when both cutoffs coincide only strict tails are classified. Families with fewer than four positive SKUs are not ranked. Actual sales movement does not require a forecast. Missing or invalid ratios are still flagged separately.')
        ref=q.loc[q.movement_high_cutoff.notna()].groupby('family',as_index=False).agg(slow_cutoff=('movement_low_cutoff','first'),fast_cutoff=('movement_high_cutoff','first'))
        if len(ref): ideas_table88(st,ref.rename(columns={'family':'Product family','slow_cutoff':'Lower quartile (units)','fast_cutoff':'Upper quartile (units)'}),hide_index=True,width="stretch")
        st.caption('Cutoffs are recalculated for the selected month and period, not for individual searches. Relative movement is not a merchandising target or forecast accuracy measure.')
    st.markdown('#### Explore products')
    choices=['Active products','Fast movers','Steady movers','Slow movers','All products']
    masks={'Active products':~d.mover.isin(['Inactive','Needs review']),
           'Fast movers':d.mover.eq('Fast movers'),'Steady movers':d.mover.eq('Steady movers'),
           'Slow movers':d.mover.eq('Slow movers'),'All products':pd.Series(True,index=d.index)}
    counts={k:int(v.sum()) for k,v in masks.items()}
    view_key='iw18_mover_'+mode
    if selected_design is not None:
        # Independent state per design; default includes all variants, even missing forecasts.
        import hashlib
        view_key='iw19_mover_design_'+mode+'_'+hashlib.sha1(selected_design.encode()).hexdigest()[:10]
    view=st.radio('Show',choices,index=4 if selected_design is not None else 0,horizontal=True,key=view_key,format_func=lambda k:f'{k} ({counts[k]:,})')
    d=d.loc[masks[view]].copy()
    st.caption('Charts and totals above cover the product filters; this view narrows cards and download. Movement categories are fixed before filtering.')
    if d.empty: st.info('No products in this view for the selected period and product filters.'); return
    size=12
    if order=='Recommended':
        st.caption(('Highest remaining stock first.' if view=='Slow movers' else 'Highest expected sales first.') if future else 'On expectation first → Above → Below → exceptions. Within each status, larger supply bases first, then '+('remaining stock.' if view=='Slow movers' else 'recorded sales.'))
    d=iw25_order(d,future,view,order,orders)
    import hashlib
    token=hashlib.sha1(('|'.join(d.item_id)+'|'+str(run)+'|'+month+'|'+horizon+'|'+mode+'|'+str(size)).encode()).hexdigest()[:12]
    n=(len(d)+size-1)//size
    pg=int(st.session_state.get('iw16_page_'+token,1)); pg=min(max(pg,1),n)
    start=(pg-1)*size
    st.caption(f'Showing {start+1:,}–{min(start+size,len(d)):,} of {len(d):,} Item IDs')
    st.markdown('''<style>
    .iw-card{border:1px solid #D9E1ED;border-radius:15px;background:white;padding:20px;margin:0 0 16px;color:#1C2D46;min-height:475px;box-shadow:0 2px 5px #1C2D4609}.iw-card hr{border:0;border-top:1px solid #E2E8F0;margin:18px 0}.iw-head{display:flex;gap:15px;min-height:133px;align-items:flex-start}.iw-photo{width:112px;height:140px;flex-shrink:0;border-radius:12px;background:#F4F5F8;display:flex;align-items:center;justify-content:center;overflow:hidden;text-align:center;font-size:11px;color:#63738A}.iw-photo img{width:100%;height:100%;object-fit:contain}.iw-name{font-weight:700;font-size:17px;margin-bottom:4px;line-height:1.3}.iw-info{min-width:0;overflow-wrap:anywhere;line-height:1.5}.iw-muted,.iw-label{font-size:13px;color:#52637C}.iw-status{font-size:11px;font-weight:600;display:inline-block;padding:3px 7px;background:#EDF1F7;border-radius:5px;margin-top:4px}.iw-note{font-size:11px}.iw-three,.iw-two{display:grid;gap:12px;grid-template-columns:repeat(3,minmax(0,1fr))}.iw-two{grid-template-columns:repeat(2,minmax(0,1fr))}.iw-ratios{margin-top:17px;margin-bottom:18px}.iw-big{font-size:28px;font-weight:650;margin:5px 0}.iw-small{font-size:21px;font-weight:650;margin:5px 0}.iw-red{color:#a23b32}.iw-green{color:#296B84}.iw-barlabel{display:flex;justify-content:space-between;font-size:13px;margin:12px 0 4px}.iw-track{height:13px;background:#E9EDF4;border-radius:12px;overflow:hidden}.iw-foot{font-size:12px;color:#62718A;margin-top:12px}@media(max-width:650px){.iw-card{padding:12px}.iw-photo{width:78px;height:98px}.iw-big{font-size:22px}.iw-small{font-size:17px}}
    </style>''',unsafe_allow_html=True)
    sources=photo_sources()
    catalogue={}
    cp=root/'data'/'images'/'itemwise_image_catalogue.csv'
    if cp.is_file():
        try: catalogue=itemwise_photo_catalogue(cp)
        except (OSError,ValueError,KeyError) as e: st.warning('Supplemental image catalogue could not be loaded: '+str(e))
    else: st.warning('Additional product photos not loaded. Place itemwise_image_catalogue.csv inside data/images in the project folder.')
    # Fallback is restricted to identical design AND colour, labelled with its source SKU.
    fallback=q.loc[q.product_search_name.ne('') & q.invent_color.ne('') & q.product_name.ne('') & q.item_id.isin(sources)].sort_values('item_id').drop_duplicates(['product_search_name','invent_color','product_name']).set_index(['product_search_name','invent_color','product_name']).item_id.to_dict()
    def photo(v):
        item=v.item_id; source=sources.get(item); note=''
        if source is None:
            rec=catalogue.get(str(item))
            if rec is not None:
                same=lambda a,b: ' '.join(str(a).casefold().split())==' '.join(str(b).casefold().split())
                if rec.source_item_id==str(item) or (same(rec.design,v.product_search_name) and same(rec.colour,v.invent_color) and same(rec.name,v.product_name)):
                    source=rec.image_url
                    if rec.source_item_id!=str(item): note=f'Photo: same design / colour, SKU {rec.source_item_id}'
        if source is None:
            alt=fallback.get((v.product_search_name,v.invent_color,v.product_name)); source=sources.get(alt)
            if source is not None: note=f'Photo: same design / colour, SKU {alt}'
        if isinstance(source,Path):
            try: source=thumbnail(str(source),source.stat().st_mtime)
            except Exception: source=None
        elif not valid_image_url(source): source=None
        return source,note if source else ''
    for i,v in enumerate(d.iloc[start:start+size].itertuples(index=False)):
        if i%2==0: cols=st.columns(2)
        src,note=photo(v)
        with cols[i%2]: st.markdown(itemwise_card_html(v,future,src,note),unsafe_allow_html=True)
    if n>1:
        def go_page(p):
            st.session_state['iw16_page_'+token]=p
            website_request_top(st.session_state)
        a,b,c=st.columns([1,2,1])
        with a: st.button('Previous',disabled=pg<=1,on_click=go_page,args=(pg-1,),key='iw16_prev',width="stretch")
        with b: st.caption(f'Page {pg:,} of {n:,}')
        with c: st.button('Next',disabled=pg>=n,on_click=go_page,args=(pg+1,),key='iw16_next',width="stretch")
    st.download_button('Download results (CSV)',d.to_csv(index=False).encode('utf-8-sig'),f'itemwise_{month}_{horizon}_{mode}.csv','text/csv',key='iw_download')
    if st.checkbox('View results as a table',key='iw65_show_table'):

        fields=['item_id','gender','gender_source','product_name','product_search_name','invent_color','invent_size','retail_price','predicted_units','stock','supply','expected','status','mover','movement_low_cutoff','movement_high_cutoff']+(['remaining','shortfall'] if future else ['sold','actual','gap','shortfall','legacy_flush_out'])
        table=d[fields].copy(); table=table.rename(columns={'expected':'expected_sell_through','actual':'actual_sell_through','stock':'onhand_or_opening','gap':'performance_gap_pp'})
        config={c:st.column_config.NumberColumn(c.replace('_',' ').title(),format='percent') for c in ['expected_sell_through','actual_sell_through','legacy_flush_out'] if c in table}
        ideas_table88(st,table,hide_index=True,width="stretch",column_config=config)
    with st.expander('Historical sales evidence for an Item ID'):
        item=st.selectbox('Inspect Item ID',d.item_id.tolist(),key='iw_history_item_'+token)
        if st.button('Show historical sales',key='iw_history_btn'):
            try:
                folder=base/'feature_runs'/meta['feature_run_id']; fm=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
                h=pd.read_csv(folder/'item_daily_sales.csv',dtype={'item_id':str},usecols=['item_id','sales_date','net_units'])
                if len(h)!=fm['files']['item_daily_sales.csv']: raise ValueError('History row count mismatch')
                h['sales_date']=pd.to_datetime(h.sales_date,errors='raise'); cutoff=pd.Timestamp(all_rows.as_of_date.iloc[0]); h=h.loc[h.item_id.eq(item)&h.sales_date.le(cutoff)].copy()
                months=pd.period_range(cutoff.to_period('M')-11,cutoff.to_period('M'),freq='M'); vals=h.groupby(h.sales_date.dt.to_period('M')).net_units.sum().reindex(months,fill_value=0); vals.index=vals.index.astype(str)
                st.bar_chart(vals.rename('Net sales'))
                st.caption('Pre-forecast historical sales only. This shows sales evidence, not causal attribution or SHAP feature contributions.')
            except (OSError,KeyError,ValueError) as e: st.warning('History unavailable: '+str(e))
    with st.expander('About the predictions and calculations'):
        st.caption('Gender uses the product master (Women → Ladies, Men → Gents). Items missing from the master use explicit detailed-category labels when available; ambiguous/unclassified items remain Other / review. This is a presentation filter only.')
        st.caption(f"Saved run: {run.name} · Model: {meta['method']} · Forecast as of {all_rows.as_of_date.iloc[0]}")
        st.caption('Actual values are from the saved reporting export, not live data. Run Notebook 13 again if the reporting data changes. For historical dated inventory analysis or previous saved runs, use Version 15.')
        gates=meta.get('diagnostic_gates_provisional',{})
        st.write(f'{sum(bool(x) for x in gates.values())}/{len(gates)} diagnostic gates passed. Experimental only.')
        ideas_table88(st,pd.DataFrame({'Criterion':list(gates),'Passed':list(gates.values())}),hide_index=True)
        try:
            metrics=pd.read_csv(run/'horizon_metrics.csv',dtype={'horizon':str})
            ideas_table88(st,metrics.loc[metrics.horizon.eq(horizon)],hide_index=True,width="stretch")
        except (OSError,ValueError,KeyError): st.caption('Horizon metrics unavailable.')
        st.write('November: supply base = actual net sales + selected stock; actual and expected ratios use that same retrospective denominator. December: predicted sales / November 30 stock proxy under zero net receipts. Missing stock, invalid stock or nonpositive denominators suppress the ratio. Forecasts are not constrained demand or confirmed future sales. A ±5 percentage-point band is a provisional display rule, not a validated business target.')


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


def storewise_photo(v, sources, catalogue, thumbnail):
    item=str(v.item_id); source=sources.get(item); note=''
    def norm(x): return ' '.join(str(x).casefold().split())
    if source is None:
        rec=catalogue.get(item)
        if rec is not None:
            exact=rec.source_item_id==item
            alternative=bool(norm(v.product_search_name) and norm(v.invent_color) and norm(v.product_name)) and all(norm(a)==norm(b) for a,b in [(rec.design,v.product_search_name),(rec.colour,v.invent_color),(rec.name,v.product_name)])
            if exact or alternative:
                source=rec.image_url
                if not exact: note=f'Photo: same design / colour, SKU {rec.source_item_id}'
    if isinstance(source,Path):
        try: source=thumbnail(str(source),source.stat().st_mtime)
        except Exception: source=None
    elif not valid_image_url(source): source=None
    return source,note if source else ''


def storewise_card(v, mode, horizon, cutoff, photo_src=None, photo_note=''):
    from types import SimpleNamespace
    def number(x): return float(x) if pd.notna(x) else np.nan
    def pos(x): return pd.notna(x) and x>=0
    def safe(x): return escape(str(x),quote=True) if pd.notna(x) and str(x) else '—'
    def stat(label,x,kind='num',cls=''):
        val=fmt(x,kind) if kind!='text' else x
        return f'<div class="iw-stat"><div class="iw-label">{safe(label)}</div><div class="iw-big {cls}">{safe(val)}</div></div>'
    def bar(label,x,colour='#296B84'):
        width=min(100,max(0,x*100)) if pd.notna(x) else 0
        return f'<div class="iw-barlabel"><span>{safe(label)}</span><span>{safe(fmt(x,"pct"))}</span></div><div class="iw-track"><div style="width:{width:.5f}%;background:{colour};height:100%;border-radius:12px"></div></div>'
    actual=mode in ('November performance','December performance to date')
    updated=mode=='December updated forecast'
    # Reuse exact card renderer for actual comparison and original forecast.
    if actual or not updated:
        if actual:
            sold=number(v.actual_units); stock=number(v.onhand); supply=number(v.supply_base); expected=number(v.expected_st); ratio=number(v.actual_st); gap=number(v.gap_pp); pred=number(v.predicted_units); short=number(v.shortfall_units)
            valid=pd.notna(ratio); status='Forecast unavailable' if pd.isna(pred) else 'No comparable ratio' if pd.isna(expected) or not valid else 'No recorded sales' if sold==0 else 'Above expectation' if gap>5 else 'Below expectation' if gap< -5 else 'On expectation'
            rem=np.nan
        else:
            stock=number(v.opening_stock); pred=number(v.predicted_units); supply=stock if pos(stock) else np.nan; expected=number(v.predicted_st); valid=pd.notna(expected); sold=ratio=gap=np.nan
            rem=max(0,stock-pred) if pos(stock) and pos(pred) else np.nan; short=max(0,pred-stock) if pos(stock) and pos(pred) else np.nan
            status='Forecast unavailable' if pd.isna(pred) else 'Forecast exceeds supply' if pos(stock) and pred>stock else 'Forecast available' if valid else 'Inventory unavailable / invalid'
        fields=dict(v._asdict()); fields.update(stock=stock,supply=supply,expected=expected,actual=ratio,gap=gap,sold=sold,predicted_units=pred,remaining=rem,shortfall=short,valid=valid,status=status,mover='')
        label='Store: '+str(v.store)+' · '+str(v.location_id)
        h=itemwise_card_html(SimpleNamespace(**fields),not actual,photo_src, (label+' | '+photo_note) if photo_note else label)
        if actual:
            basis=getattr(v,'inventory_basis','Dated store stock at period end')
            h=h.replace('Expected and actual use the same stock base.',escape(basis)+'; sales + stock is a reporting proxy.')
            if pd.isna(pred) and getattr(v,'forecast_reason',''):
                h=h.replace('Forecast unavailable',escape(str(v.forecast_reason)),1)
            if getattr(v,'stock_source','')=='Outside reporting snapshot': h=h.replace('Sell-through unavailable: check sales and stock data.','Outside the reporting snapshot; actuals and stock are unknown in this basis.')
        if not actual and pd.isna(pred): h=h.replace('Assumes no additional net stock. Opening stock timing unconfirmed.','Observed assortment only; no forecast available for this SKU at this store.')
        return h
    # Updated forecast: show remaining conversion only; no fabricated whole-month ratio.
    elapsed=horizon=='7'; pred=number(v.projected_units); stock=number(v.current_stock); remain=number(v.remaining_predicted_units); ratio=number(v.remaining_st); projected=number(v.projected_remaining_stock)
    photo=f'<img src="{safe(photo_src)}" alt="Product photograph" loading="lazy">' if photo_src else '<span>Product photo<br>not mapped</span>'
    variant=safe(v.gender)+' · '+safe(v.invent_color)
    if str(v.invent_size).strip().casefold() not in ('','none','nan'): variant+=' · Size '+safe(v.invent_size)
    status='Actual period complete' if elapsed else 'Forecast unavailable' if pd.isna(pred) else 'Forecast exceeds current stock' if pos(stock) and pos(remain) and remain>stock else 'Updated projection' if pd.notna(ratio) else 'Stock unavailable / invalid'
    head=f'<div class="iw-head"><div class="iw-photo">{photo}</div><div class="iw-info"><div class="iw-name">{safe(v.product_name)}</div><div class="iw-muted">Design: {safe(v.product_search_name)}</div><b>Item ID: {safe(v.item_id)}</b><div class="iw-muted">{variant}</div><b>{safe(fmt(v.retail_price,"money"))}</b><div class="iw-status">{safe(status)}</div><div class="iw-muted iw-note">Store: {safe(v.store)} · {safe(v.location_id)}</div><div class="iw-muted iw-note">{safe(photo_note) if photo_note else ""}</div></div></div>'
    if elapsed:
        stats=stat('Recorded units · first 7 days',pred)+stat('Stock at '+cutoff,stock)+stat('Remaining forecast',np.nan)
        ratios=stat('Sell-through',np.nan)+stat('Projected remaining stock',np.nan)
        bars=''; note='First seven days are actual sales. Stock shown is the later cutoff snapshot for context, not a day-7 denominator.'
    else:
        stats=stat('Recorded units to '+cutoff,number(v.actual_to_cutoff))+stat('Current stock',stock)+stat('Projected period sales',pred)
        ratios=stat('Remaining sell-through',ratio,'pct','iw-green')+stat('Projected remaining stock',projected)
        bars=bar('Remaining forecast / current stock',ratio)
        note='Projection = observed sales + remaining forecast. Remaining sell-through = remaining forecast / current stock. Assumes no additional net receipts.'
        if pd.isna(pred): note='Observed assortment only; no forecast available for this SKU at this store.'
    short=max(0,remain-stock) if not elapsed and pos(stock) and pos(remain) else np.nan
    bottom=stat('Remaining predicted units',remain if not elapsed else np.nan)+stat('Projected stock shortfall',short)
    return f'<div class="iw-card">{head}<hr><div class="iw-three">{stats}</div><div class="iw-two iw-ratios">{ratios}</div>{bars}<hr><div class="iw-two">{bottom}</div><div class="iw-foot">{safe(note)}</div></div>'


def storewise_gallery(st, d, mode, horizon, cutoff, run, root, photo_sources, thumbnail, design_selected):
    import hashlib
    st.markdown('''<style>
    .iw-card{border:1px solid #D9E1ED;border-radius:15px;background:white;padding:20px;margin:0 0 16px;color:#1C2D46;min-height:475px;box-shadow:0 2px 5px #1C2D4609}.iw-card hr{border:0;border-top:1px solid #E2E8F0;margin:18px 0}.iw-head{display:flex;gap:15px;min-height:133px;align-items:flex-start}.iw-photo{width:112px;height:140px;flex-shrink:0;border-radius:12px;background:#F4F5F8;display:flex;align-items:center;justify-content:center;overflow:hidden;text-align:center;font-size:11px;color:#63738A}.iw-photo img{width:100%;height:100%;object-fit:contain}.iw-name{font-weight:700;font-size:17px;margin-bottom:4px;line-height:1.3}.iw-info{min-width:0;overflow-wrap:anywhere;line-height:1.5}.iw-muted,.iw-label{font-size:13px;color:#52637C}.iw-status{font-size:11px;font-weight:600;display:inline-block;padding:3px 7px;background:#EDF1F7;border-radius:5px;margin-top:4px}.iw-note{font-size:11px}.iw-three,.iw-two{display:grid;gap:12px;grid-template-columns:repeat(3,minmax(0,1fr))}.iw-two{grid-template-columns:repeat(2,minmax(0,1fr))}.iw-ratios{margin-top:17px;margin-bottom:18px}.iw-big{font-size:28px;font-weight:650;margin:5px 0}.iw-small{font-size:21px;font-weight:650;margin:5px 0}.iw-red{color:#a23b32}.iw-green{color:#296B84}.iw-barlabel{display:flex;justify-content:space-between;font-size:13px;margin:12px 0 4px}.iw-track{height:13px;background:#E9EDF4;border-radius:12px;overflow:hidden}.iw-foot{font-size:12px;color:#62718A;margin-top:12px}@media(max-width:650px){.iw-card{padding:12px}.iw-photo{width:78px;height:98px}.iw-big{font-size:22px}.iw-small{font-size:17px}}
    </style>''',unsafe_allow_html=True)
    sources=photo_sources(); catalogue={}
    cp=root/'data'/'images'/'itemwise_image_catalogue.csv'
    if cp.is_file():
        try: catalogue=itemwise_photo_catalogue(cp)
        except (OSError,ValueError,KeyError) as e: st.warning('Image catalogue could not be loaded: '+str(e))
    else: st.warning('Image catalogue missing. Extract the complete update package.')
    display_mode='Individual items' if design_selected is not None else st.radio('Browse by',['Designs','Individual items'],horizontal=True,key='sw21_browse_all')
    if display_mode=='Designs':
        # Store-specific design groups; never group unidentified designs together as a known design.
        q=d.assign(_group=d.design_key.where(d.design_key.ne(''),'Unknown design · '+d.item_id))
        groups=list(q.groupby(['location_id','_group'],sort=True))
        page_size=12; token=hashlib.sha1((str(run)+mode+str(horizon)+repr([k for k,_ in groups])).encode()).hexdigest()[:12]
        key='sw21_design_page_'+token; pages=max(1,(len(groups)+page_size-1)//page_size); page=max(1,min(int(st.session_state.get(key,1)),pages)); start=(page-1)*page_size
        st.caption(f'Showing {start+1:,}–{min(start+page_size,len(groups)):,} of {len(groups):,} store–design groups. Select a design to see its individual Item IDs.')
        for i,((loc,code),g) in enumerate(groups[start:start+page_size]):
            if i%3==0: cols=st.columns(3)
            with cols[i%3]:
                with st.container(border=True):
                    # Choose a photographed variant of this exact design, label the representative SKU/colour.
                    candidate=None; photo=None
                    for v in g.sort_values('item_id').itertuples(index=False):
                        photo,note=storewise_photo(v,sources,catalogue,thumbnail)
                        if photo: candidate=v; break
                    if candidate is not None:
                        st.markdown(f'<div class="iw-photo" style="width:100%;height:170px"><img src="{escape(photo,quote=True)}" alt="Representative product photograph"></div>',unsafe_allow_html=True)
                        st.caption(f'Representative SKU {candidate.item_id} · {candidate.invent_color}'+(' · '+note if note else ''))
                    else: st.caption('Product photo not mapped')
                    first=g.iloc[0]; names=sorted({n for n in g.product_name if n}); st.markdown('**'+escape(names[0] if len(names)==1 else code)+'**'); st.caption(f'{code} · {first.store} ({loc})')
                    st.write(f'{g.item_id.nunique()} Item IDs')
                    actual_mode=mode in ('November performance','December performance to date')
                    updated=mode=='December updated forecast'
                    forecast_col='projected_units' if updated else 'predicted_units'
                    stock_col='onhand' if actual_mode else 'current_stock' if updated else 'opening_stock'
                    if actual_mode: st.caption('Recorded units: '+fmt(g.actual_units.sum(min_count=1)))
                    elif updated and horizon!='7': st.caption('Recorded through '+cutoff+': '+fmt(g.actual_to_cutoff.sum(min_count=1)))
                    label='Recorded first 7 days' if updated and horizon=='7' else 'Projected units' if updated else 'Expected units'
                    st.caption(label+': '+fmt(g[forecast_col].sum(min_count=1))+' · Observed stock: '+fmt(g[stock_col].sum(min_count=1)))
                    st.caption(f'{g[stock_col].notna().sum()} of {len(g)} items have stock readings · {g[forecast_col].notna().sum()} with {"actuals" if updated and horizon=="7" else "forecast values"}')
                    if code==first.design_key and code:
                        def choose(location,design):
                            st.session_state['sw_store']=location; st.session_state['sw21_scope_design']=design
                            st.session_state['sw21_filter_invent_color']=[]; st.session_state['sw21_filter_invent_size']=[]; st.session_state['sw_search']=''
                        st.button('View items',key='sw21_open_'+token+'_'+str(i),on_click=choose,args=(loc,code),width="stretch")
                    else: st.caption('Design code unavailable; use Individual items to inspect.')
    else:
        sort='actual_units' if mode in ('November performance','December performance to date') else 'projected_units' if mode=='December updated forecast' else 'predicted_units'
        q=d.sort_values([sort,'location_id','item_id'],ascending=[False,True,True],na_position='last'); page_size=12
        token=hashlib.sha1((str(run)+mode+str(horizon)+repr(list(zip(q.location_id,q.item_id)))).encode()).hexdigest()[:12]
        key='sw21_item_page_'+token; pages=max(1,(len(q)+page_size-1)//page_size); page=max(1,min(int(st.session_state.get(key,1)),pages)); start=(page-1)*page_size
        st.caption(f'Showing {start+1:,}–{min(start+page_size,len(q)):,} of {len(q):,} SKU–store pairs')
        for i,v in enumerate(q.iloc[start:start+page_size].itertuples(index=False)):
            if i%2==0: cols=st.columns(2)
            photo,note=storewise_photo(v,sources,catalogue,thumbnail)
            with cols[i%2]: st.markdown(storewise_card(v,mode,horizon,cutoff,photo,note),unsafe_allow_html=True)
    if pages>1:
        def goto(p):
            st.session_state[key]=p
            website_request_top(st.session_state)
        a,b,c=st.columns([1,2,1]); a.button('Previous',key='sw21_prev',disabled=page<=1,on_click=goto,args=(page-1,),width="stretch"); b.caption(f'Page {page:,} of {pages:,}'); c.button('Next',key='sw21_next',disabled=page>=pages,on_click=goto,args=(page+1,),width="stretch")


# Version 22: isolated store intelligence workspace. Original forecast files are read-only.
SW22_MODES=['December performance to date','November performance','December original forecast','December updated forecast']
SW22_KEYS=['location_id','item_id']
SW22_ACTUAL=SW22_MODES[:2]


def sw22_sum(s):
    return pd.to_numeric(s,errors='coerce').sum(min_count=1)


# V24: immutable Power BI reporting snapshot, for November month end ONLY.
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


def sw25_rankings(groups, metric, min_supply, n=5):
    """Complete ratios only, stable tie order, nonoverlapping top/bottom lists."""
    x=groups.copy()
    val=pd.to_numeric(x[metric],errors='coerce')
    eligible=val.notna() & np.isfinite(val)
    if 'location_role' in x: eligible &= x.location_role.eq('Branch / unverified')
    if metric in ('actual_st','expected_st','gap'):
        eligible &= x.supply.ge(min_supply)
        if metric=='gap': eligible &= x.expected_st.between(0,1)
        if metric=='actual_st': eligible &= val.between(0,1)
        elif metric=='expected_st': eligible &= val.between(0,1) # over-supply forecasts are exceptions, not top performers
    elif metric in ('actual','forecast'):
        if metric=='forecast': eligible &= x.forecast_count.eq(x.pairs)
        # Sales volume remains meaningful even when stock is unavailable; no ratio inferred.
        eligible &= val.ge(0)
    x=x.loc[eligible].copy()
    if x.empty: return x,x,len(groups)
    tie='location_id' if 'location_id' in x else 'group_key'
    x=x.sort_values([metric,tie],ascending=[False,True],kind='stable')
    k=min(n,max(1,len(x)//2))
    return x.head(k),x.tail(min(k,len(x)-k)).sort_values([metric,tie],ascending=[True,True]),len(groups)-len(x)


def sw27_rank_figure(t, metric, label, choice, labelcol, level, colour, axis_range):
    tt=t.copy()
    tt['full_label']=tt[labelcol].astype(str)+((' · '+tt.location_id.astype(str)) if level=='stores' else '')
    labels=tt.full_label.tolist() if level=='stores' else tt.group_key.astype(str).tolist()
    percent=metric in ('actual_st','expected_st')
    values=(tt[metric]*(100 if percent else 1)).astype(float).tolist()
    texts=[fmt(x,'pct') if percent else f'{x:+.2f} pp' if metric=='gap' else fmt(x) for x in tt[metric]]
    positions=list(range(len(tt)))
    custom=list(zip(tt.stock,tt.actual,tt.forecast,tt.full_label))
    fig=go.Figure(go.Bar(y=positions,x=values,orientation='h',marker_color=colour,width=.62,customdata=custom,hovertemplate='%{customdata[3]}<br>Ranking value %{x:.2f}<br>Stock %{customdata[0]:.2f}<br>Recorded %{customdata[1]:.2f}<br>Expected/projected %{customdata[2]:.2f}<extra></extra>'))
    # Zero-width bars are invisible; a marker and explicit numeric label are essential.
    for side in (False,True):
        ids=[i for i,v in enumerate(values) if (v<0)==side]
        if not ids: continue
        fig.add_trace(go.Scatter(x=[values[i] for i in ids],y=ids,mode='markers+text',marker=dict(size=7,color=colour),text=[texts[i] for i in ids],textposition='middle left' if side else 'middle right',textfont=dict(color='#173D36',size=12),showlegend=False,hoverinfo='skip',cliponaxis=False))
    style(fig,max(290,115+44*len(tt)))
    fig.update_layout(title=label+' · '+choice,showlegend=False,margin=dict(t=60,b=45,l=12,r=38),title_font_size=15)
    fig.update_yaxes(tickmode='array',tickvals=positions,ticktext=[v if len(v)<=42 else v[:39]+'…' for v in labels],autorange='reversed',showgrid=False)
    fig.update_xaxes(title='%' if percent else 'Percentage points' if metric=='gap' else 'Units',range=axis_range,zeroline=True,zerolinecolor='#B8C5CC',showgrid=True,gridcolor='#EDF1F4')
    return fig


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


SW29_MIN_DESIGN_SUPPLY=10

def sw28_design_order(groups,mode,horizon):
    x=sw28_rank_data(groups,mode,horizon)
    positive=x.ranking_valid & x.ranking_st.gt(0)
    meaningful=x.ranking_supply.ge(SW29_MIN_DESIGN_SUPPLY)
    if mode in SW22_ACTUAL:
        complete=x.actual_st.notna() & x.observed_sales_coverage.fillna(0).ge(1-1e-9)
        paired=x.expected_st.between(0,1)
        matched=x.subset_expected_st.between(0,1)&x.subset_actual_st.notna()
        # Favor meaningful, interpretable actual/expected comparisons in the catalogue.
        # Actual-only leaders stay visible, and the store leaderboard remains actual-only.
        x['display_tier']=np.select([positive&meaningful&complete&paired,positive&meaningful&complete&matched,positive&meaningful&complete,positive&meaningful,positive&matched,positive,x.ranking_valid],[0,1,2,3,4,5,6],default=7)
    else:
        complete=x.expected_st.between(0,1)
        paired=complete
        x['display_tier']=np.select([positive&meaningful&complete,positive&meaningful,positive,x.ranking_valid],[0,1,2,3],default=4)
    x['forecast_complete_order']=paired.astype(int)
    return x.sort_values(['display_tier','ranking_st','ranking_units','ranking_supply','forecast_complete_order','group_key'],ascending=[True,False,False,False,False,True],na_position='last',kind='stable')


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


def sw29_store_rank_figure(t,title,label,actual,colour,axis_max):
    values=t.ranking_st.mul(100).astype(float).tolist()
    positions=list(range(len(t)))
    labels=(t.store.astype(str)+' · '+t.location_id.astype(str)).tolist()
    coverage=t.observed_sales_coverage if actual else t.ranking_stock_coverage
    custom=list(zip(labels,t.ranking_supply,t.ranking_pairs,t.ranking_scope,coverage))
    fig=go.Figure(go.Bar(x=values,y=positions,orientation='h',marker_color=colour,width=.58,customdata=custom,
        hovertemplate='%{customdata[0]}<br>'+label+': %{x:.2f}%<br>Valid supply: %{customdata[1]:.0f}<br>Ratio pairs: %{customdata[2]} / %{customdata[3]}<br>'+('Positive sales covered' if actual else 'Ratio coverage')+': %{customdata[4]:.1%}<extra></extra>'))
    style(fig,330)
    fig.update_layout(title=title+' · '+label,showlegend=False,dragmode=False,
                      margin=dict(t=55,b=46,l=10,r=75),title_font_size=15)
    fig.update_yaxes(tickmode='array',tickvals=positions,ticktext=[v if len(v)<=42 else v[:39]+'…' for v in labels],
                     range=[len(t)-.5,-.5],autorange=False,fixedrange=True,showgrid=False,automargin=True)
    fig.update_xaxes(title='Sell-through (%)',range=[0,axis_max],autorange=False,fixedrange=True,
                     ticksuffix='%',zeroline=True,showgrid=True,gridcolor='#EDF1F4')
    for pos,value in zip(positions,values):
        fig.add_annotation(xref='paper',x=1,yref='y',y=pos,xshift=9,xanchor='left',showarrow=False,
                           text=f'<b>{value:.2f}%</b>',font=dict(color='#173E69',size=12))
    return fig



def sw33_store_status(m,mode,horizon):
    a,p,_,_,note=sw26_display(m,mode,horizon)
    if mode not in SW22_ACTUAL:
        if mode==SW22_MODES[3] and horizon=='7': return 'Actual period only','neutral'
        if pd.notna(a) and a>1: return 'Forecast exceeds supply','warn'
        return ('Forecast available','neutral') if pd.notna(p) else ('No forecast','muted')
    if pd.notna(a) and pd.notna(p):
        # Use the same provisional ±5 percentage-point band as the SKU cards.
        diff=100*(a-p)
        if abs(diff)<=5+1e-10: return 'On expectation','neutral'
        return ('Above expectation','good') if diff>0 else ('Below expectation','warn')
    if pd.notna(a): return 'Actual only','neutral'
    return 'Limited comparison','muted'


def sw38_icon(name):
    paths={
        'store':'<path d="M3 9l2-5h14l2 5v3a3 3 0 0 1-5 2 3 3 0 0 1-4 0 3 3 0 0 1-4 0 3 3 0 0 1-5-2V9zM4 15v6h16v-6M10 21v-6h4v6M3 9h18"/>',
        'sales':'<rect x="5" y="7" width="14" height="14" rx="2"/><path d="M9 8V5a3 3 0 0 1 6 0v3"/>',
        'stock':'<path d="M12 3l9 5v8l-9 5-9-5V8l9-5zM3 8l9 5 9-5M12 13v8M7.5 5.5l9 5"/>',
        'items':'<rect x="3" y="5" width="18" height="5" rx="2"/><path d="M5 14h14M5 18h14"/>',
    }
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+paths[name]+'</svg>'


def sw38_store_footer(m,mode,horizon):
    _,_,_,_,note=sw26_display(m,mode,horizon)
    overall=m.get('actual_st',np.nan); basis='Overall actual ST'
    if pd.isna(overall):
        overall=m.get('reporting_arithmetic_st',np.nan); basis='Reporting ST (includes exceptions)'
    elif mode==SW22_MODES[1] and horizon in ('full','30'):
        basis='Overall reporting ST'
    lines=[]
    if mode in SW22_ACTUAL and pd.notna(overall): lines.append(f'{basis}: <strong>{fmt(overall,"pct")}</strong>')
    count=m.get('actual_scope_pairs',m.get('pairs',0))
    stock=m.get('stock_count',0)
    if note=='Matched SKUs only':
        lines.append(f'{m.get("comparable",0):,} / {count:,} comparable SKU-store pairs · {fmt(m.get("paired_sales",np.nan))} of {fmt(m.get("actual",np.nan))} net units matched')
    else: lines.append(escape(note))
    lines.append(f'{stock:,} / {count:,} stock readings')
    return '<div class="web38-foot">'+'<br>'.join(lines)+'</div>'


def sw33_store_card(title,subtitle,m,mode,horizon,rank_no):
    def e(v): return escape(str(v),quote=True)
    a,p,aa,pp,note=sw26_display(m,mode,horizon)
    status,klass=sw33_store_status(m,mode,horizon)
    actual=mode in SW22_ACTUAL
    elapsed=mode==SW22_MODES[3] and horizon=='7'
    updated=mode==SW22_MODES[3] and not elapsed
    paired=actual and note in ('Complete comparison','Matched SKUs only','Partial forecast') and pd.notna(a) and pd.notna(p)
    gap=100*(a-p) if paired else np.nan
    def kpi(label,value,icon):
        return f'<div class="web38-kpi"><span>{sw38_icon(icon)}{e(label)}</span><strong>{e(value)}</strong></div>'
    def metric(label,value,kind=''):
        return f'<div class="web38-metric {kind}"><span>{e(label)}</span><strong>{e(value)}</strong></div>'
    def bar(label,value,colour):
        missing=pd.isna(value)
        width=0 if missing else min(100,max(0,float(value)*100))
        return (f'<div class="web38-bar"><div class="web38-barlabel"><span>{e(label)}</span><strong>{e("N/A" if missing else fmt(value,"pct"))}</strong></div>'
                f'<div class="web38-track{" web38-missing" if missing else ""}"><div style="width:{width:.5f}%;background:{colour}"></div></div></div>')
    if actual:
        top=kpi('Units sold',fmt(m.get('actual',np.nan)),'sales')+kpi('On hand',fmt(m.get('stock',np.nan)),'stock')+kpi('Item IDs listed',fmt(m.get('items',np.nan)),'items')
        va=fmt(a,'pct') if pd.notna(a) else 'N/A'
        vp=fmt(p,'pct') if pd.notna(p) else ('No forecast' if not m.get('forecast_count',0) else 'N/A')
        performance=metric(aa,va,'actual')+metric(pp,vp,'expected')+metric('Performance gap',f'{gap:+.2f} pp' if paired else 'N/A')
        bars=bar('Actual',a,'#296A64')+bar('Expected',p,'#9AACC0')
    elif elapsed:
        top=kpi('Recorded first 7 days',fmt(a),'sales')+kpi('Stock at cutoff',fmt(p),'stock')+kpi('Item IDs listed',fmt(m.get('items',np.nan)),'items')
        performance=''; bars=''
    else:
        top=kpi('Projected sales' if updated else 'Predicted sales',fmt(p),'sales')+kpi('Current stock' if updated else 'Opening stock',fmt(m.get('stock',np.nan)),'stock')+kpi('Item IDs listed',fmt(m.get('items',np.nan)),'items')
        ratio_label=aa+(' · matched' if note=='Matched positive-stock SKUs only' else '')
        performance=metric(ratio_label,fmt(a,'pct') if pd.notna(a) else 'N/A','expected')
        if updated: performance+=metric('Recorded to cutoff',fmt(m.get('actual',np.nan)))
        performance+=metric('Known '+('projected' if updated else 'predicted')+' units',fmt(p))
        bars=bar(ratio_label,a,'#296A64')
    panel=f'<div class="web38-panel"><div class="web38-metrics">{performance}</div>{bars}</div>' if performance else ''
    return (f'<div class="web38-card"><div class="web38-head"><div class="web38-store-icon">{sw38_icon("store")}</div>'
        f'<div class="web38-meta"><div class="web38-number">STORE {rank_no:02d}</div><div class="web38-title">{e(title)}</div><div class="web38-sub">{e(subtitle)}</div></div>'
        f'<div class="web33-pill web33-pill-{klass}">{e(status)}</div></div>'
        f'<div class="web38-kpis">{top}</div>{panel}</div>')

def sw25_rank_panel(st, groups, mode,horizon,level,key):
    if level!='stores': return
    actual=mode in SW22_ACTUAL
    st.markdown('#### Top & bottom stores · sell-through')
    if mode==SW22_MODES[3] and horizon=='7':
        st.caption('First seven days are actual only. Select December actual vs expected to rank actual sell-through.')
        return
    label='Actual ST' if actual else 'Remaining ST' if mode==SW22_MODES[3] else 'Predicted ST'
    december=mode==SW22_MODES[0]
    # Preserve the December report's IDS rule here, without changing any other view.
    candidates=groups[groups.location_id.astype(str).str.startswith('IDS')] if december else groups
    top,bottom,count=sw28_store_leaders(candidates,mode,horizon)
    scope='IDS branches · net units ÷ (net units + closing stock)' if december else 'Valid stock records only'
    st.caption(f'{count:,} of {len(groups):,} locations eligible · Minimum supply 100 units · {scope}')
    if not actual: st.caption('Forecast scenario, not observed performance.')
    vals=pd.concat([top.ranking_st,bottom.ranking_st],ignore_index=True)*100
    axis_max=max(5.,float(vals.max())*1.22) if len(vals) else 5.
    a,b=st.columns(2)
    for panel,t,title,colour,tag in [(a,top,'Top stores','#296A64','top'),(b,bottom,'Bottom stores','#C58B54','bottom')]:
        with panel:
            if t.empty: st.info('No qualifying '+('positive sell-through' if tag=='top' else 'separate bottom')+' stores.'); continue
            st.plotly_chart(sw29_store_rank_figure(t,title,label,actual,colour,axis_max),width="stretch",key='fixed92_'+key+'_'+tag,config={'displayModeBar':False,'scrollZoom':False,'doubleClick':False})
    with st.expander('Ranking coverage and exact values'):
        for t,title in [(top,'Top stores'),(bottom,'Bottom stores')]:
            if t.empty: continue
            st.markdown('**'+title+'**')
            view=pd.DataFrame({'Store':t.store.astype(str)+' · '+t.location_id.astype(str),label:t.ranking_st,'Valid supply':t.ranking_supply,'Ratio pairs':t.ranking_pairs.astype(int).astype(str)+' / '+t.ranking_scope.astype(int).astype(str)})
            if actual: view.insert(1,'Ranked net units',t.ranking_units)
            if actual: view['Positive sales covered']=t.observed_sales_coverage
            cfg={label:st.column_config.NumberColumn(label,format='percent')}
            if actual: cfg['Positive sales covered']=st.column_config.NumberColumn('Positive sales covered',format='percent')
            ideas_table88(st,view,hide_index=True,width="stretch",column_config=cfg)
    st.caption('Both charts use the same scale. Weighted sell-through; no forecast is required for actual rankings. Closed/non-retail labels excluded.')


def sw22_ist(mtd,updated,buffer=.25):
    """Conservative, integer-unit transfer candidates; never execute a transfer.
    Same SKU only. Both branches must have a valid MTD comparison, observed stock,
    and a saved original forecast. Protect donor remaining forecast + safety buffer.
    No planned net receipts, transit, reservations or costs are available.
    """
    if not 0<=buffer<=1: raise ValueError('Invalid safety buffer')
    a=mtd[SW22_KEYS+['actual_units','onhand','actual_st','expected_st','gap_pp']].copy()
    if 'location_role' in mtd: a=a.loc[mtd.location_role.eq('Branch / unverified')].copy()
    b=updated[SW22_KEYS+['current_stock','remaining_predicted_units','original_available']].copy()
    if 'location_role' in updated: b=b.loc[updated.location_role.eq('Branch / unverified')].copy()
    if a.duplicated(SW22_KEYS).any() or b.duplicated(SW22_KEYS).any(): raise ValueError('Duplicate transfer keys')
    z=a.merge(b,on=SW22_KEYS,how='inner',validate='one_to_one')
    original=z.original_available.astype(str).str.strip().str.lower().isin(['true','1','1.0'])
    valid=(z.location_id.ne('__UNALLOCATED__') & original & z.actual_units.ge(0) & z.onhand.ge(0) & z.current_stock.ge(0) & z.remaining_predicted_units.ge(0) & z.actual_st.between(0,1) & z.expected_st.notna() & np.isclose(z.onhand,z.current_stock,equal_nan=False))
    z=z.loc[valid & np.isfinite(z.current_stock) & np.isfinite(z.remaining_predicted_units) & np.isfinite(z.expected_st)].copy()
    z['reserve']=np.maximum(1,np.ceil(z.remaining_predicted_units*(1+buffer)))
    z['surplus']=(np.floor(z.current_stock)-z.reserve).clip(lower=0).astype(int)
    z['need']=(np.floor(z.remaining_predicted_units)-np.ceil(z.current_stock)).clip(lower=0).astype(int)
    cols=['item_id','from_store','to_store','units','from_stock','to_stock','from_actual_st','from_expected_st','to_actual_st','to_expected_st','from_remaining_demand','to_remaining_demand','from_reserve','from_stock_after','to_stock_after','uncovered_need_after']
    rows=[]
    for sku,g in z.groupby('item_id',sort=True):
        donors=g.loc[g.surplus.gt(0)].sort_values(['actual_st','surplus','location_id'],ascending=[True,False,True])
        receivers=g.loc[g.need.gt(0)&g.actual_units.gt(0)].sort_values(['need','actual_st','location_id'],ascending=[False,False,True])
        avail=donors.set_index('location_id').surplus.to_dict()
        balances=g.set_index('location_id').current_stock.to_dict()
        for r in receivers.itertuples(index=False):
            need=int(r.need)
            for s in donors.itertuples(index=False):
                if need<=0: break
                if s.location_id==r.location_id or r.actual_st<=s.actual_st or avail[s.location_id]<=0: continue
                n=min(need,avail[s.location_id]); before_s=balances[s.location_id]; before_r=balances[r.location_id]
                avail[s.location_id]-=n; need-=n; balances[s.location_id]-=n; balances[r.location_id]+=n
                rows.append(dict(item_id=sku,from_store=s.location_id,to_store=r.location_id,units=n,from_stock=before_s,to_stock=before_r,from_actual_st=s.actual_st,from_expected_st=s.expected_st,to_actual_st=r.actual_st,to_expected_st=r.expected_st,from_remaining_demand=s.remaining_predicted_units,to_remaining_demand=r.remaining_predicted_units,from_reserve=s.reserve,from_stock_after=balances[s.location_id],to_stock_after=balances[r.location_id],uncovered_need_after=need))
    return pd.DataFrame(rows,columns=cols),z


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


def sw22_style():
    return '''<style>
    .sw22-banner{padding:22px 26px;background:linear-gradient(115deg,#123e38,#176553);color:#fff;border-radius:16px;margin:8px 0 16px}.sw22-banner h2{color:white;margin:5px 0;font-size:1.8rem}.sw22-banner p{margin:0;color:#dbefe7;font-size:.91rem}.sw22-kicker{font-size:.72rem;letter-spacing:.13em;font-weight:700;color:#b5d9c9}.sw22-photo{height:155px;background:#f6f7f5;border-radius:10px;display:flex;align-items:center;justify-content:center;color:#6d7f78;font-size:12px;overflow:hidden}.sw22-photo img{height:100%;width:100%;object-fit:contain}.sw22-title{font-size:16px;font-weight:700;color:#173d36;line-height:1.35;margin:9px 0 3px;overflow-wrap:anywhere}.sw22-sub{font-size:12px;color:#657873;margin:2px 0 10px}.sw22-pair{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:12px 0}.sw22-pair small{color:#637873;font-size:11px;display:block}.sw22-pair b{font-size:21px;color:#164c3e}.sw22-statline{display:flex;justify-content:space-between;gap:12px;color:#48615a;font-size:12px;margin:6px 0}.sw22-track{height:7px;background:#e7eeeb;border-radius:9px;overflow:hidden;margin:4px 0 10px}.sw22-breadcrumb{font-size:13px;color:#37685a;font-weight:650;margin:8px 0 12px}.sw22-transfer{background:#f0f7f3;border:1px solid #c5ded0;border-radius:12px;padding:16px;margin:8px 0}.sw22-transfer strong{color:#12513c;font-size:17px}.sw22-transfer p{margin:7px 0 0;font-size:13px;color:#35584c}
    .iw-card{border:1px solid #D9E5DF;border-radius:15px;background:white;padding:20px;margin:0 0 16px;color:#1C2D46;min-height:475px;box-shadow:0 2px 5px #1C2D4609}.iw-card hr{border:0;border-top:1px solid #E2E8F0;margin:18px 0}.iw-head{display:flex;gap:15px;min-height:133px;align-items:flex-start}.iw-photo{width:112px;height:140px;flex-shrink:0;border-radius:12px;background:#F4F5F8;display:flex;align-items:center;justify-content:center;overflow:hidden;text-align:center;font-size:11px;color:#63738A}.iw-photo img{width:100%;height:100%;object-fit:contain}.iw-name{font-weight:700;font-size:17px;margin-bottom:4px;line-height:1.3}.iw-info{min-width:0;overflow-wrap:anywhere;line-height:1.5}.iw-muted,.iw-label{font-size:13px;color:#52637C}.iw-status{font-size:11px;font-weight:600;display:inline-block;padding:3px 7px;background:#EDF1F7;border-radius:5px;margin-top:4px}.iw-note{font-size:11px}.iw-three,.iw-two{display:grid;gap:12px;grid-template-columns:repeat(3,minmax(0,1fr))}.iw-two{grid-template-columns:repeat(2,minmax(0,1fr))}.iw-ratios{margin-top:17px;margin-bottom:18px}.iw-big{font-size:28px;font-weight:650;margin:5px 0}.iw-small{font-size:21px;font-weight:650;margin:5px 0}.iw-red{color:#a23b32}.iw-green{color:#296B84}.iw-barlabel{display:flex;justify-content:space-between;font-size:13px;margin:12px 0 4px}.iw-track{height:13px;background:#E9EDF4;border-radius:12px;overflow:hidden}.iw-foot{font-size:12px;color:#62718A;margin-top:12px}@media(max-width:650px){.iw-card{padding:12px}.iw-photo{width:78px;height:98px}.iw-big{font-size:22px}.iw-small{font-size:17px}}
    .sw27-tile{min-width:0;background:white;padding:10px 12px;border-radius:10px;color:#173d36}.sw27-title{height:44px;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}.sw27-code,.sw27-photo-note{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.sw27-photo{height:190px}.sw27-pair{grid-template-columns:repeat(2,minmax(0,1fr));min-height:61px}.sw27-pair small{min-height:28px;line-height:14px}.sw27-pair b{font-size:20px;overflow-wrap:anywhere;line-height:1.2}.sw27-summary{height:28px}.sw27-summary .sw22-statline{margin:0}.sw27-gap{height:24px;font-size:13px;font-weight:650;color:#296b84;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}.sw27-coverage,.sw27-detail{height:36px;font-size:12px;line-height:16px;color:#52675f;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}.sw27-photo-note{font-size:11px;color:#657873;height:18px}.sw27-missing-track{background:repeating-linear-gradient(135deg,#edf1f4,#edf1f4 5px,#dce3e8 5px,#dce3e8 8px)}.sw27-no-bars{height:42px}.sw27-no-bar{height:21px}.sw27-tile .sw22-track{margin:4px 0 10px}.sw27-tile .sw22-statline{font-variant-numeric:tabular-nums;min-width:0}.sw27-tile .sw22-statline span{overflow-wrap:anywhere}.sw27-tile .sw22-pair{margin:8px 0}
    </style>'''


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


def sw22_tile(title,subtitle,m,mode,horizon,photo=None,show_photo=False,photo_note=''):
    def e(v): return escape(str(v),quote=True)
    def bar(x,colour):
        if pd.isna(x): return '<div class="sw22-track sw27-missing-track"></div>'
        width=min(100,max(0,float(x)*100))
        return f'<div class="sw22-track"><div style="height:100%;width:{width:.5f}%;background:{colour}"></div></div>'
    def cell(label,value): return f'<div><small>{e(label)}</small><b title="{e(value)}">{e(value)}</b></div>'
    im=(f'<div class="sw22-photo sw27-photo"><img src="{e(photo)}" alt="Representative product photo"></div>' if photo else '<div class="sw22-photo sw27-photo">Product photo not mapped</div>') if show_photo else ''
    a,p,aa,pp,note=sw26_display(m,mode,horizon)
    actual=mode in SW22_ACTUAL; matched=note=='Matched SKUs only'
    overall=m.get('actual_st',np.nan); basis='Overall actual ST'
    if pd.isna(overall): overall=m.get('reporting_arithmetic_st',np.nan); basis='Reporting ST (incl. exceptions)'
    count=m.get('actual_scope_pairs',m['pairs']); stockline=f'{m["stock_count"]:,}/{count:,} stock readings'
    if mode==SW22_MODES[0]: stockline=f"{count:,} item/store pairs"
    coverage=note; details=stockline; gap=''; summary=''
    if actual:
        va=fmt(a,'pct') if pd.notna(a) else 'N/A'
        vp=fmt(p,'pct') if pd.notna(p) else ('No forecast' if not m.get('forecast_count',0) else 'N/A')
        bars=bar(a,'#296A64')+bar(p,'#9cb5aa')
        summary=f'<div class="sw22-statline"><span>Sold {fmt(m["actual"])}</span><span>Known expected {fmt(m["forecast"]) if pd.notna(m["forecast"]) else "N/A"}</span></div>'
        if pd.notna(a) and pd.notna(p): gap=f'Gap {100*(a-p):+.2f} pp'+(' · matched' if matched else '')
        if matched:
            coverage=f'Matched {m["comparable"]:,}/{count:,} pairs · {fmt(m["paired_sales"])} of {fmt(m["actual"])} sold'
            if pd.notna(overall): details+=f' · {basis}: {fmt(overall,"pct")}'
            if m.get('actual',0)>0 and m.get('paired_sales',0)==0: gap+=' · no net sales in matched set'
        elif pd.isna(p): coverage=(m.get('forecast_missing_detail') or 'No saved forecast for this selection') if not m.get('forecast_count',0) else 'Forecast exists; no valid paired ratio'
        elif note=='Complete comparison': coverage='Complete comparison'
    elif mode==SW22_MODES[3] and horizon=='7': va,vp=fmt(a),fmt(p); bars='<div class="sw27-no-bars"></div>'
    else:
        va=fmt(a,'pct') if pd.notna(a) else 'N/A'; vp=fmt(p) if pd.notna(p) else 'No forecast'; bars=bar(a,'#296A64')+'<div class="sw27-no-bar"></div>'
        if note=='Matched positive-stock SKUs only': coverage=f'{m["comparable"]:,} matched positive-stock SKUs'
    if 'ranking_st' in m:
        rank=m['ranking_st']; rb=m['ranking_supply']
        if pd.notna(rank):
            details=stockline+f' · Supply {fmt(rb)}'+(' · Low-volume sell-out' if actual and rb<SW29_MIN_DESIGN_SUPPLY and np.isclose(rank,1) else ' · Low volume' if rb<SW29_MIN_DESIGN_SUPPLY else '')+(' · Ranking ST '+fmt(rank,'pct') if actual and (pd.isna(a) or not np.isclose(rank,a)) else '')
        elif not (mode==SW22_MODES[3] and horizon=='7'):
            details=stockline+' · Order ST N/A'
    # Consistent row slots, compact labels, and exact values. The full audit is below the gallery.
    return (f'<div class="sw27-tile">{im}<div class="sw22-title sw27-title" title="{e(title)}">{e(title)}</div><div class="sw22-sub sw27-code" title="{e(subtitle)}">{e(subtitle)}</div>'
        f'<div class="sw22-pair sw27-pair">{cell(aa,va)}{cell(pp,vp)}</div>{bars}<div class="sw27-summary">{summary}</div>'
        f'<div class="sw22-statline"><span>{m["items"]:,} SKUs</span><span>Stock {fmt(m["stock"])}</span></div>'
        f'<div class="sw27-gap" title="{e(gap)}">{e(gap) if gap else "&nbsp;"}</div>'
        f'<div class="sw27-coverage" title="{e(coverage)}">{e(coverage)}</div><div class="sw27-detail" title="{e(details)}">{e(details)}</div>'
        +(f'<div class="sw27-photo-note" title="{e(photo_note)}">{e(photo_note or "Photo not mapped")}</div>' if show_photo else '')+'</div>')


def sw26_group_display(d,mode,horizon):
    x=d.copy(); rows=[sw26_display(r,mode,horizon) for r in x.to_dict('records')]
    x['shown_actual_st']=[r[0] for r in rows]; x['shown_expected_st']=[r[1] for r in rows]; x['comparison_basis']=[r[4] for r in rows]
    # Only compare paired values; independent actual reporting ratios are kept separate.
    paired=x.comparison_basis.isin(['Complete comparison','Matched SKUs only','Partial forecast'])
    x['shown_gap']=100*(x.shown_actual_st-x.shown_expected_st).where(paired)
    return x


def sw26_group_chart(st,d,key,title,mode=None):
    x=sw26_group_display(d,mode or SW22_MODES[0],None)
    x=x.loc[x.shown_actual_st.notna()].sort_values('shown_actual_st',ascending=True)
    if x.empty: st.info('No valid paired sell-through ratios for this selection.'); return
    labels=x.store.astype(str)+' · '+x.location_id.astype(str)
    fig=go.Figure()
    for c,n,col in [('shown_actual_st','Actual ST · comparable','#296A64'),('shown_expected_st','Expected ST · comparable','#9aacc0')]:
        fig.add_bar(y=labels,x=x[c]*100,name=n,orientation='h',marker_color=col,customdata=x[['comparison_basis','comparable']].values,hovertemplate='%{y}<br>%{x:.2f}%<br>%{customdata[0]} · %{customdata[1]} SKUs<extra>'+n+'</extra>')
    fig.update_layout(barmode='group',title=title,xaxis_title='Sell-through (%)',yaxis_title=None)
    st.plotly_chart(style(fig,max(280,min(1100,100+45*len(x)))),width="stretch",key=key)


def sw22_page(st,seq,key,n=9):
    import hashlib
    token=key+'_'+hashlib.sha1(repr([x[0] for x in seq]).encode()).hexdigest()[:10]
    pages=max(1,(len(seq)+n-1)//n); p=min(max(1,int(st.session_state.get(token,1))),pages)
    def move(target):
        st.session_state[token]=max(1,min(pages,target))
        website_request_top(st.session_state)
    a,b,c=st.columns([1,2,1]); a.button('Previous',key=token+'_prev',disabled=p==1,on_click=move,args=(p-1,)); b.caption(f'{len(seq):,} results · Page {p} of {pages}'); c.button('Next',key=token+'_next',disabled=p==pages,on_click=move,args=(p+1,))
    return seq[(p-1)*n:p*n]


def sw22_chart(st,d,key,title):
    # Plot the available ratios; missing values remain missing.
    x=d.loc[d.actual_st.notna() | d.expected_st.notna()].copy()
    if x.empty: st.info('No comparable sell-through records for this selection.'); return
    x=x.sort_values('actual_st',ascending=True,na_position='first'); labels=x.store.astype(str)+' · '+x.location_id.astype(str)
    fig=go.Figure()
    for c,n,col in [('actual_st','Actual ST','#296A64'),('expected_st','Expected ST','#9aacc0')]:
        fig.add_bar(y=labels,x=x[c]*100,name=n,orientation='h',marker_color=col,hovertemplate='%{y}<br>%{x:.2f}%<extra>'+n+'</extra>')
    fig.update_layout(barmode='group',title=title,xaxis_title='Sell-through (%)',yaxis_title=None)
    st.plotly_chart(style(fig,max(280,min(1100,100+45*len(x)))),width="stretch",key=key)


def sw22_compare(st,comparison,design_items,item_id,names,run,meta,root):
    c=comparison.loc[comparison.item_id.eq(item_id)&comparison.location_id.ne('__UNALLOCATED__')].copy()
    st.markdown('### Same item across stores')
    st.caption('Compare the exact same Item ID, not just similar designs or other sizes. Both ratios use the same selected stock base at each branch.')
    if 'in_reporting_scope' in c: st.caption('November reporting snapshot; dated stock is shown separately for audit.')
    if c.empty: st.info('No observed or forecasted comparison records for this SKU in the comparison period.')
    c['status']=np.select([c.predicted_units.isna(),c.actual_st.isna()|c.expected_st.isna(),c.actual_units.eq(0),c.gap_pp.gt(5),c.gap_pp.lt(-5)],['Forecast unavailable','Ratio unavailable','Zero net sales','Above expectation','Below expectation'],default='On expectation')
    c=c.sort_values('actual_st',ascending=False,na_position='last')
    sw22_chart(st,c,'sw22_compare_chart','Actual vs expected by branch')
    fields=['store','location_id','actual_units','onhand','predicted_units','actual_st','expected_st','gap_pp','status']
    if 'forecast_reason' in c: fields+=['forecast_reason']
    if 'stock_source' in c: fields+=['stock_source','dated_onhand']
    cfg={col:st.column_config.NumberColumn(label,format='percent') for col,label in [('actual_st','Actual ST'),('expected_st','Expected ST')]}
    cfg.update({'gap_pp':st.column_config.NumberColumn('Gap (pp)',format='%.2f'),'actual_units':'Sold','onhand':'On hand','predicted_units':st.column_config.NumberColumn('Expected units',format='%.2f'),'location_id':'Store ID','store':'Store','status':'Performance','stock_source':'Stock source','dated_onhand':'Nov 30 dated stock'})
    ideas_table88(st,c[fields],hide_index=True,width="stretch",column_config=cfg)
    st.download_button('Download cross-store comparison',c[fields].to_csv(index=False).encode('utf-8-sig'),'sku_cross_store.csv','text/csv',key='sw22_cross_dl')
    # Recommendations always use latest December stock and remaining-month forecast, not historical stock.
    st.markdown('### Inter-store transfer (IST) opportunities')
    st.caption(f"Planning snapshot: {meta['updated_as_of']} · full remaining December · same SKU only. Historical comparison selections do not change this planning date.")
    st.warning('Review only: inventory is a saved historical snapshot, not live transferable stock. Confirm physical/available stock and receipts before executing any recommendation.')
    try:
        if not meta.get('assume_complete_sales_export') or not meta.get('no_net_receipts_scenario'): raise ValueError('Forecast assumptions not supported for this screen.')
        mtd,_=sw22_load(root,run,meta,SW22_MODES[0],None); upd,_=sw22_load(root,run,meta,SW22_MODES[3],'full')
        for frame in (mtd,upd):
            dates=frame.loc[frame['as_of_date'].notna(),'as_of_date'].astype(str)
            if not dates.eq(meta['updated_as_of']).all(): raise ValueError('Mismatched forecast cutoff in saved exports')
        mtd=mtd.loc[mtd.item_id.isin(design_items)]; upd=upd.loc[upd.item_id.isin(design_items)]
        plan,eligible=sw22_ist(mtd,upd)
    except (OSError,ValueError,KeyError) as exc: st.warning('IST planning unavailable: '+str(exc)); return
    st.caption('Rule: recipient has higher actual sell-through and a projected whole-unit shortage; donor has surplus after its own remaining forecast + 25% safety buffer (minimum 1 unit retained). Both must have original forecasts and matching valid latest stock. Closed/non-retail labels are excluded; branch status still requires confirmation. Transfer costs, reservations, lead times and minimum display quantities are not available.')
    picked=plan.loc[plan.item_id.eq(item_id)].copy()
    if picked.empty: st.info('No qualifying transfer candidate under the current rules for this Item ID. Higher sell-through alone is not enough to justify a transfer.');
    else:
        for v in picked.itertuples(index=False):
            src=escape(str(names.get(v.from_store,v.from_store))); dst=escape(str(names.get(v.to_store,v.to_store)))
            st.markdown(f'<div class="sw22-transfer"><strong>{v.units} units · {src} → {dst}</strong><p>Same SKU {escape(str(v.item_id))} · Actual ST {v.from_actual_st:.2%} → {v.to_actual_st:.2%}</p><p>Source stock {fmt(v.from_stock)} → {fmt(v.from_stock_after)} (protected reserve {fmt(v.from_reserve)}) · Destination stock {fmt(v.to_stock)} → {fmt(v.to_stock_after)}</p><p>Remaining predicted sales: source {fmt(v.from_remaining_demand)} · destination {fmt(v.to_remaining_demand)}. Suggested quantity only; manager review required.</p></div>',unsafe_allow_html=True)
    k=eligible.loc[eligible.item_id.eq(item_id)].copy()
    if not k.empty:
        k['store']=k.location_id.map(names).fillna(k.location_id); k=k[['store','location_id','current_stock','remaining_predicted_units','reserve','surplus','need']]
        with st.expander('Why a store can donate or receive stock'):
            ideas_table88(st,k,hide_index=True,width="stretch")
    st.caption(f'{len(eligible.loc[eligible.item_id.eq(item_id)])} branches meet the input checks for this SKU. Missing forecasts or stock cannot be treated as zero.')
    with st.expander(f'All transfer candidates for this design · {len(plan)} routes'):
        if plan.empty: st.write('No qualifying transfers for this design.')
        else:
            p=plan.copy(); p['source']=p.from_store.map(names).fillna(p.from_store); p['destination']=p.to_store.map(names).fillna(p.to_store)
            ideas_table88(st,p[['item_id','source','destination','units','from_stock_after','to_stock_after','uncovered_need_after']],hide_index=True,width="stretch")
            st.download_button('Download design IST review list',p.to_csv(index=False).encode('utf-8-sig'),'design_ist_review.csv','text/csv',key='sw22_ist_dl')
    st.caption('Experimental planning suggestions, not authorized transfers or guaranteed sales uplift. Verify physical and available stock, open orders, pack sizes and transit costs before acting.')


def sw23_navigate(state,store=None,design=None):
    """Move one level or return home, preserving month, filters and list search."""
    state['sw23_nav_store']=store
    state['sw23_nav_design']=design if store is not None else None
    state.pop('sw22_item',None)
    website_request_top(state)


def sw23_search(st,label,placeholder,key):
    """Keep the list query even when a drill-down hides its widget."""
    widget=key+'_widget'
    if widget not in st.session_state:
        st.session_state[widget]=st.session_state.get(key,'')
    def remember(): st.session_state[key]=st.session_state[widget]
    return st.text_input(label,placeholder=placeholder,key=widget,on_change=remember)


def ideas_table88(st,frame,**options):
    """Render a bounded view without changing the original data or widget event."""
    import re, sys
    config=options.get('column_config') or {}
    cols=[]
    for i,col in enumerate(frame.columns):
        entry=config.get(col,{})
        if entry is None:continue
        entry={'label':entry} if isinstance(entry,str) else entry
        kind=entry.get('type_config') or {}
        number=pd.api.types.is_numeric_dtype(frame.dtypes.iloc[i]) and not pd.api.types.is_bool_dtype(frame.dtypes.iloc[i])
        style='num' if number else 'txt'
        if col in ('Rank','Net sales (PKR)'):style+=' accent'
        if col in ('Store','ASP (PKR)'):style+=' strong'
        cols.append((i,entry.get('label') or str(col),kind.get('format'),kind.get('type'),style,entry.get('help') or ''))
    def cell(v,fmt,kind):
        if pd.api.types.is_scalar(v) and pd.isna(v):
            return '<span class="photo-missing88" title="Photo not mapped">—</span>' if kind=='image' else ''
        if kind=='image':
            src=str(v)
            # The approved catalogue stores HTTPS Shopify CDN URLs, not just
            # embedded thumbnails. Keep the same allowlist used on product cards.
            if valid_image_url(src) or re.fullmatch(r'data:image/(?:jpeg|jpg|png|webp|gif);base64,[A-Za-z0-9+/=]+',src):
                return '<img loading="lazy" width="48" height="48" alt="Product photo" src="'+escape(src,quote=True)+'">'
            return '<span class="photo-missing88" title="Photo not mapped or unsupported image source">—</span>'
        if isinstance(v,(int,float,np.number)) and not isinstance(v,(bool,np.bool_)):
            if fmt=='percent':return f'{v:,.2%}'
            if fmt=='%.2f%%':return f'{v:,.2f}%'
            if fmt=='%.2f':return f'{v:,.2f}'
            if fmt=='%.0f':return f'{v:,.0f}'
            if isinstance(v,(float,np.floating)) and np.isfinite(v) and abs(v)<1e12:
                return f'{v:,.6f}'.rstrip('0').rstrip('.') if v==0 or abs(v)>=1e-6 else str(v)
        return escape(str(v))
    size=50 if any(c[3]=='image' for c in cols) else 100
    start=0
    if len(frame)>size:
        caller=sys._getframe(1)
        path=[]
        while caller and caller.f_code.co_filename==__file__:
            path.append(str(caller.f_lineno))
            caller=caller.f_back
        key='tbl88_'+('_'.join(path))+'_'+str(options.get('key',''))+'_'+str(len(frame))
        start=st.selectbox('Rows',range(0,len(frame),size),format_func=lambda n:f'{n+1:,}–{min(len(frame),n+size):,} of {len(frame):,}',key=key)
    head=''.join(f'<th scope="col" class="{style}" title="{escape(str(helptext))}">{escape(str(label))}</th>' for i,label,fmt,kind,style,helptext in cols)
    rows=[]
    for row in frame.iloc[start:start+size].itertuples(index=False,name=None):
        rows.append('<tr>'+''.join(f'<td class="{style}">{cell(row[i],fmt,kind)}</td>' for i,label,fmt,kind,style,helptext in cols)+'</tr>')
    if not rows:rows.append(f'<tr><td colspan="{max(1,len(cols))}">No rows to display</td></tr>')
    height=options.get('height',510)
    height=max(165,min(750,height)) if isinstance(height,int) else 510
    css="""<style>
    .ideas88{border:1px solid #c6ddf1;border-radius:16px;overflow:hidden;box-shadow:0 4px 14px #163e6810;background:white;margin:4px 0 8px}
    .ideas88 .scroll88{overflow:auto;scrollbar-color:#97b8d9 #eef7ff}
    .ideas88 .scroll88:focus-visible{outline:3px solid #4194d6;outline-offset:-3px}
    .ideas88 table.sales88{width:100%;border:0;border-spacing:0;border-collapse:separate;margin:0;font-size:14px;line-height:20px;font-variant-numeric:tabular-nums}
    .ideas88 table.sales88 :is(td,th){padding:11px 16px;border:0;text-align:left;vertical-align:middle;white-space:nowrap;color:#193a5a;font-weight:500;background:#fff}
    .ideas88 table.sales88 .num{text-align:right}
    .ideas88 table.sales88 tbody tr:nth-child(even) td{background:#e6f4ff}
    .ideas88 table.sales88 tbody tr:hover td{background:#cce9ff}
    .ideas88 table.sales88 tbody td.accent{color:#115997;font-weight:700}
    .ideas88 table.sales88 tbody td.strong{font-weight:600;color:#123a64}
    .ideas88 table.sales88 thead th{background:#173e69;color:#fff;font-weight:700;position:sticky;top:0;z-index:1;padding-block:14px}
    .ideas88 table.sales88 img{object-fit:contain;border-radius:6px;background:white;display:block;width:48px;height:48px}
    .ideas88 table.sales88 .photo-missing88{display:inline-block;min-width:48px;text-align:center;color:#73889c}
    </style>"""
    markup=(css+f'<div class="ideas88"><div class="scroll88" style="max-height:{height}px" tabindex="0" role="region" aria-label="Results">'
            '<table class="sales88"><thead><tr>'+head+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div></div>')
    if hasattr(st,'html'):st.html(markup)
    else:st.markdown(markup,unsafe_allow_html=True)
    action='Select a row to open details · Search, sort or download' if 'on_select' in options else 'Search, sort or download table'
    with st.expander(action):
        return st.dataframe(frame,**options)


def store87_table(st,frame):
    ideas_table88(st,frame,hide_index=True,width='stretch',height=510,column_config={
        col:st.column_config.NumberColumn(format='%.2f') for col in ('Net sales (PKR)','ASP (PKR)')})


def profiles89(st,root,frame):
    import re
    def clean(v):return re.sub('[^a-z0-9]','',str(v).lower())
    try:
        m=pd.read_csv(root/'data/store_asp/store_profiles.csv',dtype=str,keep_default_na=False,encoding='utf-8-sig')
        ids=m['Store ID'].str.strip().str.upper()
        if ids[ids.ne('')].duplicated().any():raise ValueError('Duplicate store ID')
        lookup=dict(zip(ids,m['Store profile']))
        names={clean(n):v for n,v in zip(m['Workbook store'],m['Store profile']) if n}
    except (OSError,ValueError,KeyError):
        st.warning('Check data/store_asp/store_profiles.csv. Store profiles are unavailable.')
        lookup,names={},{}
    result=frame.copy()
    result['Store profile']=[lookup.get(str(k).strip().upper()) or names.get(clean(n)) or 'Unclassified' for k,n in zip(frame['Store ID'],frame['Store'])]
    return result


def controls89(st,key,asp=False):
    st.markdown("""<style>
    body div[class*="st-key-profile89"] [data-testid="stSelectbox"] [data-baseweb="select"]>div, body [data-testid="stSelectbox"][class*="st-key-profile89"] [data-baseweb="select"]>div{background:#28578b!important;border-color:#28578b!important;border-radius:10px}
    div[class*="st-key-profile89"] [data-baseweb="select"] :is(div,input,svg){color:#fff!important;fill:#fff!important;font-weight:600}
    </style>""",unsafe_allow_html=True)
    left,right=st.columns([1,2])
    profile=left.selectbox('Store profile',['All profiles','Flagship','Tier 1','Tier 2','Tier 3','FO','KIOSK','AGENCY','Unclassified'],key='profile89_'+key)
    limit=right.radio('Show stores',[10,20,30]+([0] if asp else []),format_func=lambda n:f'Top {n}' if n else 'All stores',horizontal=True,key='count89_'+key)
    return profile,limit


def kiosk90(st,root,records):
    try:
        mapping=pd.read_csv(root/'data/store_asp/store_profiles.csv',dtype=str,keep_default_na=False,encoding='utf-8-sig')
        kiosks=mapping.loc[mapping['Store profile'].eq('KIOSK'),['Workbook store','Store ID']].copy()
    except (OSError,ValueError,KeyError):
        st.warning('Check the store profile CSV for kiosk names and IDs.')
        return
    if kiosks.empty:
        st.info('There are no kiosks in the profile file.')
        return
    pairs=records[['location_id','store_name']].drop_duplicates().rename(columns={'location_id':'Store ID','store_name':'Store'})
    matches=profiles89(st,root,pairs)
    matches=matches[matches['Store profile'].eq('KIOSK')]
    def reason(row):
        if row['Store ID'].strip():
            return 'Check period and filters' if row['Store ID'] in set(matches['Store ID']) else 'No matching sales ID in source'
        name=''.join(c for c in row['Workbook store'].lower() if c.isalnum())
        if any(''.join(c for c in str(n).lower() if c.isalnum())==name for n in matches.Store):
            return 'Name matched · check period and filters'
        return 'No matching sales name · confirm store ID'
    kiosks['Sales match']=kiosks.apply(reason,axis=1)
    st.info('No eligible kiosk sales for this selection. Missing sales matches have no ASP.')
    ideas_table88(st,kiosks,hide_index=True,width='stretch')


def clear90(state,keys):
    for key in keys:state.pop(key,None)


def detail89(st,data,store,level,download,eligible_ids):
    dims=['Category','Subcategory']+(['Design'] if level=='Design' else [])
    fields=dims+['Net units','Net sales (PKR)','ASP (PKR)','Status']
    widths=([15,21,19,10,14,11,10] if level=='Design' else [18,24,12,17,14,15])
    combined=store=='__ALL_STORES__'
    local=data.loc[data['Store ID'].isin(eligible_ids) if combined else data['Store ID'].eq(store)]
    if combined:
        st.caption(f'Combined results for {len(eligible_ids)} eligible stores in this selection, including stores beyond the displayed ranking. ASP = total net sales ÷ total net units.')
    available=sorted(local.Category.dropna().unique())
    st.caption('All includes every recorded category for the selected stores and sales period, independent of product filters for ranking. Available here · '+', '.join(available))
    prefix='header89_'+store+'_'
    st.markdown("""<style>
    .st-key-asp89detail{overflow-x:auto;border-radius:15px;background:white;border:1px solid #c6ddf1}
    .st-key-asp89detail [data-testid="stHorizontalBlock"]{background:#173e69;min-width:930px;flex-wrap:nowrap!important;gap:0!important;align-items:center;padding:10px 0}
    .st-key-asp89detail [data-testid="stColumn"]{min-width:0!important;flex-shrink:1!important}
    .st-key-asp89detail [data-testid="stSelectbox"]{padding:0 9px}
    .st-key-asp89detail [data-testid="stWidgetLabel"] p,.st-key-asp89detail .label89{font-size:14px!important;color:white!important;font-weight:700!important}
    .st-key-asp89detail .label89{padding:0 10px;text-align:right}
    .st-key-asp89detail [data-baseweb="select"]>div{background:#28578b!important;border:1px solid #6a93b9!important;border-radius:7px}
    .st-key-asp89detail [data-baseweb="select"] :is(div,input,svg){color:white!important;fill:white!important;font-size:13px!important}
    .detail89{max-height:520px;overflow-y:auto;min-width:930px}
    .detail89 table{table-layout:fixed;width:100%;border-collapse:collapse;margin:0;font-variant-numeric:tabular-nums}
    .detail89 table td{background:white;border:0;padding:11px 10px;text-align:right;color:#193a5a;font-size:14px;overflow-wrap:anywhere}
    .detail89 table td.txt89{text-align:left;font-weight:600}
    .detail89 table td.money89{font-weight:700;color:#115997}
    .detail89 table tr:nth-child(even) td{background:#e6f4ff}
    .detail89 table tr:hover td{background:#cce9ff}
    </style>""",unsafe_allow_html=True)
    with st.container(key='asp89detail'):
        cols=st.columns(widths,gap=None)
        for col,field in zip(cols,fields):
            if field in dims:
                values=['All']+sorted(set(local[field].dropna().unique()) | ({'Bags','Shoes'} if field=='Category' else set()))
                key='header89_'+store+'_'+field
                if st.session_state.get(key,'All') not in values:st.session_state.pop(key,None)
                children=[prefix+k for k in ['Category','Subcategory','Design'][dims.index(field)+1:]]
                pick=col.selectbox(field,values,key=key,on_change=clear90,args=(st.session_state,children))
                if pick!='All':local=local[local[field].eq(pick)]
            else:
                col.markdown('<div class="label89">'+escape(field)+'</div>',unsafe_allow_html=True)
        if local.empty:
            st.info('No transactions for this category in this selection during the selected dates. Try another period or choose All.')
            return
        detail=asp86_summary(local,dims).sort_values('Net units',ascending=False)[fields]
        parts=['<div class="detail89" tabindex="0"><table aria-label="Store ASP breakdown"><colgroup>']
        parts.extend(f'<col style="width:{w}%">' for w in widths)
        parts.append('</colgroup><tbody>')
        for row in detail.itertuples(index=False,name=None):
            parts.append('<tr>')
            for k,v in zip(fields,row):
                money='(PKR)' in k
                value='—' if pd.isna(v) else f'{v:,.2f}' if money else f'{v:,.0f}' if k=='Net units' else escape(str(v))
                cls='txt89' if k in dims else 'money89' if money else ''
                parts.append(f'<td class="{cls}" data-label="{escape(k)}">{value}</td>')
            parts.append('</tr>')
        st.html(''.join(parts)+'</tbody></table></div>')
    with st.expander('Search, sort or download filtered rows'):
        st.dataframe(detail,hide_index=True,width='stretch',column_config={c:st.column_config.NumberColumn(format='%.2f') for c in fields if '(PKR)' in c})
    download(detail.assign(**{'Store ID':'' if combined else store,'Store':'All stores' if combined else local.Store.iloc[0]}),'store_asp_'+('all_stores_' if combined else '')+level.lower())


def store87_rank(tx,scope,retail_only=True):
    tx=sw25_normalize_locations(tx)
    tx['item_id']=tx.item_id.astype(str)
    rows=tx.merge(scope[SW22_KEYS],on=SW22_KEYS,validate='many_to_one')
    rows['Store ID']=rows.location_id
    rows['Store']=rows.store_name.astype('string').str.strip().replace('',pd.NA).groupby(rows.location_id).transform('first').fillna(rows.location_id)
    if retail_only: rows=rows.loc[rows.location_id.str.startswith('IDS') & rows.Store.map(sw25_location_role).eq('Branch / unverified')].copy()
    rows['missing']=~np.isfinite(rows.sales.astype(float)) | ~np.isfinite(rows.qty.astype(float))
    t=asp86_summary(rows,['Store ID','Store'])
    t=t.loc[t.Status.eq('Eligible') & t['Net units'].ge(1)].sort_values(['Net sales (PKR)','Net units','Store ID'],ascending=[False,False,True]).reset_index(drop=True)
    t.insert(0,'Rank',t.index+1)
    return t[['Rank','Store','Store ID','Net sales (PKR)','ASP (PKR)','Net units']]


def store87_match(tx,d):
    if tx.empty or not np.isfinite(tx[['qty','sales']].astype(float)).all().all(): return False
    actual=sw25_normalize_locations(tx).groupby(SW22_KEYS).qty.sum()
    saved=d.set_index(SW22_KEYS).actual_units.fillna(0)
    a,b=actual.align(saved,fill_value=0)
    return np.allclose(a,b,rtol=0,atol=1e-6)


def store87_source(root,load_live,start,end,d):
    dates=pd.date_range(start,end)
    def extract(raw):
        tx=raw.loc[raw.sales_date.between(start,end),SW22_KEYS+['sales_date','store_name','qty','sales']].copy()
        if dates.isin(tx.sales_date).all() and store87_match(tx,d): return tx
    try:
        raw,_,_=load_live()
        tx=extract(raw)
        if tx is not None: return tx,'PostgreSQL'
    except Exception:
        # Keep the saved Store-wise reports available during database outages.
        pass
    path=root/'data'/'store_asp'/'sales_20261101_20261215.csv.gz'
    if path.is_file() and start>=pd.Timestamp('2026-11-01') and end<=pd.Timestamp('2026-12-15'):
        snap=pd.read_csv(path,dtype={'location_id':str,'item_id':str},parse_dates=['sales_date'])
        tx=extract(snap)
        if tx is not None: return tx,'Saved workbook · live data unavailable or unmatched'
    return None,None


def store87_panel(st,root,load_live,d,scope,mode,horizon,meta):
    st.markdown('#### Top stores by net sales')
    profile,n=controls89(st,'sw')
    try:
        if mode==SW22_MODES[0]:
            start,end=pd.Timestamp('2026-12-01'),pd.Timestamp(meta['sales_through']).normalize()
        else:
            start=pd.Timestamp('2026-11-01')
            end=start+pd.Timedelta(days=(30 if horizon=='full' else int(horizon))-1)
        tx,source=store87_source(root,load_live,start,end,d)
        if tx is None:
            st.warning('Sales values are unavailable or do not match the saved store and item quantities. Refresh the sales data for this period to see ASP.')
            return
        table=profiles89(st,root,store87_rank(tx,scope,retail_only=profile=='All profiles'))
        if profile!='All profiles':
            table=table.loc[table['Store profile'].eq(profile)].reset_index(drop=True)
            table['Rank']=table.index+1
        table.insert(3,'Store profile',table.pop('Store profile'))
    except (OSError,KeyError,TypeError,ValueError):
        st.warning('Check the sales file and store identifiers to load the sales ranking.')
        return
    st.caption(f'{start:%d %b} – {end:%d %b %Y} · {source} · ASP = net sales including tax ÷ net units, after returns')
    if table.empty:
        if profile=='KIOSK': kiosk90(st,root,tx)
        else: st.info('No eligible stores for this profile and period.')
        return
    st.caption('All profiles includes retail branches. Selecting a profile includes all matching locations in this report.')
    top=table.head(n)
    store87_table(st,top)
    st.caption(f'Showing {len(top)} of {len(table)} eligible stores · Highest sales value first')
    st.divider()


def storewise_workspace(st,root,photo_sources,thumbnail,multi,load_live):
    import json
    st.markdown(sw22_style(),unsafe_allow_html=True)
    st.markdown('<div class="sw22-banner"><div class="sw22-kicker">MERCHANDISE INTELLIGENCE / STORE NETWORK</div><h2>Store-wise Sell-through Intelligence</h2><p>Store portfolio → photographed designs → individual SKUs → cross-store performance &amp; stock balancing</p></div>',unsafe_allow_html=True)
    base=root/'reports'/'outcome_1'/'storewise_sell_through'/'runs'; run=None; meta=None
    for path in sorted(base.glob('*/manifest.json'),reverse=True):
        try:
            m=json.loads(path.read_text(encoding='utf-8'))
            if m.get('status')=='complete' and m.get('run_id')==path.parent.name: run=path.parent; meta=m; break
        except (OSError,ValueError): continue
    refreshed,rm=latest_dec15_run(root)
    if refreshed is not None:run,meta=refreshed,rm
    if run is None: st.info('Run Notebook 15 through the final export cell first.'); return
    # Independently selected saved runs can otherwise make national/store forecasts disagree.
    horizon_base=root/'reports'/'outcome_1'/'itemwise_sell_through'/'horizon_runs'
    for path in sorted(horizon_base.glob('*/manifest.json'),reverse=True):
        try:
            nm=json.loads(path.read_text(encoding='utf-8'))
            if nm.get('status')!='complete' or nm.get('forecast_level')!='item_id_across_stores' or nm.get('run_id')!=path.parent.name: continue
            if nm.get('model_run_id') and meta.get('model_run_id')!=nm.get('model_run_id'): st.warning('Store forecasts and item-wise forecasts use different saved model runs. Reconcile the run IDs before comparing national and store totals.')
            break
        except (OSError,ValueError): continue
    # Simple month-first controls. All advanced options remain accessible.
    month=st.radio('Month',['November','December'],index=1 if meta.get('refresh_kind')=='dec15_adaptive' else 0,horizontal=True,key='sw32_month')
    with st.expander('More filters & forecast options',expanded=False):
        if month=='December':
            view=st.selectbox('December view',['Actual vs expected','Updated forecast','Original forecast'],key='sw23_dec_view')
            mode={'Actual vs expected':SW22_MODES[0],'Updated forecast':SW22_MODES[3],'Original forecast':SW22_MODES[2]}[view]
        else: mode=SW22_MODES[1]
        periods=['full','30'] if mode==SW22_MODES[3] and meta.get('refresh_kind')=='dec15_adaptive' else ['full','7','15','30']
        horizon=None if mode==SW22_MODES[0] else st.selectbox('Period',periods,format_func=lambda h:'Full month' if h=='full' else 'First '+h+' days',key='sw23_horizon'+('_dec15' if periods==['full','30'] else ''))
        gender,fam=st.columns(2)
        with gender: g=st.selectbox('Gender',['All','Ladies','Gents','Unisex','Other / review'],key='sw23_gender')
        with fam: f=st.selectbox('Products',['All','Shoes','Bags','Other / review'],key='sw23_family')
        if month=='November':
            st.caption('November reporting period: 1–'+('30' if horizon in ('full','30') else str(horizon))+' November 2026')
        else:
            st.caption(f"December sales through {meta['sales_through']} · Inventory through {meta['inventory_through']}")
        if mode in SW22_ACTUAL: st.caption('Actual and expected ST use net sales + stock. Group percentages use summed quantities. Matched ratios are labelled when coverage is incomplete; store rankings use valid stock only, with coverage shown. November month-end uses the fixed reporting snapshot; shorter periods use dated stock.')
        elif mode==SW22_MODES[2]: st.caption('Original forecast as of Nov 30; opening-stock scenario, no additional net receipts.')
        else: st.caption('Updated projection uses observed sales through the saved cutoff plus remaining demand. Remaining ST uses current stock. Actual-only periods are available in the actual vs expected view.')
    period_label=('Through '+meta['updated_as_of']) if mode==SW22_MODES[0] else ('Full month' if horizon=='full' else 'First '+horizon+' days')
    st.caption(f'{mode} · {period_label} · {g if g!="All" else "All genders"} · {f if f!="All" else "All products"}')
    try:
        d,names=sw22_load(root,run,meta,mode,horizon)
        if mode==SW22_MODES[0]: d=dec81_rows(d)
        comparison=d if mode in SW22_ACTUAL else None
        cp=root/'data'/'images'/'itemwise_image_catalogue.csv'; catalogue=itemwise_photo_catalogue(cp) if cp.is_file() else {}
    except (OSError,ValueError,KeyError) as exc: st.error('Unable to load store data: '+str(exc)); return
    if not catalogue: st.warning('Image catalogue missing or empty. Extract the complete V39 package.')
    if mode==SW22_MODES[1] and horizon in ('full','30'):
        st.caption('Inventory basis: saved Power BI reporting snapshot (snapshot date unconfirmed). November sales and stock from the same export; daily November 30 stock retained for audit.')
    elif mode==SW22_MODES[0]: st.caption('December actual ST uses all net sales and 15 December closing stock.')
    elif mode in SW22_ACTUAL: st.caption('Inventory basis: dated period-end stock. Missing records remain unknown.')
    un=d.loc[d.location_id.eq('__UNALLOCATED__')]; d=d.loc[d.location_id.ne('__UNALLOCATED__')].copy()
    if not un.empty: st.caption('Unallocated national forecast units are excluded from store cards and IST: '+fmt(sw22_sum(un['projected_units' if mode==SW22_MODES[3] else 'predicted_units'])))
    scope=d if g=='All' else d.loc[d.gender.eq(g)]
    if f!='All': scope=scope.loc[scope.family.eq(f)]
    if scope.empty:
        st.info('No products match the selected filters. Open More filters & forecast options to change the selection.')
        if st.session_state.get('sw23_nav_store') is not None:
            st.button('← Back to all stores',key='sw23_empty_back',on_click=sw23_navigate,args=(st.session_state,None,None))
        return
    grouped=perf_memo('store_groups81',(mode,horizon,perf_frame_stamp(scope)),lambda:sw22_group(scope,['location_id','store'],mode,horizon)); sort='actual' if mode in SW22_ACTUAL else 'forecast'; grouped=grouped.sort_values(sort,ascending=False,na_position='last')
    chosen=st.session_state.get('sw23_nav_store')
    if chosen is not None and chosen not in grouped.location_id.tolist():
        sw23_navigate(st.session_state,None,None)
        chosen=None
        st.info('The previously selected store has no records for these filters. Showing all matching stores.')
    label=lambda loc: f'{names.get(loc) or loc} · {loc}'
    if chosen is None:
        st.markdown('#### All stores')
        totals=sw22_metrics(scope,mode,horizon); x=st.columns(4)
        x[0].metric('Stores in selection',f'{scope.location_id.nunique():,}'); x[1].metric('Observed stock',fmt(totals['stock'])); x[2].metric('Recorded units' if mode in SW22_ACTUAL else 'Projected / expected units',fmt(totals['actual'] if mode in SW22_ACTUAL else totals['forecast'])); shown=sw26_display(totals,mode,horizon)
        overall=totals.get('actual_st',np.nan)
        if pd.isna(overall): overall=totals.get('reporting_arithmetic_st',np.nan)
        if mode in SW22_ACTUAL and pd.notna(overall): x[3].metric('Overall reporting ST' if pd.isna(totals['actual_st']) else 'Actual sell-through',fmt(overall,'pct'))
        elif mode==SW22_MODES[3] and horizon=='7': x[3].metric('Stock at cutoff',fmt(totals['stock']))
        else: x[3].metric(shown[2],fmt(shown[0],'pct'))
        if mode in SW22_ACTUAL and pd.notna(shown[1]):
            a,b,c=st.columns(3); a.metric(shown[2],fmt(shown[0],'pct')); b.metric(shown[3],fmt(shown[1],'pct')); c.metric('Comparable gap',f'{100*(shown[0]-shown[1]):+.2f} pp')
            if mode==SW22_MODES[0]: st.caption(f'{shown[4]} · {totals["forecast_count"]:,} of {totals["pairs"]:,} pairs have forecasts. Actual ST includes all net units.')
            else: st.caption(f'{shown[4]} · {totals["comparable"]:,} SKU-store pairs · {fmt(totals["paired_sales"])} comparable recorded units of {fmt(totals["actual"])} total.')
        if mode in SW22_ACTUAL and pd.isna(totals['actual_st']) and pd.notna(totals.get('reporting_arithmetic_st',np.nan)):
            st.caption('Existing Power BI arithmetic: '+fmt(totals['reporting_arithmetic_st'],'pct')+' · includes '+str(totals['missing_or_invalid_stock'])+' stock/identity exceptions; not used as the ranking ratio.')
        if mode in SW22_ACTUAL: store87_panel(st,root,load_live,d,scope,mode,horizon,meta)
        sw25_rank_panel(st,grouped,mode,horizon,'stores','sw25_store_'+mode+'_'+str(horizon))
        query=sw23_search(st,'Find store','Search by store name or ID','sw23_store_search').strip().casefold(); seq=[(r.location_id,r) for r in grouped.itertuples(index=False) if query in str(r.store).casefold() or query in r.location_id.casefold()]
        def open_store(loc): sw23_navigate(st.session_state,loc,None)
        page_rows=sw22_page(st,seq,'sw22_stores',n=6)
        positions={loc:i for i,(loc,_) in enumerate(seq,1)}
        for loc,r in page_rows:
            with st.container(border=True):
                st.markdown(sw33_store_card(r.store,loc,r._asdict(),mode,horizon,positions[loc]),unsafe_allow_html=True)
                details,action=st.columns([3,1],vertical_alignment='center')
                with details: st.markdown(sw38_store_footer(r._asdict(),mode,horizon),unsafe_allow_html=True)
                with action: st.button('Explore designs →',key='sw22_open_'+loc,type='primary',on_click=open_store,args=(loc,),width="stretch")
        with st.expander('Complete store register · data quality'):
            if mode in SW22_ACTUAL:
                shown_register=sw26_group_display(grouped,mode,horizon)
                ideas_table88(st,shown_register[['store','location_id','shown_actual_st','shown_expected_st','shown_gap','comparison_basis','comparable','missing_or_invalid_stock','outside_scope','paired_supply']],hide_index=True,width="stretch",column_config={c:st.column_config.NumberColumn(c,format='percent') for c in ['shown_actual_st','shown_expected_st']})
            ideas_table88(st,grouped[['store','location_id','items','stock','actual','forecast','actual_st','expected_st','comparable','gap','supply']],hide_index=True,width="stretch",column_config={c:st.column_config.NumberColumn(c,format='percent') for c in ['actual_st','expected_st']})
        st.caption('All stores with records in the selected period are available. Stores with no observed stock, sales or allocated forecast in this selection are not assumed active. November month-end totals use reporting-snapshot pairs only; out-of-scope forecasts remain visible in individual cards. Matched ratios are labelled; store rankings use valid stock only and show coverage.')
        return
    local=scope.loc[scope.location_id.eq(chosen)].copy()
    local['group_key']=local.design_key.where(local.design_key.ne(''),'Unknown design · '+local.item_id)
    groups={str(k):v for k,v in local.groupby('group_key',sort=True)}
    labels={k:f'{k} · {v.product_name.iloc[0] or "Unnamed product"} ({v.item_id.nunique()} SKUs)' for k,v in groups.items()}
    design=st.session_state.get('sw23_nav_design')
    if design is not None and design not in groups:
        sw23_navigate(st.session_state,chosen,None)
        design=None
        st.info('The selected design has no records for these filters. Showing the available designs.')
    # Navigation is stored independently of widgets, so hidden controls cannot reset it.
    if design is None:
        st.button('← Back to all stores',key='sw23_back_stores',on_click=sw23_navigate,args=(st.session_state,None,None))
    else:
        back,home=st.columns([1,1])
        back.button('← Back to designs',key='sw23_back_designs',on_click=sw23_navigate,args=(st.session_state,chosen,None),width="stretch")
        home.button('All stores',key='sw23_home',on_click=sw23_navigate,args=(st.session_state,None,None),width="stretch")
    trail='All stores / '+label(chosen)+(' / '+design if design is not None else '')
    st.markdown('<div class="sw22-breadcrumb">'+escape(trail)+'</div>',unsafe_allow_html=True)
    sources=photo_sources()
    def photo(v): return storewise_photo(v,sources,catalogue,thumbnail)
    def rep(g):
        for v in g.sort_values('item_id').itertuples(index=False):
            src,note=photo(v)
            if src: return src,f'Representative SKU {v.item_id} · {v.invent_color}'+(' · '+note if note else '')
        return None,'Photo not mapped'
    if design is None:
        st.markdown('#### Designs at '+label(chosen))
        dg=perf_memo('store_design_groups81',(mode,horizon,perf_frame_stamp(local)),lambda:sw22_group(local,['group_key'],mode,horizon))
        dg['design_label']=dg.group_key.map(labels)
        dg=sw28_design_order(dg,mode,horizon)
        if mode==SW22_MODES[3] and horizon=='7':
            dg=dg.sort_values(['forecast','group_key'],ascending=[False,True],na_position='last',kind='stable')
            st.caption('Ordered by recorded first 7 days; no updated sell-through for this elapsed period.')
        else:
            st.caption('Meaningful-volume designs first (supply ≥10 units), prioritizing valid actual/expected comparisons where available. Then smaller selling designs, zero sales and unavailable ratios. Small sell-outs retain their true 100%.')
        query=sw23_search(st,'Find design','Design code or name','sw23_design_search_'+chosen).strip().casefold()
        seq=[(k,groups[k]) for k in dg.group_key if query in labels[k].casefold() or any(groups[k].item_id.str.contains(query,regex=False))]
        metric_map=dg.set_index('group_key').to_dict('index')
        def open_design(k): sw23_navigate(st.session_state,chosen,k)
        for i,(k,v) in enumerate(sw22_page(st,seq,'sw22_designs_'+chosen,n=9)):
            if i%3==0: cols=st.columns(3)
            with cols[i%3]:
                with st.container(border=True):
                    src,note=rep(v); st.markdown(sw22_tile(v.product_name.iloc[0] or k,k,metric_map[k],mode,horizon,src,True,note),unsafe_allow_html=True)
                    st.button('Explore items →',key='sw22_des_'+str(i),type='primary',on_click=open_design,args=(k,),width="stretch")
        st.caption('No forecast = no saved prediction for the selected store/design and period. N/A = a valid ratio could not be calculated. Striped bars indicate unavailable values, not zero sales.')
        with st.expander('Design register · coverage and calculation details'):
            if mode in SW22_ACTUAL:
                audit=sw26_group_display(dg,mode,horizon)
                ideas_table88(st,audit[['group_key','design_label','actual','forecast','stock','shown_actual_st','shown_expected_st','shown_gap','comparison_basis','comparable','actual_scope_pairs','paired_sales','paired_supply','missing_or_invalid_stock','outside_scope']],hide_index=True,width="stretch",column_config={c:st.column_config.NumberColumn(c,format='percent') for c in ['shown_actual_st','shown_expected_st']})
            else:
                ideas_table88(st,dg[['group_key','design_label','forecast','stock','expected_st','comparable','pairs']],hide_index=True,width="stretch",column_config={'expected_st':st.column_config.NumberColumn('Complete expected ST',format='percent')})
        return
    items=groups[design].copy(); metrics=sw22_metrics(items,mode,horizon)
    st.markdown('#### Design overview & SKU performance')
    a,b=st.columns([1,3]); src,note=rep(items)
    with a:
        if src: st.markdown(f'<div class="sw22-photo" style="height:190px"><img src="{escape(src,quote=True)}" alt="Representative product photograph"></div>',unsafe_allow_html=True)
        else: st.caption('Photo not mapped')
        st.caption(note)
    with b:
        st.markdown(sw22_tile(items.product_name.iloc[0] or design,design+' · '+label(chosen),metrics,mode,horizon),unsafe_allow_html=True)
        st.caption('Actual and expected headline comparisons use the same SKU supply base. Matched-only figures are labelled; ratios use summed quantities, not average percentages. N/A means no valid ratio; No forecast means no saved forecast in this reporting scope.')
        if mode in SW22_ACTUAL:
            with st.expander('Coverage & data quality'):
                st.caption(f"Comparable sales: {fmt(metrics['paired_sales'])} of {fmt(metrics['actual'])} units · Comparable expected: {fmt(metrics['paired_forecast'])} · Comparable supply: {fmt(metrics['paired_supply'])}")
                st.caption(f"Invalid or unknown stock / identity: {metrics['missing_or_invalid_stock']} · Outside reporting scope: {metrics['outside_scope']}")
    if mode in SW22_ACTUAL:
        valid=items.actual_st.notna()&items.expected_st.notna(); status=np.select([~valid,items.actual_units.eq(0),items.gap_pp.gt(5),items.gap_pp.lt(-5)],['Unavailable','Zero net sales','Above expectation','Below expectation'],default='On expectation'); cnt=pd.Series(status).value_counts().rename_axis('Status').reset_index(name='SKUs'); l,r=st.columns([1,2])
        with l: st.plotly_chart(style(px.pie(cnt,names='Status',values='SKUs',hole=.65,color='Status',color_discrete_map={'Above expectation':'#296A64','On expectation':'#9bc3a4','Below expectation':'#c56764','Unavailable':'#a6b1bc','Zero net sales':'#d5a34d'},title='Variant performance'),300),width="stretch",key='sw22_mix')
        with r:
            dd=items[['item_id','invent_color','invent_size','actual_units','onhand','predicted_units','actual_st','expected_st','gap_pp']].copy(); dd['status']=status
            if 'forecast_reason' in items: dd['forecast_reason']=items.forecast_reason
            if 'stock_source' in items:
                dd['stock_source']=items.stock_source; dd['dated_onhand']=items.dated_onhand
            ideas_table88(st,dd,hide_index=True,width="stretch",column_config={'actual_st':st.column_config.NumberColumn('Actual ST',format='percent'),'expected_st':st.column_config.NumberColumn('Expected ST',format='percent'),'gap_pp':st.column_config.NumberColumn('Gap (pp)',format='%.2f'),'item_id':'Item ID','invent_color':'Colour','invent_size':'Size','actual_units':'Sold','onhand':'On hand','predicted_units':st.column_config.NumberColumn('Expected units',format='%.2f'),'status':'Status','forecast_reason':'Forecast coverage','stock_source':'Stock source','dated_onhand':'Nov 30 dated stock'})
    else:
        st.caption('Forecast view. Actual vs expected for each item is available in the cross-store panel below using December performance to date.')
    options=items.item_id.tolist()
    if st.session_state.get('sw22_item') not in options: st.session_state['sw22_item']=options[0]
    def item_label(sku):
        v=items.loc[items.item_id.eq(sku)].iloc[0]; size=str(v.invent_size); return f'{sku} · {v.invent_color}'+(' · Size '+size if size.casefold() not in ('','none','nan') else '')
    item=st.selectbox('Compare a specific Item ID across all stores',options,format_func=item_label,key='sw22_item')
    v=items.loc[items.item_id.eq(item)].iloc[0]; src,note=photo(v)
    l,r=st.columns([1,2]);
    with l: st.markdown(storewise_card(next(items.loc[items.item_id.eq(item)].itertuples(index=False)),mode,horizon,meta['updated_as_of'],src,note),unsafe_allow_html=True)
    with r:
        st.caption('Comparison basis: '+(mode if mode in SW22_ACTUAL else 'December performance to date'))
        sw22_compare(st,comparison if comparison is not None else dec81_rows(sw22_load(root,run,meta,SW22_MODES[0],None)[0]),options,item,names,run,meta,root)
    st.markdown('#### All variants in this store')
    seq=list(zip(items.item_id,items.itertuples(index=False)))
    for i,(sku,v) in enumerate(sw22_page(st,seq,'sw22_variants_'+chosen+'_'+design,n=6)):
        if i%2==0: cols=st.columns(2)
        with cols[i%2]:
            src,note=photo(v); st.markdown(storewise_card(v,mode,horizon,meta['updated_as_of'],src,note),unsafe_allow_html=True)
    st.download_button('Download selected store design',items.to_csv(index=False).encode('utf-8-sig'),'store_design_skus.csv','text/csv',key='sw22_design_dl')
    with st.expander('Forecast methodology & validation'):
        st.caption('Store forecasts are allocated from national SKU forecasts. Original forecasts and rolling updates are experimental. No separate store-level trained model or confirmed receipt plan. IST rules are provisional and do not estimate causal uplift.')
        try: ideas_table88(st,pd.read_csv(run/'diagnostic_metrics.csv'),hide_index=True,width="stretch")
        except OSError: st.caption('Diagnostic file unavailable.')




# Website shell. These helpers do not modify model outputs or stock calculations.
# V71 campaign-only presentation and navigation. Uses the same immutable V70
# model reports; grouping is at product-attribute and store grain, never SKU.
C71_CATEGORY = ['family','subcategory','detail_subcategory']
C71_VARIANT = C71_CATEGORY+['gender','color','size']
C71_STORE = ['location_id']
C72_DESIGN = ['family','design']
C72_GROUP = ['location_id','season','family','gender','subcategory','detail_subcategory','color','size']
C71_LABELS = {'family':'Product family','subcategory':'Subcategory','detail_subcategory':'Product type',
              'gender':'Gender','color':'Colour','size':'Size','location_id':'Store ID','store_name':'Store','design':'Design code'}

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


def campaign73_workspace(st,root,photo_sources=None,thumbnail=None,year_end_only=False):
    """Seasons -> campaigns -> attribute groups / stores -> attribute combinations.
    Demand planning stays within the same campaign model and selected scope."""
    import json, subprocess, sys, hashlib, re
    from pathlib import Path
    ui='c74_yearend' if year_end_only else 'c74_main'
    navkey=ui+'_nav'
    epochkey=ui+'_epoch'
    runs=root/'reports'/'campaign_seasonality'/'v70_runs'
    choices=[]
    for p in sorted(runs.glob('campaign_model_*'),reverse=True):
        try:
            m=json.loads((p/'manifest.json').read_text(encoding='utf-8'))
            if m['version']==70 and all((p/f).is_file() for f in ['catalog.csv','events.csv','season_overview.csv','event_coverage.csv','validation_all.csv']):choices.append((p,m))
        except (OSError,ValueError,KeyError):continue
    if not choices:
        st.error('Trained campaign reports are missing. Extract the complete V77 ZIP into your project root.')
        return
    names={p.name:(p,m) for p,m in choices}
    @st.cache_data(show_spinner=False,max_entries=6)
    def read_catalog(folder):
        p=Path(folder)
        return tuple(pd.read_csv(p/f,keep_default_na=False) for f in ['catalog.csv','events.csv','season_overview.csv','event_coverage.csv','validation_all.csv'])
    @st.cache_data(show_spinner=False,max_entries=8)
    def read_campaign(folder,code):
        p=Path(folder)/code
        fields={k:str for k in C71_VARIANT+['location_id','store_name','season','event_id']}
        hist=pd.read_csv(p/'historical.csv.gz',dtype=fields,keep_default_na=False)
        fore=pd.read_csv(p/'forecast.csv.gz',dtype=fields,keep_default_na=False)
        val=pd.read_csv(p/'validation.csv',keep_default_na=False)
        daily=pd.read_csv(p/'daily_actual.csv.gz',dtype=fields,keep_default_na=False,parse_dates=['sales_date'])
        for c in ['actual_units','matched_sales','matched_abs','absolute_sales','closing_onhand','stock_keys']:
            hist[c]=pd.to_numeric(hist[c],errors='coerce')
        for c in fore.columns:
            if c.startswith(('expected_','gap_')) or c=='recorded_physical_stock':
                fore[c]=pd.to_numeric(fore[c],errors='coerce')
        daily['net_units']=pd.to_numeric(daily.net_units,errors='coerce')
        return hist,fore,val,daily
    @st.cache_data(show_spinner=False,max_entries=4)
    def read_photo_products(path,mtime):
        pp=pd.read_csv(path,dtype=str,keep_default_na=False)
        cols={'ITEMID':'item_id','Season':'season','Sub-Category':'gender','Sub-Category -1':'family','Sub-Category -2':'subcategory','Sub-Category -3':'detail_subcategory','COLOR':'color','SIZE':'size','PRODUCTSEARCHNAME':'design','PRODUCTNAME':'product_name'}
        pp=pp.rename(columns=cols)[list(cols.values())].copy()
        for col in pp:pp[col]=pp[col].str.strip().replace('','Not provided')
        return pp[pp.season.isin(['Summer','Winter','Regular']) & pp.family.isin(['Shoes','Bags'])]
    def token(*v):return hashlib.sha256(repr(v).encode()).hexdigest()[:14]
    def n(v):return pd.to_numeric(v,errors='coerce')
    def fmt(v,suffix=''):
        v=n(v)
        if pd.isna(v):return '—'
        return f'{v:,.2f}'.rstrip('0').rstrip('.')+suffix
    def pct(v):
        v=n(v);return '—' if pd.isna(v) else f'{v:.2f}%'
    def date(v):
        try:return pd.Timestamp(v).strftime('%d %b %Y')
        except (ValueError,TypeError):return str(v)
    def e(v):return escape(str(v))
    def pr(v):return fmt(v,' d')
    def photo_html(photo):
        if photo is None:return ''
        image,note=photo
        if image:return f'<div class="c72-photo"><img loading="lazy" src="{escape(str(image),quote=True)}" alt="{escape(note,quote=True)}"></div>'
        return '<div class="c72-photo c72-no-photo">Photo unavailable</div>'
    def card(title,meta,actual,projected,actual_units,expected_units,extra='',status='',photo=None):
        def bar(label,v,color):
            k=n(v);width=0 if pd.isna(k) else max(0,min(float(k),100))
            return f'<div class="c71-barlabel"><span>{label}</span><b>{pct(k)}</b></div><div class="c71-track"><div style="width:{width:.3f}%;background:{color}"></div></div>'
        pill=f'<div class="c71-status">{e(status)}</div>' if status else ''
        numbers=(f'<div class="c71-numbers"><div><span>Historical actual ST</span><strong>{pct(actual)}</strong><span>{fmt(actual_units)} net units</span></div><div><span>Expected ST · forecast</span><strong>{pct(projected)}</strong><span>{fmt(expected_units)} forecast units</span></div></div>' if photo is not None else f'<div class="c71-numbers"><div><span>Historical sales</span><strong>{fmt(actual_units)}</strong></div><div><span>Forecast sales</span><strong>{fmt(expected_units)}</strong></div></div>')
        return f'''<div class="c71-card"><div class="c71-cardhead">{photo_html(photo)}<div class="c72-heading"><div class="c71-label">{e(meta)}</div><h3>{e(title)}</h3></div>{pill}</div>
        {numbers}
        {bar('Actual ST',actual,'#296A64')}{bar('Projected ST · snapshot',projected,'#385B8B')}
        {f'<div class="c71-foot">{e(extra)}</div>' if extra else ''}</div>'''
    def demand_card(title,meta,r,horizon,photo=None):
        return f'''<div class="c71-card"><div class="c71-cardhead">{photo_html(photo)}<div class="c72-heading"><div class="c71-label">{e(meta)}</div><h3>{e(title)}</h3></div><div class="c71-status">{e(r.status)}</div></div>
        <div class="c71-numbers"><div><span>{horizon}-day forecast sales</span><strong>{fmt(r.expected_units)}</strong></div><div><span>Additional stock gap</span><strong>{fmt(r.stock_gap)}</strong></div>
        <div><span>Recorded on hand</span><strong>{fmt(r.recorded_physical_stock)}</strong></div><div><span>Stock coverage days</span><strong>{pr(r.coverage_days)}</strong></div></div>
        <div class="c71-foot">Demand covered by stock: {pct(r.stock_coverage)} · Daily demand: {fmt(r.daily_sales)} units</div></div>'''
    st.markdown('''<style>
.c73-comparison{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:2px 0 12px}
.c73-period{background:#fff;border:1px solid #dce5f0;border-top:4px solid #628c82;border-radius:13px;padding:15px;min-width:0;color:#173257}
.c73-period.c73-forecast{border-top-color:#385b8b;background:#eef4fb}
.c73-period-title{font-size:15px;font-weight:700;color:#173257}.c73-period-date{font-size:12px;color:#59718b;line-height:1.5;min-height:32px;margin:2px 0 9px}
.c73-period-st{font-size:29px;font-weight:750;line-height:1.25;color:#173257}.c73-period-units{font-size:22px;font-weight:700;line-height:1.25;margin-top:9px}.c73-period span{font-size:12px;color:#60748a}
.c73-compact{gap:7px;margin:12px 0 0}.c73-compact .c73-period{padding:9px 7px;border-radius:9px}.c73-compact .c73-period-st{font-size:20px}.c73-compact .c73-period-units{font-size:17px}.c73-compact .c73-period-title{font-size:12px}.c73-compact .c73-period-date{min-height:17px;margin:0 0 4px}.c73-compact .c73-period span{font-size:10px}
@media(max-width:650px){.c73-comparison:not(.c73-compact){grid-template-columns:1fr}.c73-compact{grid-template-columns:repeat(3,minmax(0,1fr))}.c73-compact .c73-period-st{font-size:16px}.c73-compact .c73-period-units{font-size:13px}}
.c71-card{background:#fff;border:1px solid #dce5f0;border-radius:16px;padding:19px 20px 17px;min-width:0;box-shadow:0 4px 16px rgba(23,43,74,.045)}
.c72-photo{flex:0 0 124px;height:151px;border:1px solid #e1e8f0;border-radius:12px;background:#f4f6f9;overflow:hidden;display:flex;align-items:center;justify-content:center}
.c72-photo img{width:100%;height:100%;object-fit:contain}.c72-no-photo{font-size:12px;color:#6e8195;text-align:center;padding:10px}.c72-heading{flex:1;min-width:0}
.c71-cardhead{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;min-height:66px}
.c71-label{font-size:11px;letter-spacing:.075em;font-weight:650;color:#75869b;line-height:1.5}
.c71-card h3{font-size:21px;line-height:1.2;color:#173257;margin:6px 0 12px;overflow-wrap:anywhere}
.c71-status{font-size:11px;font-weight:650;background:#edf3fb;color:#385b8b;border-radius:7px;padding:6px 9px;max-width:43%;text-align:center}
.c71-numbers{display:grid;grid-template-columns:1fr 1fr;gap:10px;border-top:1px solid #e7edf4;padding:13px 0 10px}
.c71-numbers>div{background:#f5f8fc;border-radius:9px;padding:10px 12px;min-width:0}
.c71-numbers span,.c71-stat span{font-size:12px;display:block;color:#60748a}
.c71-numbers strong{font-size:25px;color:#173257;line-height:1.3;display:block;margin-top:3px;overflow-wrap:anywhere}
.c71-barlabel{display:flex;justify-content:space-between;font-size:12px;gap:6px;color:#526980;margin:9px 0 5px}.c71-barlabel b{color:#173257}
.c71-track{height:9px;background:#e5ebf2;overflow:hidden;border-radius:9px}.c71-track>div{height:9px;border-radius:9px}
.c71-foot{margin:15px 0 0;color:#60748a;border-top:1px solid #e7edf4;padding-top:11px;font-size:12px;line-height:1.5}
.c71-season{min-height:155px;padding:22px 20px;border-radius:16px;background:white;border:1px solid #dce5f0;border-top:5px solid var(--accent);box-shadow:0 4px 16px rgba(23,43,74,.04)}
.c71-season h3{font-size:27px;margin:0 0 14px;color:#173257}.c71-season p{margin:4px 0;color:#61758b;font-size:13px}.c71-season strong{color:#173257;font-size:25px}
.c71-wf{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin:8px 0 14px;color:#385b8b}.c71-wf span{padding:9px 13px;border-radius:8px;background:#eaf0f9;font-weight:650;font-size:13px}
@media(max-width:650px){.c71-cardhead{min-height:0;flex-wrap:wrap}.c71-status{max-width:100%}.c71-card{padding:13px}.c71-numbers strong{font-size:21px}}
</style>''',unsafe_allow_html=True)
    with st.expander('Model & data refresh',expanded=False):
        pick=st.selectbox('Trained model run',list(names),format_func=lambda x:names[x][1]['as_of']+' | '+x,key=ui+'_run')
        st.caption('The saved model is already trained. Refresh only when reconciled data is available.')
        proc=st.session_state.get('c70_training_proc')
        alive=proc is not None and proc.poll() is None
        if proc is not None:
            if alive:st.info('Training runs in the background; saved reports remain available.')
            elif proc.returncode==0:st.success('Training completed. Choose the new model run above.')
            else:st.error('Training stopped with an error. Existing reports are unchanged.')
        if st.button('Train & validate from database',type='primary',disabled=alive,key=ui+'_train'):
            script=root/'scripts'/'train_campaign_seasonality_v70.py';logdir=root/'reports'/'campaign_seasonality';logdir.mkdir(parents=True,exist_ok=True)
            with (logdir/'v70_training.log').open('w',encoding='utf-8') as log:
                st.session_state['c70_training_proc']=subprocess.Popen([sys.executable,'-u',str(script)],cwd=root,stdout=log,stderr=subprocess.STDOUT)
            st.rerun()
        log=root/'reports'/'campaign_seasonality'/'v70_training.log'
        if log.is_file():
            with log.open('rb') as fh:
                fh.seek(max(0,log.stat().st_size-12000));tail=fh.read().decode('utf-8',errors='replace')
            st.code('\n'.join(tail.splitlines()[-20:]),language='text')
            st.button('Check training status',key=ui+'_poll')
    path,manifest=names[pick]
    try:catalog,events,overview,audit,validation=read_catalog(str(path))
    except Exception as ex:st.error('Unable to load campaign reports: '+str(ex));return
    catalog=catalog[catalog.phase.eq('Main')].copy()
    year_end_key='Year-End Sale | Main'
    catalog=catalog[catalog.campaign_key.eq(year_end_key) if year_end_only else catalog.campaign_key.ne(year_end_key)].copy()
    allowed=set(catalog.campaign_key)
    events=events[events.campaign_key.isin(allowed)].copy()
    overview=overview[overview.campaign_key.isin(allowed)].copy()
    audit=audit[audit.campaign_key.isin(allowed)].copy()
    validation=validation[validation.campaign_key.isin(allowed)].copy()
    if catalog.empty:
        st.info('No Main campaign report exists for this selection.');return
    for c in ['actual_units','actual_st_pct','stock_match_pct','actual_covered_days','days','stock_keys']+[f'{p}_{h}' for p in ['expected','gap','expected_st'] for h in [15,18,30]]:
        overview[c]=n(overview[c])
    nav=st.session_state.get(navkey,{})
    if year_end_only:
        selected_season=st.radio('Product season',['All seasons','Summer','Winter','Regular'],horizontal=True,key=ui+'_season')
        if nav.get('run')!=pick or nav.get('season')!=selected_season or nav.get('campaign')!=year_end_key:
            nav={'run':pick,'season':selected_season,'campaign':year_end_key,'trail':[]}
            st.session_state[navkey]=nav
    elif nav.get('run')!=pick or (nav.get('campaign') and nav.get('campaign') not in allowed):
        nav={'run':pick,'season':None,'campaign':None,'trail':[]}
        st.session_state[navkey]=nav
    season=nav.get('season');campaign=nav.get('campaign');trail=list(nav.get('trail',[]))
    def move(season=None,campaign=None,trail=None):
        st.session_state[navkey]={'run':pick,'season':season,'campaign':campaign,'trail':list(trail or [])}
        st.session_state[epochkey]=st.session_state.get(epochkey,0)+1
        website_request_top(st.session_state);st.rerun()
    def push(kind,values):move(season,campaign,trail+[(kind,tuple(values))])
    def order80(rows,kind,default,labels,key):
        options=[default,'Top performing '+kind,'Least performing '+kind]
        state=key+'_order80'
        def reset_position():
            for k in list(st.session_state):
                if k.startswith('c74_navpage_') and not k.endswith(('_next','_prev')):
                    st.session_state.pop(k,None)
        selected=st.selectbox('Sort '+kind,options,key=state,on_change=reset_position)
        if selected==default:return rows,selected
        low=selected==options[2]
        caption='Latest Main edition per campaign. Durations differ, so longer sales have more time to sell stock.' if kind=='campaigns' else ('Based on 2025/26 actuals.' if year_end_only else 'Based on the selected historical edition.')
        st.caption('Ranked by actual sell-through, '+('lowest' if low else 'highest')+' first. '+caption+' Ties favour more net units. Missing rates appear last without a rank.')
        ordered=rows.sort_values(['actual_st','actual_units']+labels,ascending=[low,False]+[True]*len(labels),na_position='last',kind='stable').copy()
        ordered['position80']=pd.array(range(1,len(ordered)+1),dtype='Int64')
        ordered.loc[ordered.actual_st.isna(),'position80']=pd.NA
        return ordered,selected
    def badge80(row):
        pos=row.get('position80')
        if pos is None:return ''
        return '<span class="rank80">'+('Unranked' if pd.isna(pos) else '#'+str(int(pos)))+'</span> '
    def page(items,key,limit=8):
        if not len(items):return items
        count=(len(items)+limit-1)//limit
        if count==1:return items
        position='c74_navpage_'+token(key,count)
        p=max(1,min(count,int(st.session_state.get(position,1))))
        def change_page(number):
            st.session_state[position]=max(1,min(count,number))
        info,prev,nxt=st.columns([3,1.3,1.3],vertical_alignment='center')
        suffix='' if 'campaign_page' in key else f' · {len(items):,} results'
        info.markdown(f'**Page {p} of {count}**{suffix}')
        prev.button('← Previous',key=position+'_prev',type='primary',width='stretch',
                    disabled=p==1,on_click=change_page,args=(p-1,))
        nxt.button('Next page →',key=position+'_next',type='primary',width='stretch',
                   disabled=p==count,on_click=change_page,args=(p+1,))
        return items.iloc[(p-1)*limit:p*limit] if isinstance(items,pd.DataFrame) else items[(p-1)*limit:p*limit]
    def grid_cards(rows,render,columns=2):
        for start in range(0,len(rows),columns):
            cols=st.columns(columns)
            for c,(_,r) in zip(cols,rows.iloc[start:start+columns].iterrows()):
                with c:render(r)
    def show(t,height=490):
        if t.empty:st.info('No records for this selection.')
        else:ideas_table88(st,t.round(2),hide_index=True,width='stretch',height=min(height,max(120,45+35*len(t))))
    def export(t,name,key):
        st.download_button('Export CSV',t.to_csv(index=False).encode('utf-8-sig'),name+'.csv','text/csv',key=key)
    def kpis(pairs):
        for col,(label,value) in zip(st.columns(len(pairs)),pairs):col.metric(label,value)
    def periods76(actual,prior,future,days,horizon,units,forecast,count,year):
        count=0 if pd.isna(count) else int(count)
        note=f'{year-1} benchmark' if count else f'No {year-1} benchmark'
        forecast_note=(fmt(forecast)+' units' if pd.notna(forecast) else 'Unavailable')
        cells=[(f'{year} actual',days,actual,fmt(units)+' sold'),('Expected ST',days,prior,note),('Future ST',horizon,future,forecast_note)]
        return '<div class="periods76">'+''.join(f'<div><small>{label} · {int(span)}d</small><strong>{pct(rate)}</strong><small>{sub}</small></div>' for label,span,rate,sub in cells)+'</div>'
    def compact76(x):
        return periods76(x.actual_st,x.prior_st,x.projected_st,duration,horizon,x.actual_units,x.expected_units,x.prior_count,pd.Timestamp(edition_start).year)
    st.markdown("""<style>
    .rank80{display:inline-block;padding:4px 9px;color:#fff;background:#285589;border-radius:7px;font-weight:650;font-size:13px;vertical-align:middle;line-height:1.35;margin-right:4px}
    .periods76{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,100px),1fr));gap:6px;margin:8px 0;container-type:inline-size}
    .periods76>div{background:#f2f6fb;color:#163557;border-radius:10px;padding:12px 8px;min-width:0}
    .periods76>div:nth-child(2){background:#f3f1fb;color:#56498c}
    .periods76>div:last-child{background:#eaf6f1;color:#196353}
    .periods76 strong{display:block;font-size:clamp(16px,5.2cqw,27px);line-height:1.6;overflow-wrap:anywhere}
    .periods76 small{display:block;font-size:12px;line-height:1.4;overflow-wrap:anywhere}
    .c71-card .v74name{min-height:2.5em;display:flex;align-items:center}
    .c71-card .periods76 small{min-height:2.8em;display:flex;align-items:center}
    .c71-card .periods76 small:last-child{align-items:flex-start}
    .c71-card .c71-foot{min-height:4.1em;box-sizing:border-box}
    @media(min-width:1100px){.c71-card .periods76 small{min-height:1.4em}}
    </style>""",unsafe_allow_html=True)
    if not year_end_only:
        st.caption('Sales through '+date(manifest['as_of'])+' · Main campaigns only · Year-End Sale has its own tab')
    st.markdown("""<style>
    .c71-card{background:white;border:1px solid #dce5ef;border-radius:19px;overflow:hidden;box-shadow:0 5px 18px #1634560a;transition:.18s}
    .c71-card:hover{border-color:#92b2d7;box-shadow:0 7px 22px #12366116}
    .c71-numbers>div:last-child{background:#edf6f3}.c71-numbers>div:last-child strong{color:#1e6757}
    .v74pic{height:166px;display:flex;align-items:center;justify-content:center;background:#f6f7f9;margin:-19px -20px 16px}
    .v74pic img{height:100%;width:100%;object-fit:contain}
    .v74dot{display:inline-block;border:2px solid white;box-shadow:0 0 0 1px #d9e0e7;border-radius:50%;margin:2px 5px 2px 1px;vertical-align:middle}
    .v74name{font-size:21px;font-weight:700;color:#173257;line-height:1.25;margin:5px 0 12px;overflow-wrap:anywhere}
    .v74line{display:flex;align-items:center;gap:12px;margin-bottom:10px;min-height:78px}
    [class*="st-key-c74_"] button[kind="primary"],[class*="st-key-c71_"] button[kind="primary"]{background:#285589!important;border:1px solid #285589!important;color:white!important;border-radius:10px}
    [class*="st-key-c74_navpage_"] button:disabled{opacity:.42!important;cursor:default}
    [class*="st-key-c74_navpage_"] button:not(:disabled):hover{filter:brightness(1.12)}
    </style>""",unsafe_allow_html=True)
    baseline=False
    if not year_end_only:
        baseline=st.radio('Future sell-through basis',['Latest Main edition','Trained model'],horizontal=True,key='c82_method')=='Latest Main edition'
        st.caption('Expected ST uses last year’s Main sale up to the selected day, extending shorter sales at their average pace. A dash means no valid comparison. '+('Future ST scales the latest Main edition’s daily rate to the forecast length. Each group is estimated separately.' if baseline else 'Future ST uses trained demand capped by stock per store and attribute.'))
    if not year_end_only:
        season='All seasons'
    if not campaign:
        st.header('All campaigns')
        latest=events.sort_values('end').drop_duplicates('campaign_key',keep='last').merge(
            catalog[['campaign_key','code','year_end']],on='campaign_key',validate='one_to_one')
        latest=latest.sort_values(['end','campaign_family'],ascending=[False,True],kind='stable')
        st.caption('Choose a campaign to explore its subcategories.')
        search=st.text_input('Search Main campaigns',placeholder='e.g. WCS, Eid, Azaadi',key='c73_main_search_'+season)
        if search:latest=latest[latest.campaign_key.str.contains(search,case=False,regex=False)]
        if latest.empty:st.info('No campaigns match your search.');return
        @st.cache_data(show_spinner=False,max_entries=64)
        def summary82(folder,code,target):
            d=Path(folder)/code
            hist=pd.read_csv(d/'historical.csv.gz',usecols=['event_id','actual_units','closing_onhand'])
            hist['closing_onhand']=hist.closing_onhand.fillna(0).clip(lower=0)
            current=hist[hist.event_id.eq(target)]
            units=current.actual_units.sum(min_count=1)
            closing=current.closing_onhand.sum(min_count=1)
            snapshot=audit.loc[audit.event_id.eq(target),'close_stock_rows'].gt(0).any()
            actual=100*units/(units+closing) if snapshot and units>=0 and units+closing>0 else np.nan
            forecast=pd.read_csv(d/'forecast.csv.gz',usecols=['expected_15','recorded_physical_stock'])
            stock=forecast.recorded_physical_stock.fillna(0).clip(lower=0).where(forecast.expected_15.notna())
            supply=stock.sum()
            future=100*np.minimum(stock,forecast.expected_15).sum()/supply if supply>0 else np.nan
            daily=pd.read_csv(d/'daily_actual.csv.gz',usecols=['event_id','net_units','event_day'])
            prior=campaign76_prior(hist,daily,events,audit,target,[])
            benchmark,count=(prior.iloc[0].prior_st,prior.iloc[0].prior_count) if len(prior) else (np.nan,0)
            return actual,benchmark,future,units,forecast.expected_15.sum(min_count=1),count,int(forecast.expected_15.isna().sum()),closing,forecast.recorded_physical_stock.fillna(0).clip(lower=0).sum()
        cols80=['actual_st','prior_st','projected_st','actual_units','expected_units','prior_count','forecast_missing','closing_onhand','stock82']
        latest=latest.copy()
        latest[cols80]=[summary82(str(path),r.code,r.event_id) for r in latest.itertuples()]
        if baseline:
            valid=audit.loc[audit.close_stock_rows.gt(0)&audit.source_days.eq(audit.calendar_days),'event_id']
            latest['projected_st']=campaign82_rate(latest.actual_st,latest.days,15).where(latest.stock82.gt(0)&latest.event_id.isin(valid))
            latest['expected_units']=latest.projected_st*latest.stock82/100
        latest,ordering=order80(latest,'campaigns','Most recent first',['campaign_family'],'c80_campaigns')
        def campaign_card(r):
            actual,benchmark,future,units,forecast,count=[r[k] for k in cols80[:6]]
            foot=f'Last edition · {date(r.start)} – {date(r.end)} · {fmt(r.days)} days'
            content=periods76(actual,benchmark,future,r.days,15,units,forecast,count,pd.Timestamp(r.start).year)
            if baseline:
                note='Latest edition · '+str(int(r.days))+' days scaled to 15' if pd.notna(future) else 'Insufficient history or stock'
            else:
                note=('Partial model · '+str(int(r.forecast_missing))+' combinations missing') if r.forecast_missing else 'Full model coverage'
            if not count:
                past=events.loc[events.campaign_key.eq(r.campaign_key)&events.phase.eq('Main')&pd.to_datetime(events.start).lt(pd.Timestamp(r.start))]
                note=('First recorded Main sale' if past.empty else 'No comparable prior-year sale')+' · '+note
            content+='<div class="c71-foot">'+e(note)+'</div>' 
            st.markdown(f'<div class="c71-card"><div class="c71-label">{e(foot)}</div><div class="v74name">{badge80(r)}{e(r.campaign_family)}</div>{content}</div>',unsafe_allow_html=True)
            if st.button('View campaign →',type='primary',width='stretch',key='c71_open_'+token(season,r.campaign_key)):move(season,r.campaign_key)
        grid_cards(page(latest,'c73_main_campaign_page_'+token(season,search,ordering)),campaign_card)
        with st.expander('Campaign comparison'):
            columns80={'position80':'Rank','campaign_family':'Campaign','start':'Start','end':'End','days':'Days','actual_units':'Net units','closing_onhand':'Closing stock','actual_st':'Actual ST %','prior_st':'Expected ST %','prior_count':'Earlier editions','expected_units':'15-day forecast units','projected_st':'15-day future ST %','forecast_missing':'Missing model forecasts'}
            if baseline:
                columns80.pop('forecast_missing')
                columns80['stock82']='Stock for latest-edition baseline'
            reg=latest[[k for k in columns80 if k in latest]].rename(columns=columns80)
            show(reg);export(reg,'campaign_comparison','c80_comparison')
        st.caption('Main campaign editions only. Forecasts use the history of the same Main campaign. Future dates are not confirmed unless supplied.')
        return
    cm=catalog[catalog.campaign_key.eq(campaign)]
    if cm.empty:
        st.warning('Campaign no longer exists in this model run.')
        if not year_end_only and st.button('← Back to campaigns',key='c71_missing_back'):move(season)
        return
    cm=cm.iloc[0];yearend=str(cm.year_end).casefold()=='true';prefix=ui+'_'+token(pick,season,campaign)
    fieldmap={'category':['family','detail_subcategory'],'colour':['color'],'size':['size'],'store':C71_STORE}
    def node_title(node):
        kind,vs=node
        if kind=='size':return {'None':'No size recorded','Mix':'Mixed'}.get(str(vs[0]),'Size '+str(vs[0]))
        if kind in ('category','colour'):return str(vs[-1])
        return str(locname.get(str(vs[0]),vs[0]))
    try:h,f,val,daily=read_campaign(str(path),cm.code)
    except Exception as ex:st.error('Campaign report unavailable: '+str(ex));return
    if year_end_only:
        pre=events.loc[events.campaign_key.eq(campaign)&events.phase.eq('Main')&pd.to_datetime(events.end).lt(pd.Timestamp('2026-12-19'))].sort_values('start')
        if pre.empty or str(pre.iloc[-1].start)[:4]!='2025':
            st.error('The 2025/26 Main sale is required.');return
        eid=pre.iloc[-1].event_id
        if not (audit.event_id.eq(eid)&audit.source_days.eq(audit.calendar_days)&audit.close_stock_rows.gt(0)).any():
            st.error('Incomplete 2025/26 sales or closing stock. Forecast paused.');return
        try:f=year84_plan(h[h.event_id.eq(eid)],f,int(pre.iloc[-1].days))
        except ValueError as exc:st.error(str(exc));return
    if season!='All seasons':
        h=h[h.season.eq(season)].copy();f=f[f.season.eq(season)].copy();daily=daily[daily.season.eq(season)].copy()
    h['_no_snapshot']=~h.event_id.isin(audit.loc[audit.close_stock_rows.gt(0),'event_id'])
    locname=pd.concat([f[['location_id','store_name']],h[['location_id','store_name']]],ignore_index=True).drop_duplicates('location_id').set_index('location_id').store_name.to_dict()
    back='← Back to campaigns' if not trail else ('← Back to campaign' if len(trail)==1 else '← Back to '+node_title(trail[-2]))
    locked=next((v[0] for k,v in trail if k=='category'),None)
    if trail or not year_end_only:
        if st.button(back,type='primary',width='content',key=prefix+'_back'):
            if trail:move(season,campaign,trail[:-1])
            else:move(season)
    crumbs=(['Year-End Sale',season] if year_end_only else ['Campaigns',str(cm.campaign_family)])+[node_title(x) for x in trail]
    st.caption(' / '.join(crumbs))
    st.header(node_title(trail[-1]) if trail else ('Year-End Sale comparison' if year_end_only else str(cm.campaign_family)))
    st.caption((f'{season} products · ' if year_end_only else '')+('19 Dec 2026 – 05 Jan 2027 · confirmed 18-day Year-End Sale' if yearend else 'Same-campaign scenario · future dates not yet confirmed'))
    if yearend:st.caption('Planning estimate using 15 Dec 2026 stock. No 2026/27 sale results have been loaded.')
    ed=events[events.campaign_key.eq(campaign)].sort_values('start',ascending=False)
    if ed.empty:st.info('No historical editions.');return
    edlabels={r.event_id:f'{date(r.start)} – {date(r.end)} · {r.days} days' for r in ed.itertuples()}
    if year_end_only:
        # Compare the two completed pre-2026/27 Main editions only. No silent/post or future actuals.
        ed=ed[pd.to_datetime(ed['end']).lt(pd.Timestamp('2026-12-19'))].head(2).copy()
        if len(ed)!=2:
            st.info('Both historical Main Year-End editions are required. Select the reconciled bundled run.');return
        edlabels={r.event_id:f'{date(r.start)} – {date(r.end)} · {r.days} days' for r in ed.itertuples()}
        recent=ed.iloc[0];older=ed.iloc[1];edition=recent.event_id
        older_label=f'{pd.Timestamp(older.start).year}/{str(pd.Timestamp(older.end).year)[-2:]}'
        recent_label=f'{pd.Timestamp(recent.start).year}/{str(pd.Timestamp(recent.end).year)[-2:]}'
        c2,c3=st.columns([2,1])
        family=c2.selectbox('Product family',[locked] if locked else ['All','Shoes','Bags'],key=prefix+('_locked' if locked else '_family'))
        horizon=18;c3.metric('Forecast horizon','18 days')
    else:
        c1,c2,c3=st.columns([2,1,1])
        edition=c1.selectbox('Historical edition',list(edlabels),format_func=edlabels.get,key=prefix+'_edition')
        family=c2.selectbox('Product family',[locked] if locked else ['All','Shoes','Bags'],key=prefix+('_locked' if locked else '_family'))
        horizon=c3.selectbox('Forecast horizon',[15,30],format_func=lambda x:f'{x} days',key=prefix+'_horizon')
    if not year_end_only and not baseline and horizon>int(cm.max_observed_duration):st.caption('Forecast exceeds the longest observed edition; late campaign phase carried forward.')
    if family!='All':
        h=h[h.family.eq(family)];f=f[f.family.eq(family)];daily=daily[daily.family.eq(family)]

    photo_filters={} if season=='All seasons' else {'season':[season]}
    if family!='All':photo_filters['family']=[family]
    with st.expander('Filter product attributes',expanded=False):
        a,b,c=st.columns(3)
        for col,label,w in [('gender','Gender',a),('color','Colour',b),('size','Size',c)]:
            fixed=next((v[0] for k,v in trail if fieldmap[k]==[col]),None)
            if fixed is not None:
                w.caption(label+' · '+str(fixed))
                continue
            options=sorted(set(h[col].astype(str))|set(f[col].astype(str)),key=str.casefold)
            wk=prefix+'_'+col
            if wk in st.session_state:st.session_state[wk]=[x for x in st.session_state[wk] if x in options]
            chosen=w.multiselect(label,options,key=wk,placeholder='All')
            if chosen:
                h=h[h[col].isin(chosen)];f=f[f[col].isin(chosen)];daily=daily[daily[col].isin(chosen)]
                photo_filters[col]=chosen

    for kind,vs in trail:
        for col,value in zip(fieldmap[kind],vs):
            if col!='location_id':photo_filters[col]=[value]
            h=h[h[col].eq(value)];f=f[f[col].eq(value)];daily=daily[daily[col].eq(value)]

    ah=h[h.event_id.eq(edition)]
    edition_start=ed.loc[ed.event_id.eq(edition),'start'].iloc[0]
    latest82=ed.iloc[0]
    valid82=audit.loc[audit.close_stock_rows.gt(0)&audit.source_days.eq(audit.calendar_days),'event_id']
    duration=int(ed.loc[ed.event_id.eq(edition),'days'].iloc[0])
    def enrich76(t,keys):
        result=t.merge(campaign76_prior(h,daily,ed,audit,edition,keys),on=keys or ['_total'],how='left',validate='one_to_one')
        result['gap_pp']=result.actual_st-result.prior_st
        if baseline and view=='Campaign performance':
            join=keys or ['_total']
            if edition==latest82.event_id:
                rate=result.actual_st
            else:
                latest_hist=h[h.event_id.eq(latest82.event_id)]
                source=campaign71_totals(latest_hist,f.iloc[:0],keys,horizon)
                rate=result[join].merge(source[join+['actual_st']],on=join,how='left',validate='one_to_one').actual_st
            result['projected_st']=campaign82_rate(rate,int(latest82.days),horizon).where(result.recorded_physical_stock.gt(0)&bool(latest82.event_id in valid82.values))
            result['expected_units']=result.projected_st*result.recorded_physical_stock/100
        return result
    def compare_yearend(hist,fore,keys):
        latest=campaign71_totals(hist[hist.event_id.eq(edition)],fore,keys,18)
        if not year_end_only:return latest
        prev=campaign71_totals(hist[hist.event_id.eq(older.event_id)],fore.iloc[0:0],keys,18)
        join=list(keys) if keys else ['_total']
        prev=prev[join+['actual_units','actual_st','closing_onhand']].rename(columns={'actual_units':'older_actual_units','actual_st':'older_actual_st','closing_onhand':'older_closing_onhand'})
        result=latest.merge(prev,on=join,how='outer',validate='one_to_one')
        result['covered_sold']=result.covered_sold.fillna(0)
        # Older-only products have no active allocation.
        for col in ['expected_units','stock_gap','recorded_physical_stock','forecast_missing','stock_missing','daily_sales']:
            result[col]=result[col].fillna(0)
        result.loc[result.status.isna(),'status']='Outside current range'
        result['status']=result.status.fillna('Forecast unavailable')
        # Historical pace and feasible stock consumption are independent indicators.
        result['pace_st']=campaign82_rate(result.actual_st,int(recent.days),horizon)
        return result
    view=st.radio('View',(['Campaign performance','Demand planning'] if year_end_only else ['Campaign performance','Demand planning','Model validation']),horizontal=True,key=prefix+('_view83' if year_end_only else '_view'),label_visibility='collapsed')
    s=compare_yearend(h,f,[]) if year_end_only else campaign71_totals(ah,f,[],horizon)
    s=enrich76(s,[])
    if s.empty:
        st.info('No matching history or forecast for this filter. Change the filters or go back.');return
    r=s.iloc[0]
    def comparison_block(title,period,units,st_value,projected=False):
        cl='c73-forecast' if projected else 'c73-history'
        unit_text='No record' if pd.isna(units) else ('&lt;0.01' if 0<units<0.005 else fmt(units))+(' units forecast' if projected else ' sold')
        return f'<div class="c73-period {cl}"><div class="c73-period-title">{e(title)}</div><div class="c73-period-date">{e(period)}</div><div class="c73-period-st">{pct(st_value)}</div><div style="margin-top:5px;font-size:14px">{unit_text}</div></div>'
    def three_periods(x,short=False):
        periods=[(f"{older_label} Actual",f"{older.days} days" if short else edlabels[older.event_id],x.older_actual_units,x.older_actual_st,False),
                 (f"{recent_label} Actual",f"{recent.days} days" if short else edlabels[recent.event_id],x.actual_units,x.actual_st,False),
                 ('2026/27 Forecast','18 days' if short else '19 Dec 2026 – 05 Jan 2027 · 18 days',x.expected_units,x.pace_st,True)]
        note='Based on last year’s pace' if pd.notna(x.pace_st) else 'No comparable rate last year'
        if not any(kind=='store' for kind,_ in trail) and 'location_id' not in x and pd.notna(x.actual_units) and x.actual_units>0:
            pace=x.actual_units*18/int(recent.days)
            if pace>x.expected_units+0.01:note=f'{fmt(pace)} units before matching the current range'
        return '<div class="c73-comparison'+(' c73-compact' if short else '')+'">' + ''.join(comparison_block(*x) for x in periods)+'</div><div class="c71-foot">'+e(note)+'</div>'
    def year85_stock(x):
        return (f'<div class="c71-numbers"><div><span>Demand</span><strong>{fmt(x.expected_units)}</strong><span>{fmt(x.recorded_physical_stock)} on hand</span></div>'
                f'<div><span>Local stock gap</span><strong>{fmt(x.stock_gap)}</strong><span>{pct(x.stock_coverage)} of demand covered</span></div></div>'
                f'<div class="c71-foot">Stock-limited ST <b>{pct(x.projected_st)}</b> · {fmt(x.covered_sold)} of {fmt(x.recorded_physical_stock)} units sellable</div>')
    def yearend_product_card(title,meta,x,photo=None):
        return f'<div class="c71-card"><div class="c71-cardhead">{photo_html(photo)}<div class="c72-heading"><div class="c71-label">{e(meta)}</div><h3>{e(title)}</h3></div></div>{three_periods(x,True)}</div>'
    if year_end_only and view=='Campaign performance':
        st.caption('Projected sell-through uses last year’s 12-day rate scaled to 18 days. Forecast units reflect the current product range. See Demand planning for stock limits.')
    if view=='Campaign performance':
        if year_end_only:
            st.markdown(three_periods(r),unsafe_allow_html=True)

        else:
            st.markdown(compact76(r),unsafe_allow_html=True)
            st.caption('Actual ST = net units ÷ (net units + closing stock). '+(f'Future ST uses {date(latest82.start)} · {latest82.days} days scaled to {horizon} days, capped at 100%. Units use 15 Dec 2026 stock.' if baseline else 'Model units represent demand before stock limits.'))
            if not r.prior_count or pd.isna(r.prior_count):
                st.caption('No usable Main edition for this selection in the previous year. Expected ST is left blank to avoid using the current sale as its own benchmark.')
            if baseline:st.caption('This is a constant daily pace scenario. Estimates by group may not add to the overall estimate. Demand planning and validation use the trained model.')
    if year_end_only:
        with st.expander('How the Year-End estimate works'):
            st.write('Projected ST = 2025/26 actual sell-through × 18 ÷ 12, capped at 100%. A dash means no valid historical rate. This assumes the same selling pace and uses last year’s supply as the reference.')
            st.write('We divide 2025/26 Main sale net units by its duration and multiply by 18. This assumes the same daily pace. Only current matches by product type, season, gender, colour and size receive demand. Returns reduce totals. New or zero-selling combinations get zero.')
            st.write('The model distributes demand across stores. If no scores exist we use stock shares, then equal shares. Available stock limits sales at each store. Missing stock counts as zero. The resulting sales divided by current stock give stock-limited sell-through in Demand planning. Demand covered is the share of forecast units that stores can supply.')
            st.write('This is a planning scenario. Check new products, discontinued combinations and past stockouts separately.')
    if view=='Demand planning':
        if not year_end_only:st.caption('Demand planning uses the trained model for store and attribute shortages.')
        if year_end_only:
            kpis([('Demand units',fmt(r.expected_units)),('On hand',fmt(r.recorded_physical_stock)),('Local stock gap',fmt(r.stock_gap)),('Demand covered',pct(r.stock_coverage)),('Stock-limited ST',pct(r.projected_st))])
            st.caption(f'Stores can supply {fmt(r.covered_sold)} of {fmt(r.expected_units)} forecast units. Stock-limited ST measures the share of available stock expected to sell. A local gap is a shortage of a specific product at a store.')
        else:
            kpis([(f'{horizon}D expected sales',fmt(r.expected_units)),('Recorded on hand',fmt(r.recorded_physical_stock)),('Stock coverage days',pr(r.coverage_days)),('Additional stock gap',fmt(r.stock_gap))])
            st.markdown('<div class="c71-wf"><span>Campaign forecast</span>→<span>Check store on-hand</span>→<span>Review attribute shortage</span></div>',unsafe_allow_html=True)
            st.caption(f'As of 15 Dec 2026 · {r.status} · demand covered by stock {pct(r.stock_coverage)}. Additional gap is summed locally; stock excess in another group does not offset it. Absent balances count as zero.')
    if not (baseline and view=='Campaign performance') and view!='Model validation' and pd.notna(r.forecast_missing) and r.forecast_missing>0:
        st.warning(f'{int(r.forecast_missing):,} store and attribute combinations have no forecast. Forecast totals and stock gaps cover only estimated combinations. Actual sales remain included.')
    vs=val[val.season.eq('All' if season=='All seasons' else season)]
    if not year_end_only and not vs.empty and view!='Model validation':
        vr=vs.iloc[0]
        if pd.notna(n(vr.wape_pct)) and n(vr.wape_pct)>=100:
            st.caption(f'Planning review: detailed attribute holdout WAPE {pct(vr.wape_pct)}. Open Model validation for evidence.')
    if view=='Model validation':
        st.subheader('Chronological validation'+(' · '+season if year_end_only else ''))
        if vs.empty:st.info('No independent holdout available for this season.')
        else:
            v=vs.iloc[0]
            st.caption(str(v.validation_type)+' · trained through '+date(v.train_end)+' · holdout '+date(v.test_start)+' – '+date(v.test_end))
            kpis([('Holdout actual units',fmt(v.actual_units)),('Holdout predicted units',fmt(v.predicted_units)),('Store WAPE',pct(v.store_wape_pct)),('Subcategory WAPE',pct(v.subcategory_wape_pct))])
            q=pd.DataFrame([{'Validation level':label,'Model WAPE %':n(v[col]),'Baseline WAPE %':n(v[base])} for label,col,base in [('Store','store_wape_pct','store_baseline_wape_pct'),('Subcategory','subcategory_wape_pct','subcategory_baseline_wape_pct'),('Store & subcategory','store_subcategory_wape_pct','store_subcategory_baseline_wape_pct'),('Full attributes','wape_pct','baseline_wape_pct')]])
            show(q);export(q,'campaign_validation',prefix+'_val_dl')
            if pd.notna(n(v.wape_pct)) and n(v.wape_pct)>=100:st.warning('Detailed attributes have high holdout error. Review all replenishment estimates before ordering.')
            st.caption('Lower WAPE is better. These metrics cover the campaign scope before store and product filters.')
        with st.expander('Historical data coverage and methods'):
            show(audit[audit.campaign_key.eq(campaign)])
            st.write(manifest['model']);st.write('All net sales enter actual ST. Absent item/store stock counts as zero within a supplied snapshot. Negative inventory adds no available units. Forecast sales are capped at available stock for expected ST only. Demand gaps are calculated locally before aggregation.');st.write(manifest['scope'])
        return
    context=token(trail,family,edition,horizon,view,photo_filters)
    kinds={x[0] for x in trail}
    # Shared grouped performance or demand register with identical scope.
    def display(t,keys):
        cols=keys.copy()
        if 'location_id' in keys:
            t=t.copy();t['store_name']=t.location_id.map(locname).fillna(t.location_id)
            cols=['store_name']+[x for x in cols if x!='store_name']
        if year_end_only:
            labels=({'older_actual_units':'24/25 sold','older_actual_st':'24/25 ST %','actual_units':'25/26 sold','actual_st':'25/26 ST %','expected_units':'26/27 demand','pace_st':'26/27 projected ST %'}
                    if view=='Campaign performance' else {'expected_units':'Demand units','recorded_physical_stock':'On hand','stock_gap':'Local gap','covered_sold':'Sellable units','stock_coverage':'Demand covered %','projected_st':'Stock-limited ST %'})
            return t[cols+list(labels)].rename(columns={**C71_LABELS,**labels}).round(2)
        if view=='Campaign performance':
            labels=({'older_actual_units':older_label+' actual sales','older_actual_st':older_label+' actual ST %','older_closing_onhand':older_label+' closing stock','actual_units':recent_label+' actual sales','actual_st':recent_label+' actual ST %','closing_onhand':recent_label+' closing stock','expected_units':'2026/27 forecast sales','projected_st':'2026/27 expected ST %','stock_coverage':'Demand covered by stock %'} if year_end_only else {'actual_units':'Historical sales','actual_st':'Actual ST %','closing_onhand':'Closing stock','expected_units':f'{horizon}D forecast sales','projected_st':'Projected ST %','stock_coverage':'Demand covered by stock %'})
        else:
            labels={'expected_units':f'{horizon}D demand','daily_sales':'Forecast avg / day','recorded_physical_stock':'Recorded on hand','coverage_days':'Coverage days','stock_gap':'Additional stock gap','stock_coverage':'Demand covered by stock %','status':'Action status'}
        if view=='Campaign performance':
            labels['actual_st']=f'{recent_label if year_end_only else "Actual"} ST % ({duration} days)'
            labels['prior_st']=f'Expected ST % ({duration} days, earlier Main editions)'
            labels['prior_count']='Earlier editions used'
            labels['gap_pp']='Actual minus expected (pp)'
            labels['projected_st']=f'Future ST % ({horizon} days)'
            if not year_end_only:
                labels['prior_st']=f'Expected ST % ({duration} days, previous year)'
                if baseline:
                    labels.pop('stock_coverage',None)
                    labels['recorded_physical_stock']='Stock for baseline'
                    labels['expected_units']=f'{horizon}D baseline units'
                    labels['projected_st']=f'{horizon}D latest-edition ST %'
        if 'position80' in t:
            cols=['position80']+cols
            labels80={'position80':'Rank'}
        else:labels80={}
        if not (baseline and view=='Campaign performance'):labels['forecast_missing']='Unforecast combinations'
        return t[cols+list(labels)].rename(columns={**C71_LABELS,**labels,**labels80})
    # Image lookup uses user-supplied product catalogue; do not substitute unrelated photos.
    photo_products=pd.DataFrame()
    sources={}
    catalogue={}
    try:
        master=root/'data'/'campaign_seasonality'/'inputs'/'product_master.csv'
        photo_products=read_photo_products(str(master),master.stat().st_mtime)
        for k,vals in photo_filters.items():photo_products=photo_products[photo_products[k].isin(vals)]
        cp=root/'data'/'images'/'itemwise_image_catalogue.csv'
        fallback=root/'data'/'campaign_seasonality'/'inputs'/'campaign_photo_catalogue.csv'
        if fallback.is_file():catalogue.update(itemwise_photo_catalogue(fallback))
        if cp.is_file():catalogue.update(itemwise_photo_catalogue(cp))
        if photo_sources is not None:sources=photo_sources()
        photo_products=photo_products[photo_products.item_id.isin(set(sources)|set(catalogue))]
    except (OSError,ValueError,KeyError):pass
    def photo_for(row,keys):
        from types import SimpleNamespace
        q=photo_products
        if q.empty:return (None,'')
        for k in keys:
            if k in q:q=q[q[k].eq(str(row[k]))]
        # A representative photo is an illustration of the matching product group.
        for a in q.head(40).itertuples(index=False):
            v=SimpleNamespace(item_id=a.item_id,product_search_name=a.design,invent_color=a.color,product_name=a.product_name)
            url,_=storewise_photo(v,sources,catalogue,thumbnail)
            if url:return (url,'Representative product from '+a.design)
        return (None,'')
    def sorted_table(keys):
        if year_end_only:
            z=compare_yearend(h,f,keys)
        else:
            z=campaign71_totals(ah,f,keys,horizon)
        z=enrich76(z,keys)
        order=['stock_gap','expected_units','actual_units'] if view=='Demand planning' else ['expected_units','actual_units']
        if year_end_only:order+=['older_actual_units']
        return z.sort_values(order,ascending=False,na_position='last',kind='stable')
    palette={'black':'#202124','beige':'#ddc6a8','tannin':'#9b6038','brown':'#75402b','maroon':'#771f39','pink':'#e79cab','blue':'#3777ae','golden':'#cea04e','white':'#fff','d.brown':'#492920','grey':'#989ca2','fawn':'#c39a74','navy':'#192d51','d.beige':'#b19b7e','off white':'#f6f2e6','peach':'#ffbea0','green':'#2f7156','olive':'#7a824e','silver':'#bdc5ce','tan':'#ba8250','yellow':'#f6d35b','purple':'#745086','coffee':'#624233','mustard':'#cc9221','red':'#ba3442','sky blue':'#87c8e8','dark brown':'#44271e','orange':'#e97938','army green':'#505f3d','burgundy':'#65263a','mint green':'#9cd7bc','d brown':'#45251c','l.pink':'#f2c7d4','gold':'#d6ad4e','l.brown':'#b68365','teal':'#1b827a','khaki':'#b3a17d','gun metal':'#525c62','olive grn':'#717843','multi':'conic-gradient(#dd896f,#eac472,#579b89,#445d98,#dd896f)'}
    def dot(name,d=18):
        k=str(name).lower()
        color=palette.get(k,'linear-gradient(135deg,#222 50%,white 50%)' if re.search('bl.*wh',k) else 'repeating-linear-gradient(45deg,#d7dee6 0 3px,#fff 3px 6px)')
        return f'<span title="{e(name)}" class="v74dot" style="background:{color};width:{d}px;height:{d}px"></span>'
    def merchandise_cards(kind):
        keys=fieldmap[kind]
        z=sorted_table(keys)
        heading={'category':'Subcategories','colour':'Choose a colour','size':'Size breakdown'}[kind]
        st.subheader(heading)
        base=prefix+'_'+kind+'_'+context
        if kind=='size':
            z=z.sort_values('size',key=lambda col:pd.to_numeric(col,errors='coerce'),kind='stable')
            if view=='Campaign performance':z,_=order80(z,'sizes','Size order',keys,base)
            q=display(z,keys)
            q['Size']=q['Size'].replace({'None':'No size recorded','Mix':'Mixed'})
            if year_end_only:
                st.caption('ST = sell-through. Sales and plans are in units.')
                ideas_table88(st,q,hide_index=True,width='stretch',column_config={c:st.column_config.NumberColumn(format='%.2f%%') for c in q if c.endswith('%')})
            else:show(q)
            for start in range(0,len(z),5):
                for c,v in zip(st.columns(5),z['size'].iloc[start:start+5]):
                    if c.button(node_title(('size',(v,))),key=base+token(v),type='primary',width='stretch'):push('size',(v,))
            export(q,'campaign_size',base+'_export')
            return
        search=st.text_input('Search subcategories' if kind=='category' else 'Search colours',placeholder='Tote Bags, Heels…' if kind=='category' else 'Black, Beige…',key=base+'_search')
        if search:z=z[z[keys[-1]].astype(str).str.contains(search.strip(),case=False,regex=False)]
        if z.empty:st.info('No matching products.');return
        ordering='default'
        if view=='Campaign performance':
            z,ordering=order80(z,'subcategories' if kind=='category' else 'colours','Highest forecast units',keys,base)
        if kind=='category':
            hist=h if year_end_only else ah
            cols=keys+['color']
            hues=pd.concat([hist[cols],f[cols]]).drop_duplicates().groupby(keys).color.agg(list).to_dict()
        def render(x):
            values=tuple(x[k] for k in keys)
            title=badge80(x)+e(values[-1])
            if kind=='category':
                image,note=photo_for(x,keys)
                pic=f'<img loading="lazy" referrerpolicy="no-referrer" alt="{e(note)}" src="{e(image)}">' if image else e(x.family)
                colors=hues.get(values,[])
                strip=''.join(dot(v) for v in colors[:7])+(f' +{len(colors)-7}' if len(colors)>7 else '')
                head=f'<div class="v74pic">{pic}</div><div class="c71-label">{e(x.family)}{(' · '+e(season)) if year_end_only else ''}</div><div class="v74name">{title}</div><div style="margin-bottom:14px;color:#59718c">{strip}</div>'
            else:
                head=f'<div class="v74line">{dot(values[0],48)}<div><div class="c71-label">COLOUR</div><div class="v74name">{title}</div></div></div>'
            if view=='Demand planning':
                if year_end_only:
                    body=year85_stock(x)
                else:
                    body=f'<div class="c71-numbers"><div><span>{horizon}-day demand</span><strong>{fmt(x.expected_units)}</strong><span>{fmt(x.recorded_physical_stock)} on hand</span></div><div><span>Stock gap</span><strong>{fmt(x.stock_gap)}</strong><span>{pr(x.coverage_days)} cover</span></div></div><div class="c71-label">{e(x.status)}</div>'
            elif year_end_only:body=three_periods(x,True)
            else:
                body=compact76(x)
            if view=='Campaign performance' and not year_end_only:
                note=('Latest edition · '+str(int(latest82.days))+' days' if pd.notna(x.projected_st) else 'Insufficient stock or history') if baseline else ('Partial model coverage' if x.forecast_missing else 'Trained model')
                body+='<div class="c71-foot">'+e(note)+'</div>'
            elif not year_end_only and view=='Campaign performance' and pd.notna(x.forecast_missing) and x.forecast_missing>0:
                body+='<div class="c71-foot">Partial forecast</div>' 
            st.markdown(f'<div class="c71-card">{head}{body}</div>',unsafe_allow_html=True)
            if st.button('View colours →' if kind=='category' else 'View sizes →',type='primary',width='stretch',key=base+token(values)):push(kind,values)
        grid_cards(page(z,base+'_page_'+token(search,ordering),limit=8),render,2)
        with st.expander('Full register'):
            q=display(z,keys);show(q);export(q,'campaign_'+kind,base+'_export')
    def store_cards():
        st.subheader('Stores')
        z=sorted_table(C71_STORE)
        if z.empty:st.info('No matching stores.');return
        z=z.copy();z['store_name']=z.location_id.map(locname).fillna(z.location_id)
        search=st.text_input('Find store',placeholder='Store name or ID',key=prefix+'_store_search_'+context)
        if search:z=z[z.store_name.astype(str).str.contains(search,case=False,regex=False)|z.location_id.str.contains(search,case=False,regex=False)]
        if z.empty:st.info('No matching stores.');return
        if view=='Demand planning':
            status=st.selectbox('Demand priority',['All stores','Positive measured gap','Needs coverage review','No measured gap'],key=prefix+'_store_status_'+context)
            if status=='Positive measured gap':z=z[z.stock_gap.gt(0)]
            elif status=='Needs coverage review':z=z[z.stock_gap.isna()|z.stock_missing.gt(0)|z.forecast_missing.gt(0)]
            elif status=='No measured gap':z=z[z.status.eq('No measured gap')]
        if z.empty:st.info('No stores in this priority.');return
        def render(x):
            foot=f'On hand: {fmt(x.recorded_physical_stock)} · Coverage: {pr(x.coverage_days)} · Additional gap: {fmt(x.stock_gap)}'
            if baseline and view=='Campaign performance':foot='Stock for baseline · '+fmt(x.recorded_physical_stock)
            if year_end_only and view=='Demand planning':
                st.markdown(f'<div class="c71-card"><div class="c71-label">{e(x.location_id)}</div><div class="v74name">{e(x.store_name)}</div>{year85_stock(x)}</div>',unsafe_allow_html=True)
            else:
                st.markdown(demand_card(x.store_name,'Store · '+str(x.location_id),x,horizon) if view=='Demand planning' else yearend_product_card(x.store_name,'Store · '+str(x.location_id),x) if year_end_only else f'<div class="c71-card"><div class="c71-label">STORE · {e(x.location_id)}</div><div class="v74name">{e(x.store_name)}</div>{compact76(x)}<div class="c71-foot">{e(foot)}</div></div>',unsafe_allow_html=True)
            if st.button('View store →',type='primary',width='stretch',key=prefix+'_store_'+context+'_'+token(x.location_id)):push('store',(x.location_id,))
        grid_cards(page(z,prefix+'_storepage_'+token(context,search,st.session_state.get(prefix+'_store_status_'+context,''))),render)
        with st.expander('Store register'):show(display(z,C71_STORE));export(display(z,C71_STORE),'campaign_store_register',prefix+'_stores_export_'+context)
    def edition_comparison():
        st.subheader('Historical campaign editions')
        hist=campaign71_totals(h,f.iloc[0:0].assign(event_id=pd.Series(dtype=str)),['event_id'],horizon)
        hist=ed[['event_id','start','end','days']].merge(hist,on='event_id',how='left',validate='one_to_one')
        hist=hist.merge(audit[['event_id','source_days']],on='event_id',how='left',validate='one_to_one')
        hist['Edition']=hist.start.map(date)+' – '+hist.end.map(date)
        hist['Daily actual units']=hist.actual_units/n(hist.days)
        q=hist[['Edition','days','source_days','actual_units','Daily actual units','actual_st','closing_onhand']].rename(columns={'days':'Calendar days','source_days':'Recorded dates','actual_units':'Actual net units','actual_st':'Actual ST %','closing_onhand':'Closing stock'})
        if not year_end_only:q['Expected ST % (same duration)']=[next(iter(campaign76_prior(h,daily,ed,audit,target,[]).prior_st),np.nan) for target in hist.event_id]
        if yearend:
            aligned=daily[daily.event_day.le(12)].groupby('event_id').net_units.sum(min_count=1)
            q['First 12 days actual']=hist.event_id.map(aligned)
        show(q);export(q,'campaign_historical_editions',prefix+'_ed_'+context)
        if not daily.empty:
            comp=daily.groupby(['event_id','event_day'],as_index=False).net_units.sum(min_count=1)

            comp['Edition']=comp.event_id.map(edlabels)
            fig=px.line(comp,x='event_day',y='net_units',color='Edition',markers=True,labels={'event_day':'Campaign day','net_units':'Actual net sales'},color_discrete_sequence=['#385B8B','#296A64','#BD8952','#8391A6'])
            fig.update_layout(height=310,margin=dict(l=12,r=12,t=16,b=10),legend_title='')
            st.plotly_chart(fig,width='stretch',key=prefix+'_daily_'+context)
    routes=[]
    levels={'Subcategories':'category','Colours':'colour','Sizes':'size'}
    for label,kind in levels.items():
        if kind not in kinds:
            routes.append(label)
            break
    if 'store' not in kinds:routes.append('Store-wise')
    if view=='Campaign performance':routes.append('Historical editions')
    if not routes:routes.append('Demand register')
    section=st.radio('Explore by',routes,horizontal=True,key=prefix+'_section_'+context,label_visibility='collapsed') if len(routes)>1 else routes[0]
    if section in levels:merchandise_cards(levels[section])
    elif section=='Store-wise':store_cards()
    elif section=='Historical editions':edition_comparison()
    else:
        q=display(sorted_table(C71_VARIANT),C71_VARIANT)
        show(q);export(q,'campaign_demand',prefix+'_final_'+context)


def asp86_transactions(raw,master,root):
    keys=KEY
    sales=raw.loc[raw.sales_date.notna(),['sales_date','qty','sales']+keys].copy()
    sales=sales.merge(master[keys+['store_name','family','product_search_name','level_4']],how='left',on=keys,validate='many_to_one')
    p=root/'data'/'campaign_seasonality'/'inputs'/'product_master.csv'
    sub=pd.Series(dtype='string')
    if p.exists():
        items=pd.read_csv(p,dtype=str,keep_default_na=False,usecols=['ITEMID','Sub-Category -3'])
        items['id']=season79_ids(items.ITEMID)
        groups=items['Sub-Category -3'].str.strip().replace('',pd.NA).groupby(items.id)
        sub=groups.first().where(groups.nunique()==1)
    sales['Subcategory']=season79_ids(sales.item_id).map(sub).fillna(sales.level_4.astype('string').str.strip().replace('',pd.NA)).fillna('Unmapped')
    sales['Design']=sales.product_search_name.astype('string').str.strip().replace('',pd.NA).fillna('Unmapped')
    sales['Category']=sales.family.fillna('Other / review')
    names=sales.store_name.astype('string').str.strip().replace('',pd.NA)
    sales['Store']=names.groupby(sales.location_id).transform('first').fillna(sales.location_id)
    sales['Store ID']=sales.location_id.astype(str)
    sales['branch']=sales['Store ID'].str.startswith('IDS')&sales.Store.map(sw25_location_role).eq('Branch / unverified')
    sales['missing']=~np.isfinite(sales.sales.astype(float))|~np.isfinite(sales.qty.astype(float))
    return sales

def asp86_summary(df,keys):
    g=df.groupby(keys,dropna=False,sort=False)
    t=g[['qty','sales']].sum(min_count=1).rename(columns={'qty':'Net units','sales':'Net sales (PKR)'})
    missing=g.missing.any()
    t.loc[missing,'Net sales (PKR)']=np.nan
    t['ASP (PKR)']=t['Net sales (PKR)']/t['Net units'].where(t['Net units'].gt(0)&t['Net sales (PKR)'].ge(0))
    t['Status']=np.select([missing,t['Net units'].le(0),t['Net sales (PKR)'].lt(0)],['Incomplete data','No positive net units','Negative sales'],default='Eligible')
    return t.reset_index()

def asp86_page(st,root,load_live):
    try:
        raw,master,stamp=load_live()
        d=asp86_transactions(raw,master,root)
    except Exception:
        st.error('Store ASP could not load the retail sales or product data. Check the Overview database connection and the product master.')
        return
    if d.empty:st.info('No dated sales records available.');return
    lo,hi=d.sales_date.min().date(),d.sales_date.max().date()
    st.caption(f'Net sales including tax ÷ net units sold · Returns included · Reporting data through {hi:%d %b %Y}')
    a,b,c=st.columns([2,1,1])
    period=a.date_input('Sales period',value=(max(lo,hi-pd.Timedelta(days=29)),hi),min_value=lo,max_value=hi,key='asp86_dates')
    if len(period)!=2:st.info('Select the end date to compare stores.');return
    scope=b.selectbox('Locations',['Retail branches','All locations'],key='asp86_scope')
    minimum=c.number_input('Minimum net units',min_value=1,value=1,step=1,key='asp86_min',help='Increase this to keep very small sales samples out of the ranking.')
    d=d[d.sales_date.between(*map(pd.Timestamp,period))]
    if scope=='Retail branches':
        d=d[d.branch]
        st.caption('Retail branches use IDS codes and exclude locations labelled closed, online, warehouse, agency or corporate sales.')
    if d.empty:st.info('No sales in this selection.');return
    breakdown90=d
    with st.expander('Product filters for ranking'):
        a,b,c=st.columns(3)
        for col,field in zip((a,b,c),('Category','Subcategory','Design')):
            selected=col.multiselect(field,sorted(d[field].dropna().unique()),key='asp86_'+field,placeholder='All')
            if selected:d=d[d[field].isin(selected)]
    if d.empty:st.info('No sales match these filters.');return
    st.subheader('Store ranking')
    profile,limit=controls89(st,'asp',True)
    t=profiles89(st,root,asp86_summary(d,['Store ID','Store']))
    if profile!='All profiles':
        t=t[t['Store profile'].eq(profile)].copy()
        if t.empty:
            if profile=='KIOSK':
                if scope=='Retail branches':st.caption('Choose All locations to include non-IDS kiosk codes.')
                kiosk90(st,root,raw)
            else:st.info('No matching stores. Try All locations or a different sales period.')
            return
    t.loc[t.Status.eq('Eligible')&t['Net units'].lt(minimum),'Status']='Below minimum'
    rank=t[t.Status.eq('Eligible')].copy()
    excluded=t[t.Status.ne('Eligible')]
    def table(q):
        ideas_table88(st,q,hide_index=True,width='stretch',height=min(540,76+35*len(q)),column_config={k:st.column_config.NumberColumn(format='%.2f') for k in q if '(PKR)' in k})
    def download(q,name):
        out=q.copy()
        for k in out.select_dtypes(include=['object','string']):
            out[k]=out[k].map(lambda x:"'"+x if isinstance(x,str) and x.lstrip().startswith(('=','+','-','@')) else x)
        st.download_button('Export CSV',out.to_csv(index=False).encode('utf-8-sig'),name+'.csv','text/csv',key='asp86_'+name)
    if len(excluded):
        with st.expander(f'{len(excluded)} locations outside the ranking'):
            table(excluded);download(excluded,'asp_exclusions')
    if rank.empty:st.info('No eligible stores. Check exclusions or lower the minimum net units.');return
    price='ASP (PKR)'
    avg=rank['Net sales (PKR)'].sum()/rank['Net units'].sum()
    rank=rank.sort_values(['Net sales (PKR)','Net units','Store ID'],ascending=[False,False,True]).reset_index(drop=True)
    rank['Rank']=rank.index+1
    def money(x):return f'PKR {x:,.2f}'
    a,b,c=st.columns(3)
    with a.container(border=True):
        st.metric('Weighted ASP',money(avg));st.caption(f"{len(rank)} stores · {rank['Net units'].sum():,.0f} net units")
    for col,title,v in [(b,'Highest ASP',rank[price].round(2).max()),(c,'Lowest ASP',rank[price].round(2).min())]:
        tied=rank.loc[rank[price].round(2).eq(v)]
        r=tied.iloc[0]
        with col.container(border=True):
            st.metric(title,money(v))
            st.caption(f"{r['Store']} · {r['Store ID']} · {r['Net units']:,.0f} units"+(f' · {len(tied)} tied' if len(tied)>1 else ''))
    st.caption('Rank 1 has the highest net sales in the selected profile. Summary metrics cover all eligible stores in the selection.')
    display=rank[['Rank','Store','Store ID','Store profile','Net sales (PKR)',price,'Net units']].head(limit or len(rank))
    store87_table(st,display);download(display,'store_asp')
    st.subheader('ASP breakdown by store')
    left,right=st.columns([2,1])
    names=dict(zip(rank['Store ID'],rank.Store))
    names['__ALL_STORES__']='All stores'
    if st.session_state.get('asp86_store') not in names:st.session_state.pop('asp86_store',None)
    store=left.selectbox('Store',['__ALL_STORES__']+rank['Store ID'].tolist(),format_func=lambda k:'All stores' if k=='__ALL_STORES__' else f'{names[k]} · {k}',key='asp86_store')
    level=right.radio('Breakdown',['Subcategory','Design'],horizontal=True,key='asp86_level')
    detail89(st,breakdown90,store,level,download,rank['Store ID'].tolist())


WEBSITE_PAGES = (
    ('Retail overview','Overview','overview',':material/dashboard:','Retail performance','Historical sales, inventory and stock conversion.'),
    ('Visual product catalogue','Product catalogue','catalogue',':material/inventory_2:','Product catalogue','Explore actual merchandise performance by product.'),
    ('Predictive sell-through','Design-wise','designs',':material/layers:','Design intelligence','Review expected and actual performance across product designs.'),
    ('Item-wise predictive sell-through','Item-wise','items',':material/bar_chart:','Item intelligence','SKU-level forecasts, movement and sell-through performance.'),
    ('Store-wise predictive sell-through','Store-wise','stores',':material/storefront:','Store Intelligence','Explore stores, designs, variants and cross-store opportunities.'),
    ('IST review','IST recommendations','transfers',':material/swap_horiz:','Inventory rebalancing','Review experimental transfer opportunities across the store network.'),
    ('Demand forecast','Demand Forecasting','demand',':material/insights:','Retail demand forecasting','View stock coverage, forecast sales and additional stock needed.'),
    ('Campaign intelligence','Campaigns','campaigns',':material/event:','Campaign performance','Main campaign performance and trained attribute-based forecasts.'),
    ('Year-End intelligence','Year-End Sale','year-end-sale',':material/calendar_month:','Year-End Sale intelligence','Historical main sale performance and expected sell-through for 19 Dec 2026 – 05 Jan 2027.'),
    ('Store ASP','Store ASP','store-asp',':material/leaderboard:','Average selling price by store','Compare selling prices, sales volumes and product mix.'),
)

def website_brand(root):
    """Use local user-approved artwork if supplied; otherwise use the bundled wordmark."""
    from PIL import Image
    for path in (root/'data'/'branding'/'ideas_logo.png',root/'data'/'branding'/'ideas_wordmark.png'):
        if not path.is_file(): continue
        try:
            with Image.open(path) as im:
                if im.format!='PNG': continue
                im.verify()
            return path,'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode('ascii')
        except (OSError,ValueError): continue
    return None,None


def website_native_brand(st,root):
    """Use the native persistent header, not a second overlay inside the page."""
    _,logo=website_brand(root)
    if logo:
        st.markdown('<style>[data-testid="stHeader"]::before{content:"";background-image:url("'+logo+'")}</style>',unsafe_allow_html=True)


def website_header(st, root, page):
    info=next(x for x in WEBSITE_PAGES if x[0]==page)
    section=escape(info[1])
    title=escape(info[4])
    subtitle=escape(info[5])
    st.markdown(
        '<section class="web33-hero">'
        '<div class="web33-eyebrow"><span class="web33-brand">IDEAS</span><span class="web33-sep">/</span><span>RETAIL INTELLIGENCE</span></div>'
        f'<div class="web33-crumb">Workspace / {section}</div>'
        f'<h1>{title}</h1>'
        f'<p>{subtitle}</p>'
        '</section>',
        unsafe_allow_html=True,
    )


def website_request_top(state):
    """Queue one scroll reset for a deliberate navigation action."""
    state['_ideas_scroll_top_pending']=True


def website_page_change(state,page):
    if state.get('_ideas_last_route')!=page:
        state['_ideas_last_route']=page
        website_request_top(state)


def website_apply_scroll(st):
    """Reset the actual browser scroll container after navigation. No polling or external requests."""
    if not st.session_state.pop('_ideas_scroll_top_pending',False): return
    from uuid import uuid4
    token=uuid4().hex
    script="""<script>
    // Unique request: TOKEN
    (() => {
      try {
        const w=window.parent, d=w.document;
        const reset=()=>{
          const nodes=new Set([d.scrollingElement,d.documentElement,d.body]);
          d.querySelectorAll('[data-testid="stMain"], [data-testid="stAppViewContainer"], [data-testid="stMainBlockContainer"], [data-testid="stApp"], section.main').forEach(e=>nodes.add(e));
          let e=window.frameElement;
          while(e){nodes.add(e);e=e.parentElement;}
          nodes.forEach(n=>{if(n && !n.closest('[data-testid="stSidebar"]')) n.scrollTop=0;});
          w.scrollTo(0,0);
        };
        reset(); w.requestAnimationFrame(()=>{reset();w.requestAnimationFrame(reset);});
        w.setTimeout(reset,100); w.setTimeout(reset,250);
      } catch(e) { /* A browser may disallow same-origin frame access; navigation still works. */ }
    })();
    </script>""".replace('TOKEN',token)
    if callable(getattr(st,'iframe',None)):
        st.iframe(script,height=1)
    else:
        from streamlit.components.v1 import html
        html(script,height=0,scrolling=False)


def website_footer(st):
    st.markdown('<footer class="web30-footer"><div><strong>IDEAS · Retail Intelligence</strong><small>Merchandise analytics / Footwear &amp; Bags</small></div><div><span>Internal decision support</span><small>Saved forecasts · Review before action · V94</small></div></footer>',unsafe_allow_html=True)


def website_ist_workspace(st,root):
    """Network-wide review of the exact existing IST algorithm. No stock movements."""
    import json
    st.markdown(sw22_style(),unsafe_allow_html=True)
    base=root/'reports'/'outcome_1'/'storewise_sell_through'/'runs'
    run=meta=None
    for path in sorted(base.glob('*/manifest.json'),reverse=True):
        try:
            m=json.loads(path.read_text(encoding='utf-8'))
            if m.get('status')=='complete' and m.get('run_id')==path.parent.name:
                run,meta=path.parent,m; break
        except (OSError,ValueError): continue
    refreshed,rm=latest_dec15_run(root)
    if refreshed is not None:run,meta=refreshed,rm
    if run is None:
        st.info('Run Notebook 15 through its final export cell to load IST opportunities.'); return
    st.caption('Planning snapshot: '+str(meta.get('updated_as_of','Unknown'))+' · Remaining December · Same Item ID only')
    st.warning('Review only. Inventory is a saved snapshot, not live transferable stock. Confirm available stock, reservations, receipts, branch status and transport before approving a transfer.')
    try:
        if not meta.get('assume_complete_sales_export') or not meta.get('no_net_receipts_scenario'):
            raise ValueError('Forecast assumptions not supported for IST review.')
        mtd,names=sw22_load(root,run,meta,SW22_MODES[0],None)
        upd,_=sw22_load(root,run,meta,SW22_MODES[3],'full')
        for frame in (mtd,upd):
            dates=frame.loc[frame['as_of_date'].notna(),'as_of_date'].astype(str)
            if not dates.eq(meta['updated_as_of']).all(): raise ValueError('Mismatched forecast cutoff in saved exports')
        plan,eligible=sw22_ist(mtd,upd)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        st.warning('IST planning unavailable: '+str(exc)); return
    st.caption('The existing transfer engine protects donor demand plus a 25% safety buffer, requires stronger destination sell-through and a projected shortage, and prevents double allocation. All routes are computed together before applying filters.')
    c=st.columns(4)
    c[0].metric('Candidate routes',f'{len(plan):,}')
    c[1].metric('Suggested units',fmt(plan.units.sum()))
    c[2].metric('Distinct SKUs',f'{plan.item_id.nunique():,}')
    c[3].metric('Eligible store-SKU pairs',f'{len(eligible):,}')
    if plan.empty:
        st.info('No qualifying transfer opportunities under the current rules and saved inventory. Missing forecasts and unknown stock are not treated as zero.'); return
    q=plan.copy()
    q['source']=q.from_store.map(names).fillna(q.from_store)
    q['destination']=q.to_store.map(names).fillna(q.to_store)
    attrs=mtd[['item_id','product_name','product_search_name']].drop_duplicates('item_id')
    q=q.merge(attrs,on='item_id',how='left',validate='many_to_one')
    term=st.text_input('Find a transfer',placeholder='Item ID, design, product or store',key='web30_ist_search').strip()
    if term:
        mask=pd.Series(False,index=q.index)
        for key in ['item_id','product_name','product_search_name','source','destination','from_store','to_store']:
            mask|=q[key].astype('string').str.contains(term,case=False,regex=False,na=False)
        q=q.loc[mask]
    q=q.sort_values(['units','item_id','from_store','to_store'],ascending=[False,True,True,True])
    st.markdown('#### Proposed transfers')
    st.caption('Stock-after values follow the original network allocation order, even when the list is sorted or filtered. A subset is not a new independent transfer plan.')
    if q.empty:
        st.info('No transfer candidates match this search.'); return
    fields=['item_id','product_name','product_search_name','source','destination','units','from_actual_st','to_actual_st','from_stock_after','to_stock_after','uncovered_need_after']
    cfg={'item_id':'Item ID','product_name':'Product','product_search_name':'Design','source':'From store','destination':'To store','units':'Suggested units','from_actual_st':st.column_config.NumberColumn('Source ST',format='percent'),'to_actual_st':st.column_config.NumberColumn('Destination ST',format='percent'),'from_stock_after':'Source stock after','to_stock_after':'Destination stock after','uncovered_need_after':'Uncovered need after'}
    ideas_table88(st,q[fields],hide_index=True,width="stretch",column_config=cfg)
    st.download_button('Export transfer review',q.to_csv(index=False).encode('utf-8-sig'),'ist_network_review.csv','text/csv',key='web30_ist_export')
    with st.expander('Planning assumptions & data quality'):
        st.write('Recommendations reuse the existing V29 experimental transfer algorithm, not an independent optimization or causal sales-uplift model. The safety buffer is provisional; costs, lead times and reservations are not included.')
        st.caption(f'{len(eligible):,} store-SKU pairs meet the input checks. Review all suggested routes together before acting.')




# Embedded Demand Forecasting workspace: isolated to avoid altering existing dashboard globals.
def fast_sum_agg(frame,keys,agg,dropna=True):
    """For named aggregations using sum(min_count=1), use pandas' grouped sum in one pass."""
    grouped=frame.groupby(keys,sort=False,dropna=dropna)
    sums={k:v[0] for k,v in agg.items() if callable(v[1])}
    others={k:v for k,v in agg.items() if k not in sums}
    out=grouped.agg(**others) if others else pd.DataFrame(index=grouped.size().index)
    if sums:
        values=grouped[list(dict.fromkeys(sums.values()))].sum(min_count=1)
        for k,col in sums.items():
            out[k]=values[col]
    return out[list(agg)].reset_index()


def _build_demand_workspace_v46():
    """Read-only Outcome 2 dashboard. Reads immutable Notebook 20 exports, never places orders."""
    from pathlib import Path
    import hashlib
    import json
    import io
    from html import escape
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go

    KEY=['horizon','item_id','location_id']
    NUM=['horizon','onhand','l7d_net_units','l30d_net_units','l60d_net_units','avg_sale_7d','stock_days','forecast_units','forecast_daily_rate','forecast_stock_days','draft_required_units','baseline_gross_units','baseline_excel_required_units','baseline_planning_required_units','reviewable_draft_units','projected_remaining_no_refill','days_after_draft_refill','scenario_received_units','scenario_sent_units','protected_donor_units','scenario_donor_surplus','scenario_stock_after_ist','scenario_warehouse_request_units','reviewable_warehouse_request_units','approved_demand_units','approved_ist_units','approved_warehouse_units','warehouse_available_units']
    BOOL=['stock_valid','horizon_inversion','forecast_review_pass','scenario_eligible','commercially_approved']
    MOVNUM=['horizon','scenario_transfer_units','donor_protected_units','donor_physical_stock_before','donor_physical_stock_after','recipient_draft_gap_before','recipient_draft_gap_after']
    TEXT=['item_id','location_id','store_name','priority','model_method','scenario_hold_reason','as_of_date','forecast_start','forecast_end']
    GATENUM=['horizon','selected_test_wape','ros7_test_wape','best_baseline_test_wape']

    def require(ok,msg):
        if not ok: raise ValueError(msg)
    def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
    def manifest(p):
        m=json.loads((p/'manifest.json').read_text(encoding='utf-8'))
        require(m.get('status')=='complete' and m.get('run_id')==p.name,'Incomplete or mismatched run manifest')
        return m
    def num(s):
        v=pd.to_numeric(s.mask(s.eq('')),errors='raise').astype(float)
        require(not np.isinf(v).any(),'Infinite value in export')
        return v
    def flag(s):
        v=s.astype(str).str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False})
        require(v.notna().all(),'Invalid boolean in export')
        return v.astype(bool)
    def read_verified(run,m,name):
        p=run/name
        require(sha(p)==m['sha256'][name],f'File changed since export: {name}')
        x=pd.read_csv(p,dtype=str,keep_default_na=False)
        require(len(x)==m['files'][name],f'Row count mismatch: {name}')
        return x

    def load_run(run):
        run=Path(run); m=manifest(run)
        require(m['horizons']==[30,45] and m['commercially_approved'] is False,'Unsupported planning status')
        rr=run.parent.parent/'replenishment_runs'/m['replenishment_run_id']
        rm=manifest(rr)
        require(sha(rr/'manifest.json')==m['replenishment_manifest_sha256'],'Linked Notebook 19 manifest changed')
        for k in ('as_of_date','horizons','selected_methods','model_run_id','baseline_run_id','feature_run_id','source_storewise_run_id'):
            require(rm[k]==m[k],f'Notebook 19/20 mismatch: {k}')
        mr=run.parent.parent/'model_runs'/m['model_run_id']; mm=manifest(mr)
        require(sha(mr/'manifest.json')==rm['model_manifest_sha256'],'Linked Notebook 18 manifest changed')
        require(mm['selected_methods']==m['selected_methods'] and mm['as_of_date']==m['as_of_date'],'Model run mismatch')
        q=read_verified(run,m,'item_store_optimization.csv'); moves=read_verified(run,m,'ist_scenarios.csv'); gates=read_verified(run,m,'model_review_gates.csv')
        for d,cols in [(q,NUM),(moves,MOVNUM),(gates,GATENUM)]:
            for c in cols: d[c]=num(d[c])
            d['horizon']=d.horizon.astype(int)
        for c in BOOL:q[c]=flag(q[c])
        for d,cols in [(moves,['forecast_review_pass','commercially_approved']),(gates,['all_gates_pass','commercially_approved'])]:
            for c in cols:d[c]=flag(d[c])
        for c in TEXT: require(c in q,f'Missing column: {c}')
        require(set(q.horizon)=={30,45} and not q.duplicated(KEY).any() and q.groupby(['item_id','location_id']).size().eq(2).all(),'Invalid planning roster')
        require(q[['item_id','location_id']].ne('').all().all(),'Missing SKU or location')
        require(not q.commercially_approved.any() and not moves.commercially_approved.any() and not gates.commercially_approved.any(),'Unexpected approved rows')
        require(q[['approved_demand_units','approved_ist_units','approved_warehouse_units','warehouse_available_units']].isna().all().all(),'Unexpected approved or warehouse quantities')
        require(set(gates.horizon)=={30,45} and not gates.horizon.duplicated().any(),'Invalid model review gates')
        cut=pd.Timestamp(m['as_of_date'])
        require(pd.to_datetime(q.as_of_date).eq(cut).all() and pd.to_datetime(q.forecast_start).eq(cut+pd.Timedelta(days=1)).all() and pd.to_datetime(q.forecast_end).eq(cut+pd.to_timedelta(q.horizon,unit='D')).all(),'Forecast dates mismatch')
        require(q.stock_valid.eq(q.onhand.notna()&q.onhand.ge(0)).all(),'Invalid stock flags')
        require(q.forecast_units.dropna().ge(0).all(),'Negative forecast')
        valid=q.stock_valid&q.forecast_units.notna()
        expected=np.ceil((q.forecast_units-q.onhand-1e-10).clip(lower=0)).where(valid)
        require(np.allclose(expected,q.draft_required_units,equal_nan=True),'Draft gap formula mismatch')
        require(np.allclose(q.baseline_gross_units,q.avg_sale_7d*q.horizon,equal_nan=True),'Baseline demand formula mismatch')
        for h in (30,45):
            g=gates.loc[gates.horizon.eq(h)].iloc[0]; z=q.loc[q.horizon.eq(h)]
            require(g.selected_method==m['selected_methods'][str(h)] and z.model_method.eq(g.selected_method).all() and z.forecast_review_pass.eq(g.all_gates_pass).all(),'Model gate mismatch')
        eligible=q.scenario_eligible
        require((~eligible| (valid&q.forecast_units.gt(0)&~q.horizon_inversion)).all(),'Invalid scenario eligibility')
        require(q.loc[~eligible,['scenario_received_units','scenario_sent_units']].eq(0).all().all(),'Ineligible stock transfer')
        require(q.loc[~eligible,'scenario_warehouse_request_units'].isna().all(),'Ineligible warehouse request')
        require(q.loc[~q.forecast_review_pass,'reviewable_warehouse_request_units'].isna().all(),'Failed-gate warehouse request')
        require(q.scenario_received_units.ge(0).all() and q.scenario_sent_units.ge(0).all(),'Negative transfer')
        require(q.scenario_received_units.le(q.draft_required_units.fillna(0)).all() and q.scenario_sent_units.le(q.scenario_donor_surplus.fillna(0)).all(),'Transfer exceeds stock or shortage')
        require(not (q.scenario_received_units.gt(0)&q.scenario_sent_units.gt(0)).any(),'SKU pair both sends and receives')
        require(np.allclose(q.loc[eligible,'draft_required_units'],q.loc[eligible,'scenario_received_units']+q.loc[eligible,'scenario_warehouse_request_units']),'Warehouse residual mismatch')
        require(np.allclose(q.scenario_stock_after_ist,(q.onhand+q.scenario_received_units-q.scenario_sent_units).where(eligible),equal_nan=True),'Stock conservation mismatch')
        donor=q.scenario_sent_units.gt(0)
        require(q.loc[donor,'scenario_stock_after_ist'].ge(q.loc[donor,'protected_donor_units']-1e-8).all(),'Donor reserve violated')
        require(moves.scenario_transfer_units.gt(0).all() and moves.donor_location_id.ne(moves.recipient_location_id).all(),'Invalid transfer route')
        for side,col in [('donor','scenario_sent_units'),('recipient','scenario_received_units')]:
            a=moves.groupby(['horizon','item_id',side+'_location_id']).scenario_transfer_units.sum(); a.index=a.index.set_names(KEY)
            b=q.set_index(KEY)[col]
            require(a.index.isin(b.index).all() and np.allclose(b,a.reindex(b.index,fill_value=0)),f'{side} transfer reconciliation failed')
        return m,q,moves,gates

    def load_dec15_plan(run,m):
        m=dict(m,source_storewise_run_id=run.name,as_of_date=m['updated_as_of'])
        require(m.get('commercially_approved') is False and m['as_of_date']=='2026-12-15','Invalid December refresh')
        q=read_verified(run,m,'adaptive_planning_snapshot.csv')
        for c in ['onhand','l7d_net_units','l15d_net_units','l30d_net_units','l60d_net_units']:q[c]=num(q[c])
        q['stock_valid']=flag(q.stock_valid)
        require(q.stock_valid.eq(q.onhand.notna()&q.onhand.ge(0)).all() and not q.duplicated(['item_id','location_id']).any(),'Invalid refreshed stock keys')
        require(q[['item_id','location_id']].ne('').all().all() and q.location_id.str.startswith('IDS').all(),'Invalid refreshed planning scope')
        q['avg_sale_7d']=q.l7d_net_units/7
        q=pd.concat([q.assign(horizon=h) for h in (16,30,45)],ignore_index=True)
        moves=pd.DataFrame(columns=['horizon','item_id','donor_location_id','recipient_location_id'])
        return m,q,moves,None

    def fmt(x): return 'N/A'  if pd.isna(x) else f'{x:,.2f}'.rstrip('0').rstrip('.')
    def total(x): return x.sum(min_count=1)
    def aggregate(q):
        comparable=q.stock_valid&q.forecast_units.notna()&q.baseline_gross_units.notna()
        return dict(stock=total(q.onhand.where(q.stock_valid)),forecast=total(q.forecast_units),gap=total(q.draft_required_units),baseline=total(q.baseline_gross_units.where(comparable)),selected=total(q.forecast_units.where(comparable)),baseline_gap=total(q.baseline_planning_required_units),critical=int(q.priority.isin(['Observed out of stock','Critical (<7 days)']).sum()),valid_stock=int(q.stock_valid.sum()),comp=int(comparable.sum()),unknown=int(q.draft_required_units.isna().sum()))

    def safe_export(q):
        x=q.copy()
        for c in x.select_dtypes(include=['object','string']):
            x[c]=x[c].map(lambda v:"'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v)
        return x

    def excel_bytes(q):
        # User-facing register export. Preserve identifiers as strings, blanks as blanks; prevent formula injection.
        out=io.BytesIO(); x=safe_export(q)
        with pd.ExcelWriter(out,engine='openpyxl') as w:
            x.to_excel(w,index=False,sheet_name='Planning register'); ws=w.sheets['Planning register']; ws.freeze_panes='D2'; ws.auto_filter.ref=ws.dimensions
            from openpyxl.styles import Font, PatternFill
            from openpyxl.utils import get_column_letter
            for c in ws[1]: c.fill=PatternFill('solid',fgColor='172B4B'); c.font=Font(color='FFFFFF',bold=True)
            for i,c in enumerate(x.columns,1): ws.column_dimensions[get_column_letter(i)].width=min(35,max(13,len(str(c))+3))
        return out.getvalue()

    LABELS={'item_id':'Item ID','location_id':'Store ID','store_name':'Store','product_name':'Product','product_search_name':'Design','invent_color':'Colour','invent_size':'Size','gender':'Gender','family':'Products','onhand':'Physical on hand','l7d_net_units':'L7D net sales','l30d_net_units':'L30D net sales','l60d_net_units':'L60D net sales','avg_sale_7d':'Avg sale / day (7d)','stock_days':'Historical stock days','forecast_stock_days':'Forecast stock days','forecast_units':'Selected forecast units','baseline_gross_units':'ROS-7 demand','baseline_excel_required_units':'Excel stock required','baseline_planning_required_units':'Baseline draft refill','draft_required_units':'Forecast draft refill','priority':'Priority','model_method':'Method','forecast_review_pass':'Model gates pass','horizon_inversion':'Horizon conflict','scenario_hold_reason':'Scenario status','scenario_received_units':'IST received','scenario_sent_units':'IST sent','scenario_warehouse_request_units':'Warehouse draft request','reviewable_warehouse_request_units':'Gate-passing request','scenario_stock_after_ist':'Stock after IST','projected_remaining_no_refill':'Remaining without refill','days_after_draft_refill':'Days after draft refill','as_of_date':'Stock/sales cutoff','forecast_start':'Forecast start','forecast_end':'Forecast end'}
    FIELDS=['item_id','location_id','store_name','product_name','product_search_name','invent_color','invent_size','gender','family','onhand','l7d_net_units','l30d_net_units','l60d_net_units','avg_sale_7d','stock_days','baseline_gross_units','baseline_excel_required_units','baseline_planning_required_units','forecast_units','forecast_stock_days','draft_required_units','projected_remaining_no_refill','days_after_draft_refill','priority','model_method','forecast_review_pass','horizon_inversion','scenario_hold_reason','as_of_date','forecast_start','forecast_end']

    def register(st,q,cols,key):
        d=q[[c for c in cols if c in q]].rename(columns=LABELS)
        cfg={LABELS.get(c,c):st.column_config.NumberColumn(format='%.2f') for c in d.columns if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c])}
        # Format by renamed columns; leave actual numeric data intact.
        ideas_table88(st,d,hide_index=True,width="stretch",column_config=cfg)
        if len(d):
            if st.button('Prepare Excel export',key=key+'_prepare'):
                st.session_state[key+'_xlsx']=(d.to_csv(index=False),excel_bytes(d))
            saved=st.session_state.get(key+'_xlsx')
            if saved and saved[0]==d.to_csv(index=False):
                st.download_button('Download Excel register',saved[1],file_name=key+'.xlsx',mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key=key+'_xlsx_download')
            st.download_button('Download CSV register',safe_export(d).to_csv(index=False).encode('utf-8-sig'),file_name=key+'.csv',mime='text/csv',key=key+'_csv')

    def bar(st,d,label,cols,names,key):
        fig=go.Figure()
        for c,name,color in zip(cols,names,['#296A64','#385B8B','#BD8952']):
            fig.add_bar(y=d[label],x=d[c],name=name,orientation='h',marker_color=color,text=[fmt(x) if pd.notna(x) else '' for x in d[c]],textposition='outside',cliponaxis=False)
        fig.update_layout(barmode='group',height=max(270,45*len(d)+100),margin=dict(l=10,r=50,t=35,b=20),paper_bgcolor='white',plot_bgcolor='white',legend=dict(orientation='h',y=1.10),font=dict(color='#172B4B',size=12))
        fig.update_yaxes(autorange='reversed',automargin=True); fig.update_xaxes(title='Units',gridcolor='#E7EBF3',rangemode='tozero')
        st.plotly_chart(fig,width="stretch",key=key,config={'displayModeBar':False})

    def card(st,r,photos):
        with st.container(border=True):
            a,b=st.columns([1,2.8]); photo=photos.get(str(r.item_id))
            with a:
                if photo is not None:
                    st.image(photo.image_url,width="stretch")
                    if photo.source_item_id!=r.item_id:st.caption('Representative SKU '+photo.source_item_id)
                else:st.caption('Photo not mapped')
            with b:
                st.markdown('**'+escape(str(r.product_name or r.item_id))+'**')
                st.caption(f'{r.item_id} · {r.product_search_name} · {r.invent_color} · {r.invent_size}')
                st.caption(f'{r.store_name} · {r.location_id}')
                st.write(str(r.priority))
            c=st.columns(3)
            for col,(l,v) in zip(c,[('On hand',r.onhand),('Daily ROS',r.avg_sale_7d),('Stock days (forecast)',r.forecast_stock_days)]):col.metric(l,fmt(v))
            c=st.columns(2)
            c[0].metric('ROS-7 demand',fmt(r.baseline_gross_units));c[1].metric('Selected forecast',fmt(r.forecast_units))
            c=st.columns(2)
            c[0].metric('Baseline draft refill',fmt(r.baseline_planning_required_units));c[1].metric('Forecast draft refill',fmt(r.draft_required_units))
            st.caption('Review only · '+str(r.model_method)+' · '+('Test gates passed' if r.forecast_review_pass else 'Test gates not passed'))

    # Business-facing adaptive 15/30/60-day register. Saved model forecasts and review gates are unchanged.
    META=['item_id','product_search_name','product_name','family','invent_color','invent_size']
    SALES=['l60d_net_units','l30d_net_units','l15d_net_units']
    PAIR=['item_id','location_id']



    def safe_error(e):
        if isinstance(e,(ValueError,KeyError,FileNotFoundError,ImportError)):
            return type(e).__name__+': '+str(e)
        orig=getattr(e,'orig',None)
        state=getattr(orig,'sqlstate',None) or getattr(orig,'pgcode',None)
        return type(e).__name__+(' (SQLSTATE '+str(state)+')' if state else '')+'; check PostgreSQL connection, table permissions and existing virtual environment'


    def load_sales_windows(root, cutoff, source_storewise_run_id):
        """Use the same historical and staged December sources as the planning run.
        Never join or sum stock here; preserve signed sales and the saved cutoff.
        """
        from dotenv import load_dotenv
        from sqlalchemy import create_engine, URL, text
        import os
        root=Path(root); cut=pd.Timestamp(cutoff).normalize()
        start=cut-pd.Timedelta(days=59); boundary=pd.Timestamp('2026-12-01')
        parts=[]
        if start<boundary:
            load_dotenv(root/'.env',override=True)
            required=['DB_HOST','DB_PORT','DB_NAME','DB_USER','DB_PASSWORD']
            require(all(os.getenv(k) for k in required),'Required DB settings missing in .env')
            url=URL.create('postgresql+psycopg',username=os.environ['DB_USER'],password=os.environ['DB_PASSWORD'],host=os.environ['DB_HOST'],port=int(os.environ['DB_PORT']),database=os.environ['DB_NAME'])
            engine=create_engine(url,connect_args={'connect_timeout':10,'options':'-c default_transaction_read_only=on -c statement_timeout=120000'})
            try:
                with engine.connect() as conn:
                    hist=pd.read_sql(text('SELECT sales_date, item_id, location_id, SUM(qty) AS net_units FROM raw.retail_sales_history WHERE sales_date >= :start AND sales_date < :end GROUP BY 1,2,3'),conn,params={'start':start.date(),'end':min(boundary,cut+pd.Timedelta(days=1)).date()})
                parts.append(hist)
            finally: engine.dispose()
        if cut>=boundary:
            source=root/'reports'/'outcome_1'/'storewise_sell_through'/'runs'/str(source_storewise_run_id)
            sm=manifest(source)
            require(sm.get('assume_complete_sales_export') is True,'Staged sales export completeness was not confirmed')
            require(pd.Timestamp(sm['sales_through'])>=cut,'Staged sales end before planning cutoff')
            name='december_sales_staged.csv'; path=source/name
            if name in sm.get('sha256',{}):require(sha(path)==sm['sha256'][name],'Staged December sales changed since export')
            dec=pd.read_csv(path,dtype={'item_id':str,'location_id':str},keep_default_na=False,usecols=['sales_date',*PAIR,'net_units'])
            require(len(dec)==sm['files'][name],'Staged December sales row count mismatch')
            dec['sales_date']=pd.to_datetime(dec.sales_date,errors='raise').dt.normalize()
            require(dec.sales_date.ge(boundary).all(),'Staged December file overlaps historical sales')
            parts.append(dec)
        require(bool(parts),'No daily sales sources found')
        return sales_windows(pd.concat(parts,ignore_index=True),cut)


    def sales_windows(d,cutoff):
        """Sum signed units over inclusive calendar-day windows, no estimates."""
        d=d.copy(); cut=pd.Timestamp(cutoff).normalize()
        d['sales_date']=pd.to_datetime(d.sales_date,errors='raise').dt.normalize()
        for c in PAIR:
            require(d[c].notna().all(),f'Missing {c} in daily sales')
            d[c]=d[c].astype(str).str.strip()
            if c=='location_id':d[c]=d[c].str.upper()
            require(d[c].ne('').all(),f'Blank {c} in daily sales')
        d['net_units']=pd.to_numeric(d.net_units,errors='raise')
        require(d.sales_date.notna().all() and np.isfinite(d.net_units).all(),'Invalid dated sales quantities')
        d=d.loc[d.sales_date.between(cut-pd.Timedelta(days=59),cut)]
        days=pd.date_range(cut-pd.Timedelta(days=14),cut)
        missing=days[~days.isin(d.sales_date.unique())]
        require(not len(missing),'Missing daily sales dates: '+', '.join(missing.strftime('%Y-%m-%d')))
        # Multiple signed December transaction lines for an item/store/day are expected.
        result=[]
        for n in (7,15,30,60):
            result.append(d.loc[d.sales_date.ge(cut-pd.Timedelta(days=n-1))].groupby(PAIR).net_units.sum().rename(f'actual_{n}d'))
        return pd.concat(result,axis=1).fillna(0).reset_index()


    def attach_15day(q,windows):
        """Reconcile reconstructed overlapping windows to the immutable Notebook 20
        totals. Unknown/mismatched rows retain unknown demand, rather than fake zero.
        """
        x=q.copy()
        if windows is None:
            x['l15d_net_units']=np.nan
            x['avg_sale_15d']=np.nan
            return x
        require(not windows.duplicated(PAIR).any(),'Duplicate reconstructed sales keys')
        keys=x[PAIR].copy()
        keys['item_id']=keys.item_id.astype(str).str.strip()
        keys['location_id']=keys.location_id.astype(str).str.strip().str.upper()
        a=windows.set_index(PAIR).reindex(pd.MultiIndex.from_frame(keys),fill_value=0)
        a.index=x.index
        # The source completeness condition permits absent transaction pairs to mean zero.
        # The saved 7/30/60-day totals must agree wherever they are available.
        ok=x.l7d_net_units.notna() & x.l30d_net_units.notna()
        for n in (7,30,60):
            old=x[f'l{n}d_net_units']
            ok &= old.isna() | np.isclose(old,a[f'actual_{n}d'],rtol=0,atol=1e-8)
        x['l15d_net_units']=a.actual_15d.where(ok)
        # Negative net movement is displayed but is not a usable demand rate.
        x['avg_sale_15d']=(x.l15d_net_units/15).where(x.l15d_net_units.ge(0))
        return x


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

    def business_register(q,h,network):
        """Pool signed sales at the displayed item grain before selecting a window.
        Stock and sales completeness are tracked independently for each window.
        All-store rows are pooled SKU scenarios, not executable branch requests.
        """
        x=q.copy()
        x['known_stock']=x.onhand.where(x.stock_valid)
        for n in (15,30,60):
            x[f'complete_{n}d']=np.isfinite(x[f'l{n}d_net_units'])
        if network:
            agg={c:(c,'first') for c in META if c!='item_id'}
            agg.update({c:(c,lambda v:v.sum(min_count=1)) for c in SALES})
            agg.update(known_stock=('known_stock',lambda v:v.sum(min_count=1)),pairs=('item_id','size'),valid_pairs=('stock_valid','sum'))
            agg.update({f'complete_{n}d':(f'complete_{n}d','all') for n in (15,30,60)})
            x=fast_sum_agg(x,['item_id'],agg)
            x['stock_complete']=x.valid_pairs.eq(x.pairs)
            x['l15d_net_units']=x.l15d_net_units.where(x.complete_15d)
        else:
            x['stock_complete']=x.stock_valid
        x['invent_size']=filter_values(x.invent_size)
        return finish_register(adaptive_sales_rate(x),h,['item_id']+([] if network else ['location_id']))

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


    def design_keys(network):
        return ['family','_design_key']+([] if network else ['location_id'])

    def with_design_key(q):
        x=q.copy(); code=filter_values(x.product_search_name)
        # Do not collapse unrelated items that have no design metadata.
        missing=code.eq('—')
        x['_design_key']=('D:'+code).where(~missing,'I:'+x.item_id.astype(str))
        x['product_search_name']=code.where(~missing,'Unknown design · '+x.item_id.astype(str))
        return x

    def design_register(q,h,network):
        """Pool the exact Item-wise sales and stock subtotals, then select one
        adaptive window for the design. Never sum rates with different bases.
        Partial subtotals remain visible; only complete windows can drive demand.
        """
        items=with_design_key(business_register(q,h,network))
        keys=design_keys(network)
        agg={c:(c,lambda v:v.sum(min_count=1)) for c in SALES}
        agg.update(product_search_name=('product_search_name','first'),variant_count=('item_id','nunique'),known_stock=('known_stock',lambda v:v.sum(min_count=1)),pairs=('item_id','size'),valid_pairs=('stock_complete','sum'),known_15d=('complete_15d','sum'),known_30d=('complete_30d','sum'),known_60d=('complete_60d','sum'))
        if not network:agg['store_name']=('store_name','first')
        x=fast_sum_agg(items,keys,agg)
        x['stock_complete']=x.valid_pairs.eq(x.pairs)
        for n in (15,30,60):x[f'complete_{n}d']=x[f'known_{n}d'].eq(x.pairs)
        x['sales_complete']=x.complete_15d
        x['sales_coverage']=x.known_15d.astype(str)+' / '+x.pairs.astype(str)
        x['stock_data']=x.valid_pairs.astype(str)+' / '+x.pairs.astype(str)
        x=finish_register(adaptive_sales_rate(x),h,keys)
        x.loc[~x.sales_complete & x.known_15d.gt(0),'business_status']='Partial sales / check'
        return x

    def expand_design_selection(full_scope,matching):
        """Variant filters select designs; include every recorded variant of those designs
        within the same category, store, gender and horizon scope."""
        keys=design_keys(True)
        wanted=pd.MultiIndex.from_frame(with_design_key(matching)[keys])
        return full_scope.loc[pd.MultiIndex.from_frame(with_design_key(full_scope)[keys]).isin(wanted)]

    def design_audit_rows(q,network,h=45):
        """Exact Item-wise rows, including incomplete stock and signed sales."""
        x=business_register(q,h,network).copy()
        if not network:
            x['pairs']=1
            x['valid_pairs']=x.stock_valid.astype(int)
        return x

    def design_photos(q,d,photos,network):
        # Pick an existing matching SKU photo from the filtered variants only.
        # Prefer highest 15-day sales; break ties by Item ID; skip unmapped images.
        keys=design_keys(network)
        x=with_design_key(q)
        agg={c:(c,'first') for c in ['product_search_name','product_name','invent_color']}
        agg['l15d_net_units']=('l15d_net_units',lambda v:v.sum(min_count=1))
        x=fast_sum_agg(x,keys+['item_id'],agg)
        x=x.sort_values(['l15d_net_units','item_id'],ascending=[False,True],na_position='last',kind='stable')
        x['image_url']=[mapped_photo(r,photos) for r in x.itertuples(index=False)]
        chosen=x.loc[x.image_url.notna()].drop_duplicates(keys).set_index(keys).image_url
        return chosen.reindex(pd.MultiIndex.from_frame(d[keys])).to_numpy()

    def filter_values(s):
        return s.fillna('').astype(str).str.strip().replace({'None':'—','none':'—','nan':'—','<NA>':'—','null':'—','':'—'})


    def product_filter(st,scope,col,label,key):
        values=filter_values(scope[col]); opts=sorted(values.unique().tolist(),key=str.casefold)
        if key in st.session_state:
            current=st.session_state[key]
            clean=[v for v in current if v in opts]
            if clean!=current:st.session_state[key]=clean
        picked=st.multiselect(label,opts,key=key,placeholder='All '+label.lower()+'s' if label!='Size' else 'All sizes')
        return scope.loc[values.isin(picked)] if picked else scope


    def mapped_photo(r,photos):
        """Catalogue exact item or verified matching design/colour/name only."""
        records=photos.get(str(r.item_id),[])
        if not isinstance(records,(list,tuple)):records=[records]
        def norm(v):
            if pd.isna(v):return ''
            s=' '.join(str(v).casefold().split())
            return '' if s in ('none','nan','<na>','unknown','—') else s
        for rec in records:
            if not valid_image_url(rec.image_url):continue
            if rec.source_item_id==str(r.item_id):return rec.image_url
            pairs=[(rec.design,r.product_search_name),(rec.colour,r.invent_color),(rec.name,r.product_name)]
            if all(norm(a) and norm(a)==norm(b) for a,b in pairs):return rec.image_url
        return None

    def detail_scope(q,chosen,network):
        x=with_design_key(q)
        mask=pd.Series(True,index=x.index)
        for k in design_keys(network):mask &= x[k].eq(chosen[k])
        return x.loc[mask].copy()

    def detail_route_filter(plan,ids,store,source,destination):
        x=plan.loc[plan.item_id.isin(ids)].copy()
        if store is not None:x=x.loc[x[source].eq(store)|x[destination].eq(store)]
        return x

    def detail_flow(st,plan, names, key):
        # Preserve the engine's original sequence; stock-after values are sequential.
        if plan.empty:return
        pages=max(1,(len(plan)+5)//6)
        p=st.selectbox('Transfer workflow page',list(range(1,pages+1)),format_func=lambda n:f'Page {n} of {pages}',key=key+'_page')
        for r in plan.iloc[(p-1)*6:p*6].itertuples(index=False):
            src=escape(str(names.get(r.from_store,r.from_store))); dst=escape(str(names.get(r.to_store,r.to_store)))
            item=escape(str(r.item_id)); sid=escape(str(r.from_store)); tid=escape(str(r.to_store))
            st.markdown(f'''<div style="background:white;border:1px solid #dce5ea;border-radius:12px;padding:16px;margin:8px 0;color:#17342e">
            <div style="font-size:13px;font-weight:700;color:#526879;margin-bottom:12px">SKU {item} · PROPOSED TRANSFER</div>
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
              <div style="flex:2;min-width:150px;padding:12px;background:#eef4f8;border-radius:8px"><small>FROM · {sid}</small><br><b>{src}</b><br>Stock {fmt(r.from_stock)} → {fmt(r.from_stock_after)}<br><small>Protected reserve {fmt(r.from_reserve)}</small></div>
              <div style="flex:1;min-width:100px;text-align:center;color:#296A64"><b>{fmt(r.units)} units</b><br><span style="font-size:32px">→</span><br><small>Same Item ID</small></div>
              <div style="flex:2;min-width:150px;padding:12px;background:#e8f3ee;border-radius:8px"><small>TO · {tid}</small><br><b>{dst}</b><br>Stock {fmt(r.to_stock)} → {fmt(r.to_stock_after)}<br><small>Remaining shortage {fmt(r.uncovered_need_after)}</small></div>
            </div><div style="font-size:12px;margin-top:10px">Actual sell-through: {r.from_actual_st:.2%} → {r.to_actual_st:.2%} · Remaining forecast: {fmt(r.from_remaining_demand)} → {fmt(r.to_remaining_demand)} · Manager review required</div></div>''',unsafe_allow_html=True)

    def detail_sellthrough(st,root,meta,source,ids,store,photos,q,key):
        period=st.radio('Sell-through reporting period',['November · full month','December · performance to date'],horizontal=True,key=key+'_period')
        mode=SW22_MODES[1] if period.startswith('November') else SW22_MODES[0]
        horizon='full' if mode==SW22_MODES[1] else None
        try:
            comparison,names=sw22_load(root,source,meta,mode,horizon)
            if mode==SW22_MODES[0]: comparison=dec81_rows(comparison)
        except (OSError,ValueError,KeyError,TypeError,AssertionError) as e:
            st.warning('Sell-through reports unavailable: '+safe_error(e));return
        comparison=comparison.loc[comparison.item_id.isin(ids)&comparison.location_id.ne('__UNALLOCATED__')].copy()
        if comparison.empty:st.info('No saved sell-through records for these Item IDs and period.');return
        local=comparison if store is None else comparison.loc[comparison.location_id.eq(store)]
        st.caption(('November uses the saved Power BI reporting snapshot; its inventory basis differs from demand planning.' if horizon=='full' else f"December performance through {meta['updated_as_of']}.")+' Actual ST uses net sales and closing stock.')
        cfg={'item_id':'Item ID','invent_color':'Colour','invent_size':'Size','actual':'Sold','stock':'On hand','forecast':st.column_config.NumberColumn('Expected units',format='%.2f'),'shown_actual_st':st.column_config.NumberColumn('Actual ST',format='percent'),'shown_expected_st':st.column_config.NumberColumn('Expected ST',format='percent'),'shown_gap':st.column_config.NumberColumn('Gap (pp)',format='%.2f'),'comparison_basis':'Comparison basis'}
        if len(local):
            metrics=sw22_metrics(local,mode,horizon)
            st.markdown(sw22_style(),unsafe_allow_html=True)
            st.markdown(sw22_tile(str(local.product_name.iloc[0]),'Selected design · '+('All recorded stores' if store is None else str(names.get(store,store))),metrics,mode,horizon),unsafe_allow_html=True)
            per=sw26_group_display(sw22_group(local,['item_id'],mode,horizon),mode,horizon)
            attrs=q[['item_id','invent_color','invent_size']].drop_duplicates('item_id')
            per=per.merge(attrs,on='item_id',how='left',validate='one_to_one')
            fields=['item_id','invent_color','invent_size','actual','stock','forecast','shown_actual_st','shown_expected_st','shown_gap','comparison_basis']
            st.markdown('#### Design variants · actual vs expected')
            ideas_table88(st,per[fields],hide_index=True,width="stretch",column_config=cfg)
        else:st.info('No records for the selected store in this sell-through period. Cross-store records remain available below.')
        st.markdown('#### Design performance across stores')
        groups=sw22_group(comparison,['location_id','store'],mode,horizon)
        shown=sw26_group_display(groups,mode,horizon).sort_values('shown_actual_st',ascending=False,na_position='last')
        sw26_group_chart(st,groups,key+'_design_chart','Design actual vs expected · stores',mode)
        ideas_table88(st,shown[['store','location_id','actual','stock','forecast','shown_actual_st','shown_expected_st','shown_gap','comparison_basis']],hide_index=True,width="stretch",column_config=cfg|{'store':'Store','location_id':'Store ID'},height=350)
        st.markdown('#### Same Item ID across stores')
        options=sorted(comparison.item_id.unique())
        attrs=q.drop_duplicates('item_id').set_index('item_id')
        def label(sku):
            a=attrs.loc[sku];return f'{sku} · {a.invent_color} · Size {a.invent_size}'
        sku=st.selectbox('Select item / size',options,format_func=label,key=key+'_sku')
        c=comparison.loc[comparison.item_id.eq(sku)].sort_values('actual_st',ascending=False,na_position='last').copy()
        c['status']=np.select([c.predicted_units.isna(),c.actual_st.isna()|c.expected_st.isna(),c.actual_units.eq(0),c.gap_pp.gt(5),c.gap_pp.lt(-5)],['Forecast unavailable','Ratio unavailable','Zero net sales','Above expectation','Below expectation'],default='On expectation')
        sw22_chart(st,c,key+'_sku_chart','Same SKU · actual vs expected by branch')
        fields=['store','location_id','actual_units','onhand','predicted_units','actual_st','expected_st','gap_pp','status']
        if 'forecast_reason' in c:fields+=['forecast_reason']
        if 'stock_source' in c:fields+=['stock_source','dated_onhand']
        cfg2={'store':'Store','location_id':'Store ID','actual_units':'Sold','onhand':'On hand','predicted_units':st.column_config.NumberColumn('Expected units',format='%.2f'),'actual_st':st.column_config.NumberColumn('Actual ST',format='percent'),'expected_st':st.column_config.NumberColumn('Expected ST',format='percent'),'gap_pp':st.column_config.NumberColumn('Gap (pp)',format='%.2f'),'status':'Performance','forecast_reason':'Forecast coverage','stock_source':'Stock source','dated_onhand':'Nov 30 dated stock'}
        ideas_table88(st,c[fields],hide_index=True,width="stretch",column_config=cfg2,height=400)
        st.download_button('Download cross-store comparison',safe_export(c[fields]).to_csv(index=False).encode('utf-8-sig'),'design_item_cross_store.csv','text/csv',key=key+'_cross_dl')

    def detail_ist(st,root,meta,source,ids,store,attrs,key):
        st.subheader('Inter-store transfer recommendations')
        st.caption(f"Existing IST engine · snapshot {meta.get('updated_as_of','Unknown')} · remaining December, independent of the selected demand horizon or sell-through period.")
        st.warning('Review only. Confirm current available stock, reservations, incoming receipts, store status and transport before approving any move.')
        try:
            require(meta.get('assume_complete_sales_export') and meta.get('no_net_receipts_scenario'),'Forecast assumptions not supported for IST review')
            mtd,names=sw22_load(root,source,meta,SW22_MODES[0],None)
            upd,_=sw22_load(root,source,meta,SW22_MODES[3],'full')
            for frame in (mtd,upd):require(frame.loc[frame.as_of_date.notna(),'as_of_date'].astype(str).eq(meta['updated_as_of']).all(),'Mismatched forecast cutoff')
            # Same full-network allocation as the existing IST page; filter only afterwards.
            plan,eligible=sw22_ist(mtd,upd)
        except (OSError,ValueError,KeyError,TypeError,AssertionError) as e:
            st.warning('IST planning unavailable: '+safe_error(e));return
        plan=detail_route_filter(plan,ids,store,'from_store','to_store')
        st.caption('Same SKU only. Donor protects its remaining forecast + 25% safety buffer (at least one unit). Recipient must have stronger actual sell-through and a projected shortage. Stock-after values follow original allocation order.')
        c=st.columns(3)
        for col,(l,v) in zip(c,[('Candidate routes',len(plan)),('Suggested units',plan.units.sum()),('Distinct SKUs',plan.item_id.nunique())]):col.metric(l,fmt(v))
        if plan.empty:st.info('No qualifying transfers for the selected design/store under the saved rules. Missing forecasts or stock are not treated as zero.');return
        p=plan.merge(attrs[['item_id','invent_color','invent_size']].drop_duplicates('item_id'),on='item_id',how='left',validate='many_to_one')
        p['source']=p.from_store.map(names).fillna(p.from_store);p['destination']=p.to_store.map(names).fillna(p.to_store)
        fields=['item_id','invent_color','invent_size','source','from_store','destination','to_store','units','from_actual_st','to_actual_st','from_stock','from_reserve','from_stock_after','to_stock','to_stock_after','uncovered_need_after']
        cfg={'item_id':'Item ID','invent_color':'Colour','invent_size':'Size','source':'From store','from_store':'Source ID','destination':'To store','to_store':'Destination ID','units':'Suggested units','from_actual_st':st.column_config.NumberColumn('Source ST',format='percent'),'to_actual_st':st.column_config.NumberColumn('Destination ST',format='percent'),'from_stock':'Source stock before','from_reserve':'Protected reserve','from_stock_after':'Source stock after','to_stock':'Destination stock before','to_stock_after':'Destination stock after','uncovered_need_after':'Uncovered need after'}
        ideas_table88(st,p[fields],hide_index=True,width="stretch",column_config=cfg,height=380)
        st.download_button('Download design IST recommendations',safe_export(p[fields]).to_csv(index=False).encode('utf-8-sig'),'design_ist_review.csv','text/csv',key=key+'_ist_dl')
        st.markdown('#### Recommended stock movement · source → destination')
        detail_flow(st,plan,names,key+'_flow')
        with st.expander('Why stores qualify for a transfer'):
            e=eligible.loc[eligible.item_id.isin(ids)].copy()
            e['store']=e.location_id.map(names).fillna(e.location_id)
            ideas_table88(st,e[['item_id','store','location_id','current_stock','remaining_predicted_units','reserve','surplus','need']],hide_index=True,width="stretch",height=350)

    def render_design_detail(st,root,m,cut,q,chosen,network,h,photos,labels,all_moves,all_names,key):
        selected=detail_scope(q,chosen,network)
        if selected.empty:st.info('Design is no longer in the current scope. Return to the register.');return
        ids=selected.item_id.unique(); store=None if network else chosen.location_id
        if st.button('← Back to designs',key=key+'_back',type='primary',width="content"):
            st.session_state.pop('dp54_open',None);st.session_state['dp54_epoch']=st.session_state.get('dp54_epoch',0)+1;website_request_top(st.session_state);st.rerun()
        st.caption('Demand Forecasting / Design-wise / '+str(chosen.product_search_name))
        a,b=st.columns([1,3])
        with a:
            if pd.notna(chosen.image_url) and chosen.image_url:st.image(chosen.image_url,width=190)
            else:st.caption('Photo not mapped')
        with b:
            st.header(str(chosen.product_search_name))
            st.write(str(selected.product_name.iloc[0]))
            st.caption(str(chosen.family)+' · '+('All recorded stores' if network else str(chosen.store_name)) + f' · {len(ids)} recorded Item IDs · Demand snapshot {cut:%d %b %Y}')
            st.caption('Status: '+str(chosen.business_status))
        c=st.columns(4)
        for col,(l,v) in zip(c,[('On hand (known)',chosen.known_stock),('L15D sales',chosen.l15d_net_units),(f'{h}D demand',chosen.gross_demand),('Stock required',chosen.stock_required)]):col.metric(l,fmt(v))
        c=st.columns(3)
        for col,(l,v) in zip(c,[('Average sale / day',chosen.avg_sale_daily),('Rounded avg sale',chosen.rounded_avg_sale),('Stock coverage (days)',chosen.stock_days_display)]):col.metric(l,fmt(v))
        if chosen.stock_estimated:st.warning('Partial stock / estimate: coverage and requirement use known stock, not confirmed full inventory.')
        if not chosen.rate_complete:st.warning('Sales basis unavailable: a required sales window is incomplete or negative. Known subtotals are not complete forecasts.')
        st.caption('Sales Basis: '+str(chosen.sales_basis)+'. The adaptive sales rate is selected from pooled design sales (15, 30 or 60 days). Design stock is pooled; a size or branch may need stock even when the design total is sufficient.')
        st.subheader('Item-wise demand within this design')
        items=business_register(selected,h,network).copy();items['image_url']=[mapped_photo(r,photos) for r in items.itertuples(index=False)]
        fields=['item_id','image_url']+([] if network else ['store_name'])+['invent_color','invent_size','known_stock',*SALES,'avg_sale_daily','sales_basis','rounded_avg_sale','stock_days_display','gross_demand','stock_required','business_status']
        t=items[fields].rename(columns=labels)
        cfg={'Image':st.column_config.ImageColumn('Image',width='small'),'Avg sale / day':st.column_config.NumberColumn(format='%.2f')}
        ideas_table88(st,t,hide_index=True,width="stretch",column_config=cfg,height=380)
        if st.checkbox('Prepare design item Excel download',key=key+'_item_prepare'):
            st.download_button('Download design item demand',perf_memo('design_item_excel',perf_frame_stamp(t),lambda:excel_bytes(t)),file_name='design_item_demand.xlsx',mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key=key+'_item_dl')
        try:
            rid=str(m['source_storewise_run_id']);require(Path(rid).name==rid and rid not in ('','.','..'),'Invalid linked storewise run')
            source=root/'reports'/'outcome_1'/'storewise_sell_through'/'runs'/rid;sm=manifest(source)
        except (OSError,ValueError,KeyError,TypeError) as e:
            st.warning('Linked store-wise reports unavailable: '+safe_error(e));sm=None
        if sm is not None:
            st.caption('Cross-store comparisons and IST use the exact linked saved store-wise run, for the selected recorded Item IDs. They do not change the demand totals.')
            view=st.radio('Design detail view',['Sell-through & store comparison','IST recommendations'],horizontal=True,key=key+'_detail_view')
            if view=='Sell-through & store comparison':detail_sellthrough(st,root,sm,source,ids,store,photos,selected,key)
            else:detail_ist(st,root,sm,source,ids,store,selected,key)
        if m.get('refresh_kind')=='dec15_adaptive':
            st.caption('Use Store-wise Demand Forecasting for the refreshed same-horizon adaptive transfer plan. Saved December 8 ML scenarios are not presented as current.')
            return
        with st.expander(f'Optional: saved {h}-day demand-planning transfer scenarios'):
            st.caption('Separate Notebook 20 model scenario, not the remaining-December IST plan above and not recalculated using the adaptive sales rate. Do not combine quantities across scenarios. Review only.')
            p=detail_route_filter(all_moves.loc[all_moves.horizon.eq(h)],ids,store,'donor_location_id','recipient_location_id')
            if p.empty:st.info('No saved routes for this design and horizon.')
            else:
                p['From store']=p.donor_location_id.map(all_names).fillna(p.donor_location_id);p['To store']=p.recipient_location_id.map(all_names).fillna(p.recipient_location_id)
                fields=['item_id','From store','To store','scenario_transfer_units','donor_physical_stock_before','donor_physical_stock_after','donor_protected_units','recipient_draft_gap_before','recipient_draft_gap_after','forecast_review_pass']
                ideas_table88(st,p[fields],hide_index=True,width="stretch",column_config={'item_id':'Item ID','scenario_transfer_units':'Suggested units','donor_physical_stock_before':'Source stock before','donor_physical_stock_after':'Source stock after','donor_protected_units':'Protected reserve','recipient_draft_gap_before':'Destination gap before','recipient_draft_gap_after':'Destination gap after','forecast_review_pass':'Model review passed'},height=350)
                st.download_button('Download saved demand transfer scenarios',safe_export(p).to_csv(index=False).encode('utf-8-sig'),'design_demand_transfer_scenarios.csv','text/csv',key=key+'_model_dl')

    def store_demand_summary(items, keys):
        """Sum local SKU needs, never offset shortages with another SKU/store's surplus."""
        x=items.copy()
        gap=x.stock_required
        verified=x.stock_complete & x.rate_complete & gap.notna() & ~x.stock_estimated
        provisional=x.stock_estimated & gap.notna()
        x['_verified_gap']=gap.where(verified)
        x['_provisional_gap']=gap.where(provisional)
        x['_verified_count']=verified.astype(int)
        x['_provisional_count']=provisional.astype(int)
        x['_unknown_count']=(~(verified|provisional)).astype(int)
        x['_refill_count']=(verified & gap.gt(0)).astype(int)
        x['_estimate_refill_count']=(provisional & gap.gt(0)).astype(int)
        def sum_known(v): return v.sum(min_count=1)
        agg=dict(sku_count=('item_id','size'),known_stock=('known_stock',sum_known),demand=('gross_demand',sum_known),verified_required=('_verified_gap',sum_known),estimated_required=('_provisional_gap',sum_known),verified_rows=('_verified_count','sum'),estimated_rows=('_provisional_count','sum'),unknown_rows=('_unknown_count','sum'),refill_skus=('_refill_count','sum'),estimated_refill_skus=('_estimate_refill_count','sum'))
        if 'location_id' in keys:agg['store_name']=('store_name','first')
        if '_design_key' in keys:agg['product_search_name']=('product_search_name','first')
        z=fast_sum_agg(x,keys,agg,dropna=False)
        z['review_rows']=z.estimated_rows+z.unknown_rows
        z['status']=np.select([z.verified_required.gt(0),z.estimated_required.gt(0),z.review_rows.gt(0)],['Refill needed','Review estimated refill','Review data'],default='No refill indicated')
        z['_rank']=np.select([z.verified_required.gt(0),z.estimated_required.gt(0),z.review_rows.gt(0)],[0,1,2],default=3)
        return z.sort_values(['_rank','verified_required','estimated_required','demand']+keys,ascending=[True,False,False,False]+[True]*len(keys),na_position='last',kind='stable').drop(columns='_rank').reset_index(drop=True)

    def store_demand_export(st,table,key,filename):
        if st.button('Prepare Excel download',key=key+'_prepare'):
            st.session_state[key+'_excel']=(table.to_csv(index=False),excel_bytes(table))
        saved=st.session_state.get(key+'_excel')
        if saved and saved[0]==table.to_csv(index=False):
            st.download_button('Download Excel',saved[1],file_name=filename+'.xlsx',mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key=key+'_xlsx')
        st.download_button('Download CSV',safe_export(table).to_csv(index=False).encode('utf-8-sig'),file_name=filename+'.csv',mime='text/csv',key=key+'_csv')

    def store_demand_metrics(st,summary,h):
        metrics=[('On hand (known)',total(summary.known_stock)),(f'{h}-day demand (known)',total(summary.demand)),('Refill needed (verified)',total(summary.verified_required)),('Records to review',total(summary.review_rows))]
        if summary.estimated_rows.sum():metrics.append(('Refill estimate (review)',total(summary.estimated_required)))
        c=st.columns(len(metrics))
        for col,(label,v) in zip(c,metrics):col.metric(label,fmt(v))
        st.caption(f'{int(summary.unknown_rows.sum()):,} requirements unavailable. Draft quantities before any transfer or incoming stock; review before ordering.'+(f' {int(summary.estimated_rows.sum()):,} provisional records shown separately.' if summary.estimated_rows.sum() else ''))

    def adaptive_transfer_plan(items,h,buffer=.25):
        """One network-wide draft allocation at the existing adaptive SKU/store grain.
        Positive verified sales only for donors; do not release zero-demand stock.
        Protect ceil(unrounded demand * (1+buffer)), use whole physical units.
        No available-to-transfer, inbound, warehouse, or lead-time data is assumed.
        """
        require(h in (16,30,45) and 0<=buffer<=1,'Invalid transfer scenario policy')
        x=items.copy().reset_index(drop=True)
        require(not x.duplicated(PAIR).any(),'Duplicate SKU/store rows in transfer plan')
        valid=(x.stock_complete & x.rate_complete & ~x.stock_estimated & np.isfinite(x.known_stock) & x.known_stock.ge(0) & np.isfinite(x.avg_sale_daily) & x.avg_sale_daily.ge(0) & np.isfinite(x.stock_required) & x.stock_required.ge(0))
        positive=valid & x.avg_sale_daily.gt(0)
        reserve=np.ceil(x.avg_sale_daily*h*(1+buffer)-1e-10).clip(lower=1)
        x['plan_reserve']=reserve.where(positive)
        x['plan_donor_capacity']=np.floor((x.known_stock-reserve).clip(lower=0)+1e-10).where(positive & x.stock_required.eq(0),0)
        x['plan_in']=np.where(valid,0.,np.nan); x['plan_out']=np.where(valid,0.,np.nan)
        x['plan_residual']=x.stock_required.where(valid)
        x['plan_stock_after']=x.known_stock.where(valid)
        x['plan_priority']=np.select([~valid,positive & x.known_stock.eq(0),valid & x.stock_required.gt(0),valid & x.avg_sale_daily.eq(0),x.plan_donor_capacity.gt(0)],['Data review','Out of stock','Refill needed','No recorded demand','Potential donor'],default='Stock sufficient')
        routes=[]
        eligible_skus=set(x.loc[positive & x.stock_required.gt(0),'item_id']) & set(x.loc[positive & x.plan_donor_capacity.gt(0),'item_id'])
        for sku,g in x.loc[positive & x.item_id.isin(eligible_skus)].groupby('item_id',sort=True):
            rec=g.loc[g.stock_required.gt(0)].copy()
            donors=g.loc[g.plan_donor_capacity.gt(0)].sort_values(['plan_donor_capacity','location_id'],ascending=[False,True],kind='stable')
            if rec.empty or donors.empty:continue
            rec['_coverage']=rec.known_stock/rec.avg_sale_daily
            rec=rec.sort_values(['_coverage','stock_required','location_id'],ascending=[True,False,True],kind='stable')
            remaining={i:int(x.at[i,'plan_donor_capacity']) for i in donors.index}
            for j in rec.index:
                for i in donors.index:
                    need=int(x.at[j,'plan_residual']); qty=min(need,remaining[i])
                    if qty<=0:continue
                    a=x.at[i,'plan_stock_after']; b=x.at[j,'plan_stock_after']
                    x.at[i,'plan_out']+=qty; x.at[j,'plan_in']+=qty
                    x.at[i,'plan_stock_after']-=qty; x.at[j,'plan_stock_after']+=qty
                    x.at[j,'plan_residual']-=qty; remaining[i]-=qty
                    routes.append(dict(item_id=sku,design=x.at[j,'product_search_name'],size=x.at[j,'invent_size'],colour=x.at[j,'invent_color'],from_id=x.at[i,'location_id'],from_name=x.at[i,'store_name'],to_id=x.at[j,'location_id'],to_name=x.at[j,'store_name'],units=qty,source_before=a,source_after=a-qty,source_reserve=x.at[i,'plan_reserve'],dest_before=b,dest_after=b+qty,dest_gap_after=x.at[j,'plan_residual']))
                    if x.at[j,'plan_residual']==0:break
        fields=['item_id','design','size','colour','from_id','from_name','to_id','to_name','units','source_before','source_after','source_reserve','dest_before','dest_after','dest_gap_after']
        r=pd.DataFrame(routes,columns=fields)
        r['units']=r.units.astype(float)
        require(np.allclose(x.loc[valid,'stock_required'],x.loc[valid,'plan_in']+x.loc[valid,'plan_residual']),'Replenishment conservation failed')
        require(np.isclose(x.plan_in.sum(),x.plan_out.sum()),'Network transfer imbalance')
        require((x.plan_out.fillna(0)<=x.plan_donor_capacity).all(),'Donor capacity exceeded')
        require(x.loc[x.plan_out.gt(0),'plan_stock_after'].ge(x.loc[x.plan_out.gt(0),'plan_reserve']-1e-8).all(),'Donor reserve violated')
        require(not (x.plan_in.gt(0)&x.plan_out.gt(0)).any(),'Pair both sends and receives')
        for side,col in [('from_id','plan_out'),('to_id','plan_in')]:
            amounts=r.groupby(['item_id',side]).units.sum(); amounts.index=amounts.index.set_names(PAIR)
            actual=x.set_index(PAIR)[col].fillna(0)
            require(amounts.index.isin(actual.index).all() and np.allclose(actual,amounts.reindex(actual.index,fill_value=0)),'Route reconciliation failed')
        return x,r

    def add_plan_summary(summary,items,keys):
        a=fast_sum_agg(items,keys,dict(ist_in=('plan_in',lambda v:v.sum(min_count=1)),ist_out=('plan_out',lambda v:v.sum(min_count=1)),warehouse_gap=('plan_residual',lambda v:v.sum(min_count=1))),dropna=False)
        z=summary.merge(a,on=keys,how='left',validate='one_to_one',sort=False)
        require(np.allclose(z.verified_required,z.ist_in+z.warehouse_gap,equal_nan=True),'Store requirement split mismatch')
        return z

    def action_metrics(st,z,h):
        metrics=[('On hand (known)',total(z.known_stock)),(f'{h}-day demand (known)',total(z.demand)),('Local refill (verified)',total(z.verified_required)),('From stores (draft)',total(z.ist_in)),('Warehouse gap (draft)',total(z.warehouse_gap))]
        c=st.columns(len(metrics))
        for col,(label,v) in zip(c,metrics):col.metric(label,fmt(v))
        st.caption(f'{int(z.review_rows.sum()):,} records to review · {int(z.unknown_rows.sum()):,} requirements unavailable. Provisional stock estimates excluded from the transfer plan.')

    def action_routes(st,r,key):
        st.subheader('Inter-store transfer plan')
        if r.empty:st.info('No eligible same-SKU transfers in this selection. Review the remaining warehouse gap and data exceptions.');return
        cols={'item_id':'Item ID','design':'Design','size':'Size','colour':'Colour','from_name':'From store','from_id':'Source ID','to_name':'To store','to_id':'Destination ID','units':'Transfer units','source_before':'Source before','source_after':'Source after','source_reserve':'Protected reserve','dest_before':'Destination before','dest_after':'Destination after','dest_gap_after':'Remaining gap'}
        t=r[list(cols)].rename(columns=cols)
        ideas_table88(st,t,hide_index=True,width="stretch",height=320)
        store_demand_export(st,t,key+'_routes','draft_ist_'+key)
        with st.expander('Visual transfer workflow',expanded=True):
            pages=max(1,(len(r)+5)//6)
            page=st.selectbox('Transfer page',list(range(1,pages+1)),format_func=lambda i:f'Page {i} of {pages}',key=key+'_flow_page')
            for row in r.iloc[(page-1)*6:page*6].itertuples(index=False):
                src=escape(str(row.from_name)); dst=escape(str(row.to_name)); sku=escape(str(row.item_id)); size=escape(str(row.size)); colour=escape(str(row.colour))
                st.markdown(f'''<div style="background:white;border:1px solid #dfe5ed;border-radius:12px;padding:14px;margin:8px 0;color:#172b4b"><b>{sku} · Size {size} · {colour}</b><div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-top:10px"><div style="flex:2;min-width:150px;padding:12px;background:#eef3f8;border-radius:8px"><small>FROM</small><br><b>{src}</b><br>Stock {fmt(row.source_before)} → {fmt(row.source_after)}<br>Reserve {fmt(row.source_reserve)}</div><div style="flex:1;min-width:90px;text-align:center;color:#296A64"><b>{fmt(row.units)} units</b><br><span style="font-size:30px">→</span></div><div style="flex:2;min-width:150px;padding:12px;background:#e8f3ee;border-radius:8px"><small>TO</small><br><b>{dst}</b><br>Stock {fmt(row.dest_before)} → {fmt(row.dest_after)}<br>Gap left {fmt(row.dest_gap_after)}</div></div><small>Same SKU · sequential draft movement · review required</small></div>''',unsafe_allow_html=True)

    def render_store_demand(st,root,q,h,photos_loader,run_name,family,plan_scope=None):
        # Exact same V57 adaptive item calculations at the SKU-store grain.
        # Allocate once across all recorded stores for selected SKU IDs, before display filters.
        plan_input=q if plan_scope is None else plan_scope
        planned,routes=perf_memo('adaptive_transfer_plan',(h,perf_frame_stamp(plan_input)),lambda:adaptive_transfer_plan(business_register(plan_input,h,False),h))
        visible=pd.MultiIndex.from_frame(q[PAIR])
        items=planned.loc[pd.MultiIndex.from_frame(planned[PAIR]).isin(visible)].copy()
        # Overview shows routes INTO visible pairs; detail can also show outgoing routes.
        route_in=pd.MultiIndex.from_arrays([routes.item_id,routes.to_id])
        route_out=pd.MultiIndex.from_arrays([routes.item_id,routes.from_id])
        visible_routes=routes.loc[route_in.isin(visible)].copy()
        summary=add_plan_summary(store_demand_summary(items,['location_id']),items,['location_id'])
        labels={'store_name':'Store','location_id':'Store ID','sku_count':'Item count','known_stock':'On hand','demand':f'{h}D demand','verified_required':'Refill needed (verified)','estimated_required':'Refill estimate (review)','refill_skus':'Items needing stock','estimated_refill_skus':'Items with estimated gap','review_rows':'Items to review','unknown_rows':'Unavailable requirements','status':'Status','product_search_name':'Design','ist_in':'From stores (draft)','ist_out':'To other stores (draft)','warehouse_gap':'Warehouse gap (draft)'}
        cols=['store_name','location_id','sku_count','known_stock','demand','verified_required','ist_in','warehouse_gap','ist_out']+(['estimated_required'] if summary.estimated_rows.sum() else [])+['refill_skus','review_rows','status']
        # Include selection scope, not mutable row positions, in navigation state.
        token=hashlib.sha256(repr((run_name,h,family,sorted(zip(q.item_id.astype(str),q.location_id.astype(str))))).encode()).hexdigest()[:16]
        state=st.session_state.get('dp58_open')
        ids=summary.location_id.tolist()
        if state and state[0]==token and state[1] in ids:
            sid=state[1]; z=summary.loc[summary.location_id.eq(sid)]; selected=items.loc[items.location_id.eq(sid)].copy()
            key='dp58_detail_'+token+'_'+hashlib.sha256(str(sid).encode()).hexdigest()[:10]
            if st.button('← Back to stores',key=key+'_back',type='primary',width="content"):
                st.session_state.pop('dp58_open',None);st.session_state['dp58_epoch']=st.session_state.get('dp58_epoch',0)+1;website_request_top(st.session_state);st.rerun();return
            st.caption('Demand Forecasting / Store-wise / '+str(z.store_name.iloc[0]))
            st.header(str(z.store_name.iloc[0]))
            st.caption(f'{sid} · {family} · {len(selected):,} recorded Item IDs · {h}-day plan')
            action_metrics(st,z,h)
            st.caption('Draft stock movement: same SKU, donor protects forecast plus 25% reserve. Confirm current transferable stock, inbound supply and warehouse availability before approval.')
            # Design list is for operational replenishment, so sum SKU gaps rather than pooled design gaps.
            ds=add_plan_summary(store_demand_summary(with_design_key(selected),['family','_design_key']),with_design_key(selected),['family','_design_key'])
            st.subheader('Design replenishment priorities')
            st.caption('Refill is the sum of individual size/colour shortages in this store, not a pooled design gap.')
            dc=['product_search_name','sku_count','known_stock','demand','verified_required','ist_in','warehouse_gap','ist_out']+(['estimated_required'] if ds.estimated_rows.sum() else [])+['refill_skus','review_rows','status']
            dt=ds[dc].rename(columns=labels)
            ideas_table88(st,dt,hide_index=True,width="stretch",height=320)
            store_demand_export(st,dt,key+'_design','store_design_refill_'+str(sid)+'_'+str(h)+'days')
            st.subheader('Item-wise replenishment list')
            choices=['All designs']+ds._design_key.tolist()
            design_names=ds.set_index('_design_key').product_search_name.to_dict()
            c=st.columns(2)
            chosen=c[0].selectbox('Design',choices,format_func=lambda v:design_names.get(v,v),key=key+'_design_filter')
            modes=['All items','Verified refill needed']+(['Estimated refill needed'] if selected.stock_estimated.any() else [])+['Needs data review','Warehouse gap','Potential donor']
            mode=c[1].selectbox('Show items',modes,key=key+'_mode')
            selected=with_design_key(selected)
            if chosen!='All designs':selected=selected.loc[selected._design_key.eq(chosen)]
            verified=selected.stock_complete & selected.rate_complete & ~selected.stock_estimated & selected.stock_required.notna()
            if mode=='Verified refill needed':selected=selected.loc[verified & selected.stock_required.gt(0)]
            elif mode=='Estimated refill needed':selected=selected.loc[selected.stock_estimated & selected.stock_required.gt(0)]
            elif mode=='Needs data review':selected=selected.loc[selected.stock_estimated | selected.stock_required.isna()]
            elif mode=='Warehouse gap':selected=selected.loc[selected.plan_residual.gt(0)]
            elif mode=='Potential donor':selected=selected.loc[selected.plan_donor_capacity.gt(0)]
            selected=selected.copy()
            selected['_priority']=np.select([~selected.stock_estimated & selected.stock_required.gt(0),selected.stock_estimated & selected.stock_required.gt(0),selected.stock_required.isna() | selected.stock_estimated],[0,1,2],default=3)
            selected=selected.sort_values(['_priority','stock_required','l15d_net_units','item_id'],ascending=[True,False,False,True],na_position='last',kind='stable')
            photos=load_demand_photo_catalogue(root,photos_loader)
            if not photos:st.caption('Product image catalogue is unavailable.')
            selected['image_url']=[mapped_photo(r,photos) for r in selected.itertuples(index=False)]
            item_labels={'item_id':'Item ID','image_url':'Image','product_search_name':'Design','invent_color':'Colour','invent_size':'Size','known_stock':'On hand','l60d_net_units':'L60D sales','l30d_net_units':'L30D sales','l15d_net_units':'L15D sales','avg_sale_daily':'Avg sale / day','sales_basis':'Sales Basis','stock_days_display':'Stock Coverage (Days)','gross_demand':f'{h}D demand','stock_required':'Stock required','plan_in':'From stores (draft)','plan_residual':'Warehouse gap (draft)','plan_out':'To other stores (draft)','plan_stock_after':'Stock after IST','plan_priority':'Action priority','business_status':'Status'}
            it=selected[list(item_labels)].rename(columns=item_labels)
            cfg={'Avg sale / day':st.column_config.NumberColumn(format='%.2f')}
            if hasattr(st.column_config,'ImageColumn'):cfg['Image']=st.column_config.ImageColumn('Image',width='small')
            if it.empty:st.info('No items match this replenishment filter.')
            else:
                import inspect
                kwargs={'height':600}
                if 'row_height' in inspect.signature(st.dataframe).parameters:kwargs['row_height']=60
                ideas_table88(st,it,hide_index=True,width="stretch",column_config=cfg,**kwargs)
                store_demand_export(st,it,key+'_items','store_item_refill_'+str(sid)+'_'+str(h)+'days')
            # Include both incoming and outgoing routes for the selected store's visible SKUs.
            scoped=pd.MultiIndex.from_frame(items.loc[items.location_id.eq(sid),PAIR])
            local_routes=routes.loc[route_in.isin(scoped)|route_out.isin(scoped)]
            action_routes(st,local_routes,key)
            st.subheader('Remaining warehouse requirement')
            residual=items.loc[items.location_id.eq(sid)&items.plan_residual.gt(0)].copy().sort_values(['plan_residual','item_id'],ascending=[False,True])
            if residual.empty:st.info('No positive verified residual in this selection; unresolved data still requires review.')
            else:
                fields={'item_id':'Item ID','product_search_name':'Design','invent_color':'Colour','invent_size':'Size','stock_required':'Initial refill','plan_in':'From stores (draft)','plan_residual':'Warehouse gap (draft)'}
                wt=residual[list(fields)].rename(columns=fields)
                ideas_table88(st,wt,hide_index=True,width="stretch",height=320)
                store_demand_export(st,wt,key+'_warehouse','warehouse_gap_'+str(sid)+'_'+str(h)+'days')
            st.caption('Residual is a draft requirement, not an approved order. Warehouse stock and incoming supply have not been verified.')
            return
        elif state:st.session_state.pop('dp58_open',None)
        st.subheader('Store-wise demand overview')
        action_metrics(st,summary,h)
        st.caption('Same-horizon adaptive baseline · full recorded network for selected SKU IDs · 25% donor reserve. Draft only; live transferable stock, warehouse stock, inbound supply and lead times are unverified.')
        st.caption('Local SKU shortages are added across stores; excess stock elsewhere does not cancel a store’s need. Missing quantities are not treated as zero.')
        positive=summary.loc[summary.verified_required.gt(0)|summary.estimated_required.gt(0)].head(10).copy()
        if len(positive):
            st.subheader('Stores with highest refill priority')
            positive['store_label']=positive.store_name.astype(str)+' · '+positive.location_id.astype(str)
            # Plot only known values; do not convert unknown quantities to zero in the register.
            plot_cols=['ist_in','warehouse_gap']+(['estimated_required'] if positive.estimated_rows.sum() else [])
            bar(st,positive,'store_label',plot_cols,['From stores (draft)','Warehouse gap (draft)','Provisional estimate'][:len(plot_cols)],'dp58_priority_'+token)
        else:st.info('No positive refill quantity is available in this selection. Check unavailable requirements before concluding stock is sufficient.')
        st.subheader('Store demand register')
        table=summary[cols].rename(columns=labels)
        import inspect
        epoch=st.session_state.get('dp58_epoch',0)
        if 'on_select' in inspect.signature(st.dataframe).parameters:
            event=ideas_table88(st,table,hide_index=True,width="stretch",height=560,key='dp58_grid_'+token+'_'+str(epoch),on_select='rerun',selection_mode='single-row')
            picked=event.selection.rows
            if picked and 0<=picked[0]<len(ids):
                st.session_state['dp58_open']=(token,ids[picked[0]]);website_request_top(st.session_state);st.rerun();return
        else:ideas_table88(st,table,hide_index=True,width="stretch",height=560)
        c=st.columns([3,1]); names=summary.set_index('location_id').store_name.to_dict()
        sid=c[0].selectbox('Open store',ids,format_func=lambda k:f'{names[k]} · {k}',key='dp58_pick_'+token)
        if c[1].button('View store →',key='dp58_button_'+token,type='primary',width="stretch"):
            st.session_state['dp58_open']=(token,sid);website_request_top(st.session_state);st.rerun();return
        store_demand_export(st,table,'dp58_overview_'+token,'store_demand_'+str(h)+'days')
        if st.checkbox('Network transfer routes into this selection',key='dp65_show_routes_'+token):
            st.caption('Allocations are computed across all recorded stores for the selected Item IDs before applying display filters. The table below shows incoming routes to the visible SKU/store pairs.')
            action_routes(st,visible_routes,'dp59_network_'+token)

    def render(st,root,page,resolved_family,load_gender_catalogue,itemwise_gender,itemwise_photo_catalogue):
        base=root/'reports'/'outcome_2'/'demand_planning'/'optimization_runs'
        runs=[]
        for p in sorted(base.glob('*/manifest.json'),reverse=True):
            try: manifest(p.parent); runs.append(p.parent)
            except (OSError,ValueError,KeyError):continue
        refreshed,rm=latest_dec15_run(root)
        fresh=refreshed is not None
        if not fresh and not runs:
            st.info('Run scripts/refresh_december_15.py --confirm-complete-sales to load the December 15 snapshot.');return
        try:
            if fresh:
                run=refreshed;m,q,moves,gates=perf_memo('dec15_plan', (perf_files_stamp([run/'manifest.json',run/'adaptive_planning_snapshot.csv']),json.dumps(rm,sort_keys=True)),lambda:load_dec15_plan(run,rm))
                st.caption('December 15 refreshed adaptive plan · recorded IDS branches · draft quantities. Original December 8 ML scenarios are preserved separately, not relabelled as fresh forecasts.')
            else:
                run=runs[0];m,q,moves,gates=load_run(run)
                st.warning('December 15 refresh not found. Showing the previous saved planning cutoff. Run the refresh script before presenting this as current.')
        except (OSError,ValueError,KeyError,TypeError,AssertionError) as e:
            st.error('Demand planning data unavailable: '+str(e));return
        cut=pd.Timestamp(m['as_of_date'])
        for c in ['product_name','product_search_name','invent_color','invent_size','level_4']:
            if c not in q:q[c]=''
        catpath=root/'data'/'metadata'/'storewise_product_catalogue.csv'
        if catpath.is_file():
            cat=pd.read_csv(catpath,dtype=str,keep_default_na=False)
            if not cat.item_id.duplicated().any():
                for c in ['product_name','product_search_name','invent_color','invent_size','level_4']:
                    if c in cat:q[c]=q[c].replace('',np.nan).fillna(q.item_id.map(cat.set_index('item_id')[c])).fillna('')
        q['family']=resolved_family(q.level_4,q.product_name)
        gender={}
        try:gender=load_gender_catalogue(root/'data'/'metadata'/'itemwise_gender_catalogue.csv')
        except (OSError,ValueError):pass
        q=itemwise_gender(q,gender)
        with st.container(border=True):
            # Two visible, mutually exclusive category buttons; all register outputs share this filter.
            if st.session_state.get('dp43_family') not in ('Shoes','Bags'):
                st.session_state['dp43_family']='Shoes'
            tabs=st.columns(2)
            for col,choice in zip(tabs,('Shoes','Bags')):
                col.button(choice,key='dp43_select_'+choice,type='primary' if st.session_state['dp43_family']==choice else 'secondary',width="stretch",on_click=st.session_state.__setitem__,args=('dp43_family',choice))
            family_sel=st.session_state['dp43_family']
            if st.session_state.get('dp49_view') not in ('Item-wise','Design-wise','Store-wise'):
                st.session_state['dp49_view']='Item-wise'
            tabs=st.columns(3)
            for col,choice in zip(tabs,('Item-wise','Design-wise','Store-wise')):
                col.button(choice,key='dp49_select_'+choice,type='primary' if st.session_state['dp49_view']==choice else 'secondary',width="stretch",on_click=st.session_state.__setitem__,args=('dp49_view',choice))
            by_design=st.session_state['dp49_view']=='Design-wise'
            by_store=st.session_state['dp49_view']=='Store-wise'
            names=q[['location_id','store_name']].drop_duplicates('location_id').set_index('location_id').store_name.to_dict()
            if by_store:
                c=st.columns([1,2]);store='All';breakdown=True;only=False
                h=c[0].selectbox('Demand period',([16,30,45] if fresh else [30,45]),format_func=lambda x:'Remaining December (16 days)' if x==16 else f'{x} days',index=0 if fresh else 1,key='dp58_horizon'+('_dec15' if fresh else ''))
                term=c[1].text_input('Search product',placeholder='Item ID or design code',key='dp58_search').strip()
                with st.expander('More filters'):
                    gender_sel=st.selectbox('Gender',['All','Ladies','Gents','Unisex','Other / review'],key='dp58_gender')
            else:
                c=st.columns([2,1,2])
                store=c[0].selectbox('Store',['All']+sorted(names,key=lambda k:(names[k].casefold(),k)),format_func=lambda x:'All stores (retail total)' if x=='All' else f'{names[x]} · {x}',key='dp43_store')
                h=c[1].selectbox('Demand period',([16,30,45] if fresh else [30,45]),format_func=lambda x:'Remaining December (16 days)' if x==16 else f'{x} days',index=0 if fresh else 1,key='dp43_horizon'+('_dec15' if fresh else ''))
                term=c[2].text_input('Search product',placeholder='Item ID or design code',key='dp43_search').strip()
                with st.expander('More filters'):
                    c=st.columns(2)
                    gender_sel=c[0].selectbox('Gender',['All','Ladies','Gents','Unisex','Other / review'],key='dp43_gender')
                    only=c[1].checkbox('Only items needing stock',value=False,key='dp43_only')
                    breakdown=st.checkbox('Show individual store rows when all stores are selected',value=False,key='dp43_breakdown')
            scope=q.loc[q.horizon.eq(h)&q.family.eq(family_sel)]
            if store!='All':scope=scope.loc[scope.location_id.eq(store)]
            if gender_sel!='All':scope=scope.loc[scope.gender.eq(gender_sel)]
            full_scope=scope.copy() if by_design else None
            c=st.columns(3)
            for col,field,label in zip(c,['product_search_name','invent_size','invent_color'],['Design','Size','Colour']):
                with col:scope=product_filter(st,scope,field,label,('dp58_store_' if by_store else 'dp50_design_' if by_design else 'dp44_')+family_sel+'_'+field)
            if by_design:st.caption('Size and Colour select matching designs; totals include all recorded sizes and colours of each matching design in the selected store scope.')
        plan_roster=q.loc[q.horizon.eq(h)].copy() if by_store else None
        q=q.loc[q.index.isin(scope.index)].copy(); moves=moves.loc[moves.horizon.eq(h)].copy()
        g=None if fresh else gates.loc[gates.horizon.eq(h)].iloc[0]
        st.caption(f'Stock and sales as of {cut:%d %b %Y} · Forecast {cut+pd.Timedelta(days=1):%d %b %Y} – {cut+pd.Timedelta(days=h):%d %b %Y}. Saved snapshot, not live inventory.')
    
        if store!='All':q=q.loc[q.location_id.eq(store)]
        if gender_sel!='All':q=q.loc[q.gender.eq(gender_sel)]
        if family_sel!='All':q=q.loc[q.family.eq(family_sel)]
        if term:
            mask=pd.Series(False,index=q.index)
            for c in ['item_id','product_name','product_search_name','invent_color','invent_size']:mask|=q[c].str.contains(term,case=False,regex=False,na=False)
            q=q.loc[mask]
        if by_design:q=expand_design_selection(full_scope,q)
        if q.empty:st.info('No products match these filters.');return
        network=store=='All' and not breakdown
        sales_error=None
        windows=None
        if not fresh:
            try:
                cached_windows=st.cache_data(ttl=120,show_spinner=False)(load_sales_windows)
                windows=cached_windows(root,str(cut.date()),m['source_storewise_run_id'])
                q=attach_15day(q,windows)
                if q.l15d_net_units.isna().any():
                    st.warning(f'{q.l15d_net_units.isna().sum():,} item/store rows could not be reconciled with saved sales totals. Their adaptive sales rate is unavailable until the 15-day data reconciles.')
            except Exception as e:
                windows=None
                sales_error=safe_error(e)
                st.warning('15-day sales unavailable: '+sales_error+'. The saved V43 stock and historical totals are still shown. No adaptive rate is fabricated from an unknown 15-day total.')
                q=attach_15day(q,None)
        if by_store:
            roster=plan_roster.loc[plan_roster.item_id.isin(q.item_id)]
            plan_scope=roster if fresh else attach_15day(roster,windows)
            render_store_demand(st,root,q,h,itemwise_photo_catalogue,run.name,family_sel,plan_scope)
            return
        d=perf_memo('demand_register',(by_design,h,network,perf_frame_stamp(q)),lambda:design_register(q,h,network) if by_design else business_register(q,h,network))
        if only and d.stock_required.notna().any():d=d.loc[d.stock_required.gt(0)]
        elif only:st.warning('Stock-only filter ignored because no stock requirement can be verified.')
        if d.empty:st.info('No products need stock under this selection.');return
        # Optional details follow the same item/location selection, not a separate population.
        if by_design:
            keys=design_keys(network)
            q=q.loc[pd.MultiIndex.from_frame(with_design_key(q)[keys]).isin(pd.MultiIndex.from_frame(d[keys]))]
        elif network:q=q.loc[q.item_id.isin(d.item_id)]
        else:q=q.loc[q.index.isin(d.index)]
        c=st.columns(2)
        for col,(label,v) in zip(c,[('On hand (known)',total(d.known_stock)),(f'{h}-day demand (known)',total(d.gross_demand))]):col.metric(label,fmt(v))
        st.caption(f'{len(d):,} '+(('Designs' if network else 'Design-store records') if by_design else ('Item IDs' if network else 'SKU-store records'))+f' · {int(d.stock_estimated.sum()):,} provisional stock estimates · {d.stock_required.isna().sum():,} requirements unavailable. Review Status; draft estimates only.')
        st.subheader('Demand planning register')
        photos=load_demand_photo_catalogue(root,itemwise_photo_catalogue)
        if not photos:st.caption('Product image catalogue is unavailable.')
        d=d.copy()
        d['image_url']=design_photos(q,d,photos,network) if by_design else [mapped_photo(r,photos) for r in d.itertuples(index=False)]
        labels={'item_id':'Item ID','image_url':'Image','store_name':'Store','product_search_name':'Design','product_name':'Product','family':'Category','invent_color':'Colour','invent_size':'Size','known_stock':'On hand','l60d_net_units':'L60D sales','l30d_net_units':'L30D sales','l15d_net_units':'L15D sales','avg_sale_daily':'Avg sale / day','sales_basis':'Sales Basis','rounded_avg_sale':'Rounded Avg Sale','stock_days_display':'Stock Coverage (Days)','gross_demand':f'{h}D demand','stock_required':'Stock required','business_status':'Status'}
        cols=['item_id','image_url']+([] if network else ['store_name'])+['product_search_name','family','invent_color','invent_size','known_stock',*SALES,'avg_sale_daily','sales_basis','rounded_avg_sale','stock_days_display','gross_demand','stock_required','business_status']
        if by_design:
            labels['variant_count']='Item count'
            cols=['product_search_name','image_url']+([] if network else ['store_name'])+['family','variant_count','known_stock',*SALES,'avg_sale_daily','sales_basis','rounded_avg_sale','stock_days_display','gross_demand','stock_required','business_status']
        table=d[cols].rename(columns=labels)
        cfg={}
        if hasattr(st.column_config,'ImageColumn'):
            cfg['Image']=st.column_config.ImageColumn('Image',width='small',help='Representative matching variant photo; not all colours are shown.' if by_design else 'Exact SKU or verified same design/colour product photograph. Missing mappings are blank.')
        for col in table.select_dtypes(include='number').columns:
            v=table[col].dropna()
            whole=np.allclose(v,np.round(v),rtol=0,atol=1e-8)
            cfg[col]=st.column_config.NumberColumn(format='%.2f' if col=='Avg sale / day' or not whole else '%.0f')
        cfg['Stock Coverage (Days)']=st.column_config.NumberColumn(format='%.0f',help='Known on hand divided by the unrounded selected daily sales rate. Partial stock produces a flagged estimate. Blank for zero/unknown rate or no usable stock.')
        cfg['Avg sale / day']=st.column_config.NumberColumn(format='%.2f',help='Net sales divided by the selected 15, 30 or 60-day window. Full precision is used for downstream calculations.')
        cfg['Rounded Avg Sale']=st.column_config.NumberColumn(format='%.0f',help='Display only: positive daily rates below 1 show 1; other rates round to the nearest whole unit. Zero stays zero; unknown stays blank. Demand uses the actual unrounded rate.')
        # Streamlit versions without row_height still display the taller table.
        import inspect
        kwargs={'height':700}
        if 'row_height' in inspect.signature(st.dataframe).parameters:kwargs['row_height']=60
        if by_design:
            # Stable identity uses the actual design/store keys, never a design label alone.
            keys=design_keys(network)
            identities=list(d[keys].itertuples(index=False,name=None))
            scope_token=hashlib.sha256(repr((run.name,h,network,identities,store,gender_sel)).encode()).hexdigest()[:16]
            open_state=st.session_state.get('dp54_open')
            if open_state and open_state[0]==scope_token and open_state[1] in identities:
                chosen=d.iloc[identities.index(open_state[1])]
                render_design_detail(st,root,m,cut,q,chosen,network,h,photos,labels,moves,names,'dp54_detail_'+scope_token+'_'+hashlib.sha256(repr(open_state[1]).encode()).hexdigest()[:10])
                return
            elif open_state:st.session_state.pop('dp54_open',None)
            epoch=st.session_state.get('dp54_epoch',0)
            selection_key='dp54_register_'+scope_token+'_'+str(epoch)
            if 'on_select' in inspect.signature(st.dataframe).parameters:
                event=ideas_table88(st,table,hide_index=True,width="stretch",column_config=cfg,key=selection_key,on_select='rerun',selection_mode='single-row',**kwargs)
                picked=event.selection.rows
                if picked and 0<=picked[0]<len(identities):
                    st.session_state['dp54_open']=(scope_token,identities[picked[0]]);website_request_top(st.session_state);st.rerun()
            else:ideas_table88(st,table,hide_index=True,width="stretch",column_config=cfg,**kwargs)
            c=st.columns([3,1]); options=list(range(len(d)))
            names_for_picker=(d.product_search_name.astype(str) if network else d.product_search_name.astype(str)+' · '+d.store_name.astype(str)).tolist()
            picked=c[0].selectbox('Open design',options,format_func=names_for_picker.__getitem__,key='dp54_pick_'+scope_token)
            if c[1].button('View design →',key='dp54_button_'+scope_token,width="stretch"):
                st.session_state['dp54_open']=(scope_token,identities[picked]);website_request_top(st.session_state);st.rerun()
        else:
            st.session_state.pop('dp54_open',None)
            ideas_table88(st,table,hide_index=True,width="stretch",column_config=cfg,**kwargs)
        if by_design:
            if st.checkbox('Verify design totals — item and size breakdown',key='dp65_show_audit'):
                keys=design_keys(network)
                choices=d.reset_index(drop=True)
                selected=st.selectbox('Design to verify',list(range(len(choices))),format_func=lambda i: str(choices.iloc[i].product_search_name)+(' · '+str(choices.iloc[i].store_name) if not network else ''),key='dp50_audit_design')
                chosen=choices.iloc[selected]
                audit_scope=with_design_key(q)
                mask=pd.Series(True,index=audit_scope.index)
                for k in keys:mask &= audit_scope[k].eq(chosen[k])
                detail=design_audit_rows(audit_scope.loc[mask],network,h)
                observed=detail.item_id.nunique()
                st.caption(f'Verified 15-day sales: {chosen.sales_coverage} recorded item rows · Complete stock data: {chosen.stock_data} recorded item rows · Sales Basis: {chosen.sales_basis}.')
                if chosen.stock_estimated:
                    st.warning('Stock coverage and stock required are provisional for this design: some item/store stock records are missing or invalid. The calculation uses the displayed known stock subtotal, not a confirmed full inventory total.')
                st.caption(f'{observed:,} distinct Item IDs in the saved planning data for this design and scope. These are the exact Item-wise register rows. Signed net sales include returns; unknown sales or stock are not replaced by zero.')
                if catpath.is_file():
                    try:
                        catalogue=pd.read_csv(catpath,dtype=str,keep_default_na=False,usecols=['item_id','product_search_name','invent_color','invent_size'])
                        catalogue=catalogue.loc[filter_values(catalogue.product_search_name).eq(chosen.product_search_name)].drop_duplicates('item_id')
                        if len(catalogue):
                            absent=catalogue.loc[~catalogue.item_id.isin(detail.item_id)]
                            st.caption(f'Catalogue: {len(catalogue):,} Item IDs; {len(absent):,} not present in this saved planning scope. Catalogue membership does not establish active stock or sales at the selected store.')
                            if len(absent):
                                ideas_table88(st,absent[['item_id','invent_color','invent_size']].rename(columns={'item_id':'Catalogue item not in scope','invent_color':'Colour','invent_size':'Size'}),hide_index=True,width="stretch",height=160)
                    except (OSError,ValueError,KeyError):pass
                a_cols=['item_id']+([] if network else ['store_name'])+['invent_color','invent_size','known_stock',*SALES,'sales_basis','avg_sale_daily','valid_pairs','pairs','stock_complete']
                a_labels=dict(labels,valid_pairs='Verified stock rows',pairs='Recorded rows',stock_complete='Stock complete')
                ideas_table88(st,detail[a_cols].rename(columns=a_labels),hide_index=True,width="stretch",height=300)
                checks=[]
                for c in ['known_stock',*SALES]:
                    # Reconcile the same visible item subtotals, including partial coverage.
                    subtotal=detail[c].sum(min_count=1)
                    val=chosen[c]
                    status='Matches' if pd.notna(subtotal) and pd.notna(val) and np.isclose(subtotal,val,atol=1e-8,rtol=0) else ('Unavailable' if pd.isna(subtotal) and pd.isna(val) else 'Review')
                    checks.append({'Measure':labels[c],'Sum of item rows':subtotal,'Design total (known)':val,'Items with values':int(detail[c].notna().sum()),'Check':status})
                ideas_table88(st,pd.DataFrame(checks),hide_index=True,width="stretch")
                st.caption('A catalogue item not in this snapshot is not counted as zero. To verify source completeness, compare the saved planning scope with the dated inventory and sales extracts.')
        if st.button('Prepare Excel download',key='dp43_prepare'):
            st.session_state['dp43_excel']=(table.to_csv(index=False),excel_bytes(table))
        saved=st.session_state.get('dp43_excel')
        if saved and saved[0]==table.to_csv(index=False):
            st.download_button('Download Excel',saved[1],file_name=f'retail_demand_{"design" if by_design else "item"}_{h}days.xlsx',mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='dp43_xlsx')
        st.download_button('Download CSV',safe_export(table).to_csv(index=False).encode('utf-8-sig'),file_name=f'retail_demand_{"design" if by_design else "item"}_{h}days.csv',mime='text/csv',key='dp43_csv')
        if sales_error or q.l15d_net_units.isna().any():
            with st.expander('15-day sales source diagnostics'):
                st.caption('Planning run: '+run.name+' | Linked storewise run: '+str(m['source_storewise_run_id']))
                st.caption('Verified item/store rates: '+str(int(q.l15d_net_units.notna().sum()))+' / '+str(len(q)))
                if sales_error:st.caption(sales_error)
                st.caption('Check the sales source and linked saved reports in your existing project. Existing V43 values are shown below for reference only, not as 15-day estimates.')
                ref=q[ ['item_id','location_id','l7d_net_units','l30d_net_units','l60d_net_units','avg_sale_7d'] ].copy()
                ideas_table88(st,ref,hide_index=True,width="stretch",height=260)
        if fresh:
            st.caption('The December 15 register is a refreshed adaptive baseline. The saved December 8 ML model comparison is not a refreshed model run.')
            return
        if st.checkbox('Optional: ML forecast comparison and accuracy',key='dp65_show_ml'):
            if by_design:st.caption('Saved model and transfer details below remain at item/store level for the selected designs.')
            st.caption('Experimental model forecasts and saved ROS-7 comparison metrics are unchanged; the main business register uses the adaptive 15/30/60-day sales rate. These may be fractional and may predict demand even with no recent sales. Horizon review means 45-day forecast is lower than 30-day forecast.')
            st.caption('Model review checks passed.' if g.all_gates_pass else 'Model review checks not all passed; experimental forecast only.')
            st.caption(f'Saved run: {run.name} · Selected forecast method: {g.selected_method}. A statistical method may win over ML. Sales are a proxy for demand; stockouts may hide unmet demand.')
            c=st.columns(3)
            for col,(l,v) in zip(c,[('Selected test WAPE',g.selected_test_wape),('ROS-7 test WAPE',g.ros7_test_wape),('Best baseline WAPE',g.best_baseline_test_wape)]):col.metric(l,'N/A' if pd.isna(v) else f'{v:.2f}%')
            ideas_table88(st,gates.loc[gates.horizon.eq(h)],hide_index=True,width="stretch")
            st.caption('Physical inventory is not confirmed available stock. Lead times, incoming stock, reservations and warehouse stock are not verified. Horizons are alternative plans.')
            register(st,q,FIELDS,'dp43_detailed_register')
        if st.checkbox('Optional: transfer and warehouse planning',key='dp65_show_warehouse'):
            st.caption('Saved network scenarios, not recalculated after filtering. No orders or transfers are approved. Donor reserve includes the provisional safety buffer.')
            scope=pd.MultiIndex.from_frame(q[['item_id','location_id']]); mask=pd.MultiIndex.from_frame(moves[['item_id','donor_location_id']].rename(columns={'donor_location_id':'location_id'})).isin(scope)|pd.MultiIndex.from_frame(moves[['item_id','recipient_location_id']].rename(columns={'recipient_location_id':'location_id'})).isin(scope)
            z=moves.loc[mask].copy()
            c=st.columns(3)
            for col,(l,v) in zip(c,[('IST received in scope',total(q.scenario_received_units)),('IST sent in scope',total(q.scenario_sent_units)),('Residual warehouse request',total(q.scenario_warehouse_request_units))]):col.metric(l,fmt(v))
            st.caption('Held gaps are excluded from warehouse scenarios; missing values are unknown, not zero.')
            if len(z):register(st,z,list(z.columns),'dp43_transfers')
            else:st.info('No saved transfer routes match this selection.')
            register(st,q,FIELDS+['scenario_received_units','scenario_sent_units','scenario_stock_after_ist','scenario_warehouse_request_units','reviewable_warehouse_request_units'],'dp43_warehouse')

    return render

def main():
    import streamlit as st
    from dotenv import load_dotenv
    from sqlalchemy import create_engine, URL, text
    st.set_page_config(page_title='IDEAS | Retail Intelligence',page_icon='📊',layout='wide',initial_sidebar_state='expanded')
    st.markdown('''<style>
:root{--ideas-navy:#172B4B;--ideas-blue:#385B8B;--ideas-canvas:#F5F7FB;--ideas-teal:#296A64;--ideas-ink:#172B4A;--ideas-line:#DFE5ED;--ideas-header-height:72px;}
.stApp,[data-testid="stMain"]{background:var(--ideas-canvas);color:var(--ideas-ink)}
/* One full-width native header; sidebar starts below it. */
.block-container,[data-testid="stMainBlockContainer"]{padding-top:calc(var(--ideas-header-height) + 20px)!important;padding-bottom:24px;max-width:1560px}
[data-testid="stAppViewContainer"]{padding-top:0!important}
[data-testid="stHeader"]{position:fixed!important;top:0!important;left:0!important;right:0!important;width:100%!important;height:var(--ideas-header-height)!important;min-height:var(--ideas-header-height)!important;box-sizing:border-box;z-index:1000000!important;background:#FFFFFF!important;border-bottom:1px solid var(--ideas-line);pointer-events:none}
[data-testid="stHeader"] [data-testid="stToolbar"],[data-testid="stHeader"] button,[data-testid="stHeader"] a,[data-testid="stSidebarCollapsedControl"],[data-testid="stExpandSidebarButton"]{pointer-events:auto}
[data-testid="stHeader"]::before{content:"IDEAS";position:absolute;left:66px;top:50%;transform:translateY(-50%);width:145px;height:42px;display:flex;align-items:center;justify-content:center;font-size:24px;font-weight:800;color:var(--ideas-ink);pointer-events:none;background-repeat:no-repeat;background-size:contain;background-position:center}
[data-testid="stHeader"]::after{content:"RETAIL INTELLIGENCE | FOOTWEAR & BAGS";white-space:nowrap;position:absolute;left:234px;right:64px;top:50%;transform:translateY(-50%);font-size:clamp(16px,1.65vw,24px);line-height:1.2;font-weight:800;color:#172B4B;pointer-events:none;border-left:1px solid var(--ideas-line);padding-left:20px;overflow:hidden;text-overflow:ellipsis}
[data-testid="stAppDeployButton"]{display:none!important}
/* No separate white sidebar header. Keep the native toggle functional. */
[data-testid="stSidebar"]{background:var(--ideas-navy)!important;border-right:1px solid #263D5C;z-index:100!important;position:sticky!important;top:var(--ideas-header-height)!important;margin-top:var(--ideas-header-height)!important;height:calc(100vh - var(--ideas-header-height))!important;height:calc(100dvh - var(--ideas-header-height))!important;min-height:0!important;max-height:calc(100dvh - var(--ideas-header-height))!important}
[data-testid="stSidebarHeader"]{height:42px!important;min-height:42px!important;padding:5px 14px!important;justify-content:flex-start!important;align-items:center!important;background:var(--ideas-navy)!important}
[data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"]{position:relative;margin-left:0!important;margin-right:auto!important}
[data-testid="stSidebarHeader"] button,[data-testid="stSidebarHeader"] button svg{color:#D6E3F8!important;background:transparent!important;border:0!important;fill:currentColor}
[data-testid="stSidebarCollapsedControl"] button,[data-testid="stExpandSidebarButton"]{color:#385B8B!important;background:transparent!important;border:0!important}
[data-testid="stSidebarCollapsedControl"] button svg,[data-testid="stExpandSidebarButton"] svg{color:#385B8B!important;fill:currentColor}
@media(max-width:768px){[data-testid="stSidebar"]{position:fixed!important;margin-top:0!important}[data-testid="stHeader"]::before{left:52px;width:112px;height:36px}[data-testid="stHeader"]::after{left:180px;font-size:clamp(12px,2.2vw,17px);padding-left:13px;right:48px}}
@media(max-width:450px){[data-testid="stHeader"]::before{left:42px;width:90px;height:31px}[data-testid="stHeader"]::after{left:143px;font-size:12px;padding-left:9px;right:40px}}
@media(max-width:320px){[data-testid="stHeader"]::after{font-size:11px}}
[data-testid="stSidebarContent"]{background:transparent!important}
[data-testid="stSidebarNav"]{padding:6px 12px 8px!important;background:var(--ideas-navy)!important}
[data-testid="stSidebarNav"] ul{padding-left:0!important}
[data-testid="stSidebarNav"],[data-testid="stSidebarNav"] span,[data-testid="stSidebarNav"] p{color:#AFBFD5!important}
[data-testid="stSidebarNav"] a span,[data-testid="stSidebarNavLink"] span{white-space:normal!important;overflow:visible!important;text-overflow:unset!important;line-height:1.3!important}
[data-testid="stSidebarNavLink"]{min-width:0!important}
[data-testid="stSidebarNav"] a,[data-testid="stSidebarNavLink"]{border-radius:9px!important;margin:3px 0!important;padding:11px 10px!important;min-height:44px;color:#F4F7FC!important;text-decoration:none!important;gap:10px}
[data-testid="stSidebarNav"] a span,[data-testid="stSidebarNavLink"] span,[data-testid="stSidebarNavLink"] svg{color:inherit!important}
[data-testid="stSidebarNav"] a:hover,[data-testid="stSidebarNavLink"]:hover{background:#263F60!important;color:#fff!important}
[data-testid="stSidebarNav"] a[aria-current="page"],[data-testid="stSidebarNavLink"][aria-current="page"],[data-testid="stSidebarNavLink"][data-active="true"]{background:var(--ideas-blue)!important;color:#fff!important;font-weight:650}
[data-testid="stSidebarNavSeparator"]{border-color:#3A506D!important;background-color:transparent!important}
[data-testid="stSidebarNav"] [data-testid="stSidebarNavSeparator"], [data-testid="stSidebarNav"] [data-testid="stSidebarNavSectionHeader"], [data-testid="stSidebarNav"] [data-testid="stSidebarNavItems"]>div:not(:has(a)){color:#AFBFD5!important;font-size:12px;font-weight:650;letter-spacing:.035em;text-transform:uppercase}
[data-testid="stSidebarNav"] [data-testid="stSidebarNavSeparator"] *{color:#AFBFD5!important}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding:8px 16px 24px!important;color:#F4F7FC}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] p,[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] label,[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] summary,[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] summary span{color:#E5ECF6!important}
[data-testid="stSidebar"] [data-testid="stExpander"] details{background:transparent!important;border-color:#3A506D!important}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#AFBFD5!important;font-size:12px}
[data-testid="stMetric"]{background:white;border:1px solid var(--ideas-line);border-radius:11px;padding:15px 16px;box-shadow:none;min-height:90px}
[data-testid="stMetricLabel"]{color:#58677B;font-size:.85rem}
[data-testid="stMetricValue"]{color:#233D63;font-weight:650;font-size:1.65rem;letter-spacing:-.02em}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stContainer"]{border-color:var(--ideas-line);border-radius:11px}
[data-testid="stVerticalBlockBorderWrapper"]{background:white}
h1,h2,h3{color:var(--ideas-ink);letter-spacing:-.025em}
.hero{background:#172B4B;border-radius:12px;padding:24px;color:#fff;margin-bottom:16px}.hero h1{color:white;font-size:1.8rem;margin:6px 0}.hero p{color:#E3EBFA;margin:0;font-size:.95rem}.eyebrow{letter-spacing:.13em;font-size:.72rem;font-weight:700;color:#B7CCED}
[data-testid="stRadio"] input:checked + div{border-color:var(--ideas-blue)!important}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button{border:1px solid #CBD7E6;border-radius:8px;color:#233D63;background:#fff}
[data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover{border-color:var(--ideas-blue);color:#233D63;background:#EDF2F9}
/* Page hero and footer */
.web33-hero{background:linear-gradient(90deg,#173257 0%,#365D95 100%);border-radius:22px;padding:28px 32px;margin:8px 0 24px;color:#fff;box-shadow:0 10px 28px rgba(23,50,87,.12)}
.web33-eyebrow{display:flex;align-items:center;gap:10px;font-size:11px;letter-spacing:.18em;font-weight:700;color:#D6E3F8;text-transform:uppercase;margin-bottom:12px}.web33-brand{font-weight:900;color:#fff}.web33-sep{opacity:.7}
.web33-crumb{font-size:13px;color:#D6E3F8;font-weight:500;margin-bottom:10px}
.web33-hero h1{font-size:28px;line-height:1.16;font-weight:800;margin:0 0 8px;color:#fff}.web33-hero p{margin:0;color:#E7F0FD;font-size:14px}
.web30-footer{display:flex;justify-content:space-between;align-items:center;gap:15px;border-top:1px solid #dce3ec;padding:18px 2px 4px;margin-top:25px;font-size:12px;color:#63748a}.web30-footer strong{color:#233d63}.web30-footer>div:last-child{text-align:right}
/* The page hero replaces the duplicate dark-green store hero. */
.sw22-banner{display:none!important}
.web33-store-card{background:#fff;border:1px solid var(--ideas-line);border-radius:16px;padding:18px 18px 14px;box-shadow:0 4px 14px rgba(23,43,74,.05)}
.web33-store-head{display:flex;align-items:flex-start;gap:14px;justify-content:space-between;margin-bottom:14px}.web33-store-id{min-width:78px;background:#EDF3FB;color:#385B8B;border-radius:999px;padding:7px 10px;font-size:12px;font-weight:800;letter-spacing:.08em;text-align:center}.web33-store-meta{flex:1}.web33-store-title{font-size:24px;line-height:1.2;font-weight:800;color:#173257}.web33-store-sub{font-size:13px;color:#6B7C93;margin-top:4px}.web33-pill{border-radius:999px;padding:8px 12px;font-size:12px;font-weight:700;white-space:nowrap}.web33-pill-good{background:#E8F5F1;color:#296A64}.web33-pill-neutral{background:#EEF2F7;color:#35516E}.web33-pill-warn{background:#FDEEEE;color:#B34F51}.web33-pill-muted{background:#F7F0E5;color:#8D6A3B}
.web33-store-grid{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px;margin-bottom:14px}.web33-kpi{background:#F8FAFD;border:1px solid #E7EDF5;border-radius:12px;padding:12px 13px}.web33-kpi span{display:block;font-size:12px;color:#6B7C93;margin-bottom:6px}.web33-kpi strong{display:block;font-size:23px;color:#173257;line-height:1.15}.web33-mini-bars{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:12px}.web33-mini-bars label{display:block;font-size:12px;color:#6B7C93;margin-bottom:5px}.web33-track{height:10px;border-radius:999px;background:#E6EDF1;overflow:hidden}.web33-track>div{height:100%;border-radius:999px}.web33-store-notes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;font-size:12px;color:#607184}.web33-store-foot strong{color:#173257}.web33-store-actions{margin-top:12px}
@media(max-width:1100px){.web33-store-grid{grid-template-columns:repeat(3,minmax(0,1fr))}.web33-store-notes{grid-template-columns:1fr}.web33-store-head{flex-wrap:wrap}}@media(max-width:760px){.web33-hero{padding:22px 18px}.web33-store-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.web33-mini-bars{grid-template-columns:1fr}.web33-store-title{font-size:20px}}@media(max-width:560px){.web33-store-grid{grid-template-columns:1fr}.web33-store-head{align-items:flex-start}.web33-pill{white-space:normal}}
[data-testid="stPlotlyChart"]{background:#fff;border:1px solid var(--ideas-line);border-radius:11px;overflow:hidden;padding:5px}
@media(max-width:720px){.block-container,[data-testid="stMainBlockContainer"]{padding-left:1rem!important;padding-right:1rem!important}.web30-pagehead h1{font-size:24px}.web30-footer{align-items:flex-start;flex-direction:column}.web30-footer>div:last-child{text-align:left}}

/* V38 store cards: scoped visual layer, native buttons retain callbacks. */
[data-testid="stButton"] button[kind="primary"], [data-testid="stButton"] button[data-testid="stBaseButton-primary"]{background:#385B8B!important;color:white!important;border:1px solid #385B8B!important;font-weight:650!important;border-radius:9px!important;min-height:44px!important}
[data-testid="stButton"] button[kind="primary"]:hover,[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover{background:#29486F!important;border-color:#29486F!important;color:white!important}
[data-testid="stButton"] button[kind="primary"]:focus-visible,[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:focus-visible{outline:3px solid #9DB9DF!important;outline-offset:2px}
.web38-card{color:#172B4A;padding:6px 8px 0;min-width:0}.web38-head{display:flex;align-items:center;gap:14px;padding:0 0 18px;border-bottom:1px solid #DFE5ED}.web38-store-icon{width:52px;height:52px;flex:0 0 52px;display:grid;place-items:center;background:#E8EEF7;border-radius:13px;color:#385B8B}.web38-store-icon svg{width:29px;height:29px}.web38-meta{flex:1;min-width:0}.web38-number{font-size:11px;letter-spacing:.08em;font-weight:650;color:#64748B}.web38-title{font-size:22px;font-weight:750;line-height:1.25;overflow-wrap:anywhere;margin:3px 0}.web38-sub{font-size:12px;color:#64748B}.web38-head .web33-pill{align-self:flex-start}.web38-kpis,.web38-metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.web38-kpis{padding:20px 0}.web38-kpi span,.web38-metric span{display:flex;align-items:center;gap:7px;color:#5E6B7D;font-size:13px;line-height:1.4;min-height:19px}.web38-kpi svg{width:16px;height:16px;color:#385B8B;flex-shrink:0}.web38-kpi strong,.web38-metric strong{display:block;margin-top:8px;font-size:clamp(19px,2vw,27px);font-weight:700;line-height:1.2;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}.web38-panel{background:#F7F9FC;border-radius:12px;padding:14px 16px 16px}.web38-metric.actual strong{color:#296A64}.web38-metric.expected strong{color:#385B8B}.web38-bar{margin-top:14px}.web38-barlabel{display:flex;justify-content:space-between;gap:12px;color:#5E6B7D;font-size:12px;margin-bottom:5px}.web38-barlabel strong{color:#172B4A;font-variant-numeric:tabular-nums}.web38-track{height:10px;border-radius:99px;background:#E4EAF0;overflow:hidden}.web38-track>div{height:100%;border-radius:99px}.web38-missing{background:repeating-linear-gradient(135deg,#edf1f4,#edf1f4 5px,#dce3e8 5px,#dce3e8 8px)}.web38-foot{font-size:12px;color:#64748B;line-height:1.65;padding:0 8px 5px}.web38-foot strong{color:#172B4A}.web38-head .web33-pill-neutral{background:#EDF1F5;color:#364B64}
@media(max-width:760px){.web38-title{font-size:19px}.web38-head{flex-wrap:wrap}.web38-kpis,.web38-metrics{gap:10px}.web38-kpi strong,.web38-metric strong{font-size:19px}.web38-kpi span,.web38-metric span{font-size:11px}.web38-panel{padding:12px}.web38-head .web33-pill{white-space:normal}}
@media(max-width:420px){.web38-kpis,.web38-metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.web38-head{gap:10px}}
</style>''',unsafe_allow_html=True)
    root=next((p for p in Path(__file__).resolve().parents if (p/'.env').is_file()),None)
    if root is None: st.error('Save this file in the project app folder. Existing project .env is required.'); st.stop()
    website_native_brand(st,root)
    report=root/'reports'/'outcome_1'
    @st.cache_data(ttl=300,show_spinner=False)
    def load_live():
        load_dotenv(root/'.env',override=True)
        required=['DB_HOST','DB_PORT','DB_NAME','DB_USER','DB_PASSWORD']
        if any(not os.getenv(k) for k in required): raise ValueError('Required DB settings missing in .env')
        url=URL.create('postgresql+psycopg',username=os.environ['DB_USER'],password=os.environ['DB_PASSWORD'],host=os.environ['DB_HOST'],port=int(os.environ['DB_PORT']),database=os.environ['DB_NAME'])
        engine=create_engine(url,connect_args={'connect_timeout':10,'options':'-c default_transaction_read_only=on -c statement_timeout=120000'})
        try:
            import time
            start=time.perf_counter()
            with engine.connect() as c: raw=pd.read_sql(text('SELECT '+', '.join(COLS)+' FROM raw.retail_sales'),c)
            print(f'[IDEAS V67] live PostgreSQL sales query: {time.perf_counter()-start:.2f}s',flush=True)
            start=time.perf_counter(); d,m=prepare(raw)
            print(f'[IDEAS V67] live reporting preparation: {time.perf_counter()-start:.2f}s',flush=True)
            return d,m,datetime.now().astimezone().strftime('%d %b %Y · %H:%M:%S %Z')
        finally: engine.dispose()
    @st.cache_data(ttl=600,show_spinner=False)
    def load_images(allow_unique_subset=False):
        # Same read-only database configuration as the sales loader.
        load_dotenv(root/'.env',override=True)
        url=URL.create('postgresql+psycopg',username=os.environ['DB_USER'],password=os.environ['DB_PASSWORD'],host=os.environ['DB_HOST'],port=int(os.environ['DB_PORT']),database=os.environ['DB_NAME'])
        engine=create_engine(url,connect_args={'connect_timeout':5,'options':'-c default_transaction_read_only=on -c statement_timeout=10000'})
        try:
            with engine.connect() as c:
                exists=c.execute(text("SELECT to_regclass('raw.product_images') IS NOT NULL")).scalar()
                if not exists:
                    return pd.DataFrame(columns=['item_id','image_url']), 'Import raw.product_images to enable photos.'
                imgs=pd.read_sql(text('SELECT item_id, image_url FROM raw.product_images'),c)
            imgs['item_id']=imgs.item_id.astype('string')
            if imgs.item_id.duplicated().any():
                if not allow_unique_subset:
                    return pd.DataFrame(columns=['item_id','image_url']), 'Duplicate image item IDs: review raw.product_images.'
                imgs=imgs.loc[~imgs.item_id.duplicated(keep=False)].copy()
            imgs=imgs[imgs.image_url.map(valid_image_url)].copy()
            return imgs, ''
        finally: engine.dispose()
    @st.cache_data(show_spinner=False)
    def csv_file(path,mtime):
        return pd.read_csv(path,dtype={k:str for k in FKEY+KEY},keep_default_na=False,na_values=[''])
    def get_file(name,cols):
        p=report/name
        if not p.is_file(): st.warning(f'Missing {name}. Run the export section of Notebook 02.'); return None
        f=csv_file(str(p),p.stat().st_mtime)
        if set(cols)-set(f.columns): st.warning(f'{name} has incompatible columns. Use the revised store-wise notebook.'); return None
        return f
    def multi(d,c,label,prefix):
        opts=sorted(d[c].dropna().astype(str).unique().tolist())
        key=prefix+c
        if key in st.session_state: st.session_state[key]=[v for v in st.session_state[key] if v in opts]
        chosen=st.multiselect(label,opts,key=key,placeholder='All',format_func=display_category if c in CATEGORY_FIELDS else str)
        return d[d[c].astype(str).isin(chosen)] if chosen else d
    def table(d):
        conf={c:st.column_config.NumberColumn(c.replace('_',' ').title(),format='percent') for c in ['sell_through','projected_sell_through'] if c in d}
        ideas_table88(st,display_table(d),hide_index=True,width="stretch",column_config=conf)
    def chart(fig,key): st.plotly_chart(fig,width="stretch",theme=None,key=key,config={'displaylogo':False,'scrollZoom':False})
    def kpis(d,compact=False):
        v=totals(d)
        specs=[('Receiving',v['receiving'],'num'),('Sold',v['sold'],'num'),('On hand',v['on_hand'],'num'),('Flush out',v['sell_through'],'pct')]
        for c,(label,x,k) in zip(st.columns(4),specs): c.metric(label,fmt(x,k))
        if not compact:
            for c,(label,x,k) in zip(st.columns(3),[('Net sales incl. tax',v['sales_value'],'money'),('Avg selling price',v['asp'],'money'),('Available on hand',v['available_onhand'],'num')]): c.metric(label,fmt(x,k))
    def product_image(item):
        # Prefer the existing approved local image, then the Shopify mapping.
        # Local image paths are restricted to the project image directory.
        path=root/'data'/'images'/'image_index.csv'
        if path.is_file():
            idx=csv_file(str(path),path.stat().st_mtime)
            if {'item_id','image_path'}<=set(idx):
                hits=idx.loc[idx.item_id.astype(str).eq(str(item)),'image_path'].dropna()
                if len(hits):
                    base=(root/'data'/'images').resolve(); img=(base/str(hits.iloc[0])).resolve()
                    if img.is_relative_to(base) and img.is_file() and img.suffix.lower() in {'.png','.jpg','.jpeg','.webp'}:
                        st.image(str(img),width=160); return
        try:
            imgs,_=load_images()
            hits=imgs.loc[imgs.item_id.astype(str).eq(str(item)),'image_url']
            if len(hits):
                st.image(hits.iloc[0],width=180)
                return
        except Exception:
            pass
        st.caption('Product photo not mapped yet.')
    @st.cache_data(show_spinner=False, max_entries=256)
    def card_thumbnail(path, mtime):
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            im.thumbnail((360,440))
            buffer=io.BytesIO(); im.save(buffer,format='JPEG',quality=85)
        return 'data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode('ascii')

    def predictive_photo_sources():
        # Saved pages are not blocked by live PostgreSQL. Use the bundled image catalogue
        # and approved local files by default; live mapping is an explicit opt-in.
        live=bool(st.session_state.get('ideas65_live_photos',False))
        cp=root/'data'/'images'/'itemwise_image_catalogue.csv'
        path=root/'data'/'images'/'image_index.csv'
        key=(live,perf_files_stamp([root/'.env',cp,path]))
        def build():
            mapping={}
            if cp.is_file():
                try:
                    catalogue=itemwise_photo_catalogue(cp)
                    mapping.update({k:v.image_url for k,v in catalogue.items() if v.source_item_id==k})
                except (OSError,ValueError,KeyError):pass
            if live:
                try:
                    imgs,_=load_images(allow_unique_subset=True)
                    mapping.update({str(i):u for i,u in zip(imgs.item_id,imgs.image_url) if valid_image_url(u)})
                except Exception:
                    pass
            if path.is_file():
                try:
                    idx=csv_file(str(path),path.stat().st_mtime)
                    if {'item_id','image_path'}<=set(idx):
                        base=(root/'data'/'images').resolve()
                        for item,rel in idx[['item_id','image_path']].dropna().itertuples(index=False,name=None):
                            img=(base/str(rel)).resolve()
                            if img.is_relative_to(base) and img.is_file() and img.suffix.lower() in {'.png','.jpg','.jpeg','.webp'}:
                                mapping[str(item)]=img
                except Exception:
                    pass
            return mapping
        return perf_memo('photo_sources',key,build,ttl=300)

    def itemwise_photo_sources():
        return predictive_photo_sources()

    def monthly_predictive_page():
        st.subheader('Predictive Sell-through Intelligence')
        selection=season79_buttons(st,root,'design')
        if st.radio('Reporting workspace',['December · 1–15 actual vs expected / 16–31 forecast','Existing November / original design forecast archive'],index=0,horizontal=True,key='dec60_dw_mode').startswith('December'):
            dec15_national_workspace(st,root,True,itemwise_photo_sources,card_thumbnail,selection);return
        st.warning('Experimental sales forecasts — not approved for stock planning. Actual reporting measure is unchanged; expected ratios are conditional benchmarks.')
        base=report/'horizon_sell_through'
        runs=sorted(base.glob('*/runs/*/sell_through_horizons.csv'),reverse=True)
        if not runs:
            st.info('Run Notebook 09 v2 first.'); return
        months=sorted({p.parents[2].name for p in runs},reverse=True)
        vintage=st.selectbox('Forecast vintage',months,key='st_vintage')
        paths=[p for p in runs if p.parents[2].name==vintage]
        choice=st.selectbox('Saved run',paths,format_func=lambda p:p.parent.name,key='st_savedrun')
        f=pd.read_csv(choice,dtype={'design_id':str,'representative_item_id':str,'target_month':str})
        required={'target_month','horizon','horizon_days','design_id','actual_net_units','predicted_net_units','verified_supply','forecast_status','family','level_4','price','representative_item_id','as_of_date','model'}
        if not required.issubset(f.columns) or f.duplicated(['target_month','horizon','design_id']).any():
            st.error('Incompatible forecast export. Run Notebook 09 v2.'); return
        periods=sorted(f.target_month.unique()); a,b=st.columns(2)
        with a: target=st.radio('Month / view',periods,format_func=lambda x:f'{x} · forecast' if x==vintage else f'{x} · expected vs actual',horizontal=True,key='st_target')
        horizon_options=[h for h in ['7D','15D','30D','FULL_MONTH'] if h in f.loc[f.target_month.eq(target),'horizon'].unique()]
        with b: horizon=st.radio('Cumulative period',horizon_options,format_func=lambda x:{'7D':'7 days','15D':'15 days','30D':'30 days','FULL_MONTH':'Full month'}[x],horizontal=True,key='st_horizon')
        q=f[(f.target_month==target)&(f.horizon==horizon)].copy()
        if q.empty: st.info('No forecast rows.'); return
        is_future=target==vintage; period=pd.Period(target,'M'); n=int(q.horizon_days.iloc[0]); end=period.start_time+pd.Timedelta(days=n-1)
        st.caption(f'{period.start_time.date()} – {end.date()} · model {q.model.iloc[0]} · as-of cutoff {q.as_of_date.iloc[0]} (reconstructed as-of run)')
        if st.button('Refresh live actuals',key='pred_refresh'): load_live.clear(); load_images.clear()
        try:
            with st.spinner('Reading live PostgreSQL reporting data…'):
                raw,master,loaded=load_live()
        except Exception as e: st.error(f'Unable to load existing actual dashboard data: {type(e).__name__}. Check database connection and validation.'); return
        # Existing dashboard functions are the sole source of actual reporting measures.
        if is_future:
            detail=master.copy(); detail['sold']=np.nan; detail['sales_value']=np.nan; detail['missing_stock']=detail.on_hand.isna(); detail['negative_stock']=detail.on_hand.lt(0)
        else:
            detail,_=calculate(master,raw,period.start_time,end)
        detail,q,withheld=season79_archive(detail,q,selection)
        if detail.empty and q.empty:st.info('No designs for this season and period.');return
        if withheld:st.caption('Season totals include only matching items. Whole-design forecasts are hidden for mixed-season designs.')
        d=prediction_reporting_join(detail,q,is_future)
        st.caption('Actual reporting data loaded: '+loaded+' · actual sales use the selected dates; on-hand remains the fixed reporting snapshot. Design filters use the design-level representative category; use the original workspace for exact source-category slices.')
        with st.container(border=True):
            st.markdown('**Filter predictive catalogue**')
            family_choice=st.radio('Product family',['All','Shoes','Bags','Other / review'],horizontal=True,key='pred13_family')
            if family_choice!='All': d=d[d.family.eq(family_choice)]
            d=multi(d,'level_4','Product type','pred11_')
            search=st.text_input('Search design / product',key='pred11_search')
            if search: d=d[d.design_id.str.contains(search,case=False,regex=False,na=False)]
            # Same design identity and source rows as actual reporting. Both variant
            # selections must match the SAME item/store row; no Cartesian matches.
            variant_scope=select_matching_variants(detail,d.design_id)
            a,b=st.columns(2)
            with a: colour_rows=multi(variant_scope,'invent_color','Colour','pred13_')
            with b: variant_rows=multi(colour_rows,'invent_size','Size','pred13_')
            colours=st.session_state.get('pred13_invent_color',[])
            sizes=st.session_state.get('pred13_invent_size',[])
            variant_active=bool(colours or sizes)
            if variant_active:
                d=d[d.design_id.isin(variant_rows.design_id.unique())].copy()
                def variant_labels(x): return ', '.join(sorted(set(x.dropna().astype(str))))
                matched=variant_rows.groupby('design_id')[['invent_color','invent_size']].agg(variant_labels).rename(columns={'invent_color':'matched_colours','invent_size':'matched_sizes'})
                d=d.merge(matched,on='design_id',how='left',validate='one_to_one')
            st.caption('Colour and size select designs containing matching recorded variants. Predictions, comparisons and cards remain whole-design totals across all colours, sizes and stores. Variant-specific forecasts are not available.')
        if d.empty: st.info('No matching designs.'); return
        if variant_active:
            # Separate actual-only view with exact source-grain colour/size selection.
            # The whole-design forecast is never joined onto individual variant rows.
            st.markdown('#### Selected variants — exact reporting totals')
            st.caption('Only the selected colour/size combinations. Separate from whole-design prediction KPIs below. Stock remains the fixed imported snapshot.')
            if is_future:
                c=st.columns(2)
                c[0].metric('Recorded on hand · selected variants',fmt(variant_rows.on_hand.sum(min_count=1)))
                c[1].metric('Matched designs',f'{variant_rows.design_id.nunique():,}')
                st.caption('No variant-level December forecast or actual sales is displayed here.')
                vtable=variant_rows.groupby(['design_id','invent_color','invent_size'],dropna=False).on_hand.sum(min_count=1).reset_index()
            else:
                vt=totals(variant_rows)
                c=st.columns(4)
                for col,(label,value,kind) in zip(c,[('Recorded units',vt['sold'],'num'),('Recorded on hand',vt['on_hand'],'num'),('Calculated supply',vt['receiving'],'num'),('Actual flush-out',vt['sell_through'],'pct')]):
                    col.metric(label,fmt(value,kind))
                vtable=summary(variant_rows,['design_id','invent_color','invent_size'])
            with st.expander('Selected colour and size details — reporting only'):
                table(vtable)
                st.download_button('Download selected variant actuals / stock',vtable.to_csv(index=False).encode('utf-8'),'selected_variant_reporting.csv','text/csv',key='pred13_variant_download')
            st.markdown('#### Whole-design performance — matching designs')
        with st.expander('How to read the performance metrics and formulas'):
            st.markdown('''**Expected units:** LightGBM estimates net monthly sales from historical patterns, then distributes them over the selected cumulative period. Decimal units are model expectations, not fractional physical products.

**Recorded units:** net sales (signed quantity, including returns) in the selected dates. **Recorded on hand:** the imported physical stock snapshot; its date is not confirmed.

**November supply base:** recorded net units sold + recorded on hand (calculated receiving, not actual receipt transactions). **Actual sell-through:** recorded units ÷ supply base. **Expected sell-through:** predicted units ÷ that same supply base. Both ratios are displayed as percentages. This is a retrospective benchmark using an actual-dependent denominator.

**Performance gap:** actual sell-through minus expected sell-through, in percentage points. **Sales shortfall:** expected units minus actual units when positive. **Sales above expected:** actual units minus expected units when positive. Gaps above +5 pp or below −5 pp are labelled above or below expectation; otherwise on expectation (provisional business rule).

**December supply base:** verified opening inventory + planned net supply if available; the optional scenario uses recorded on-hand as opening inventory with no receipts or transfers. **Predicted sell-through:** predicted units ÷ that supply. **Conditional remaining:** max(0, supply − predicted units). **Potential stock shortfall:** max(0, predicted units − supply). Ratios over 100% flag a stock constraint or invalid assumption, not achievable sell-through.

**Scope:** cards show full designs, not individual colours/sizes. Prices and images are representative of a design and may differ by variant. Missing inputs remain blank. The forecasts are experimental, not approved for stock planning.''')
        if not is_future:
            # Compare live actuals against the saved history only as a source reconciliation check.
            live=d.sold.sum(min_count=1); hist=d.history_actual_units.sum(min_count=1)
            by_design_delta=(d.sold.fillna(0)-d.history_actual_units.fillna(0)).abs()
            mismatch=int(((by_design_delta>0.001)&(d.history_actual_units.notna() if selection[0]!='All' else True)).sum())
            if mismatch and selection[0]=='All': st.warning(f'Sales history versus live reporting: {mismatch:,} design differences in this view (live {fmt(live)} vs history {fmt(hist)} units). Review scope before presenting comparisons.')
            denom=d.reporting_supply.sum(min_count=1); actual=live/denom if pd.notna(denom) and denom!=0 else np.nan
            c=st.columns(4); c[0].metric('Actual sold · reporting',fmt(live)); c[1].metric('Recorded on hand',fmt(d.on_hand.sum(min_count=1))); c[2].metric('Calculated receiving',fmt(denom)); c[3].metric('Actual flush-out · reporting',fmt(actual,'pct'))
            paired=d[d.reporting_supply.gt(0)&d.predicted_net_units.notna()&d.in_reporting&d.missing_stock.eq(0)&d.negative_stock.eq(0)]
            # DAX-style aggregation ignores blank sold rows; retain known stock in the matched denominator.
            total=paired.reporting_supply.sum(); aa=paired.sold.sum(min_count=1)/total if total>0 else np.nan; ee=paired.predicted_net_units.sum()/total if total>0 else np.nan
            st.caption(f'Comparable subset: {len(paired):,} / {len(d):,} designs. Both ratios use the same post-period reporting supply (blank recorded sales retained in the source; totals ignore blanks); this is a retrospective comparison, not a verified as-of inventory forecast.')
            c=st.columns(4); c[0].metric('Expected flush-out · benchmark',fmt(ee,'pct')); c[1].metric('Actual flush-out · matched',fmt(aa,'pct')); c[2].metric('Gap (pp)',f'{100*(aa-ee):+.2f}' if pd.notna(aa) and pd.notna(ee) else '—'); c[3].metric('Expected sales · matched',fmt(paired.predicted_net_units.sum(min_count=1)))
            act='reporting_actual_ratio'; exp='reporting_expected_ratio'; supply='reporting_supply'; gap='reporting_gap_pp'
        else:
            st.caption('Future month: sales are predicted using historical data only. Recorded stock is not assumed to be opening inventory unless verified.')
            scenario=st.checkbox('Show conditional sell-through using recorded stock, assuming no receipts',value=False,key='pred11_scenario')
            if scenario: st.warning('Scenario only: the current stock snapshot may not be the stock at forecast origin. No future receipts or transfers are assumed. Uncapped sales forecasts above the stock base are flagged.')
            supply='scenario_supply' if scenario else 'verified_supply'; exp='scenario_ratio' if scenario else 'verified_expected_ratio'; act='reporting_actual_ratio'; gap='reporting_gap_pp'
            eligible=d[d[supply].gt(0)&d.predicted_net_units.notna()]; den=eligible[supply].sum(); ratio=eligible.predicted_net_units.sum()/den if den>0 else np.nan
            c=st.columns(4); c[0].metric('Experimental predicted units',fmt(d.predicted_net_units.sum(min_count=1))); c[1].metric('Forecasted designs',f'{d.predicted_net_units.notna().sum():,}'); c[2].metric('Designs with '+('scenario' if scenario else 'verified')+' supply',f'{len(eligible):,}'); c[3].metric('Expected ST · '+('scenario' if scenario else 'verified supply'),fmt(ratio,'pct'))
            if not len(eligible): st.info('Verified opening/planned supply is missing. Enable the clearly labelled stock scenario for demonstration, or obtain confirmed supply for actual forecasting.')
            else: st.caption(f'Ratio is for the {len(eligible):,} matched designs only, not the whole portfolio. Values above 100% flag a stock constraint or incorrect supply assumption.')
        # Forecast gaps are available only for comparable designs with valid stock.
        chart_rows=d[d[exp].notna()].sort_values('predicted_net_units',ascending=False).head(12)
        if len(chart_rows):
            fig=go.Figure(); fig.add_bar(y=chart_rows.design_id,x=chart_rows[exp]*100,name='Expected (experimental)',orientation='h',marker_color=GREEN)
            if not is_future: fig.add_bar(y=chart_rows.design_id,x=chart_rows[act]*100,name='Actual (reporting)',orientation='h',marker_color='#8B9EB9')
            style(fig,max(350,35*len(chart_rows)+130)); fig.update_layout(barmode='group',xaxis_title='Sell-through (%)',yaxis={'autorange':'reversed'},margin=dict(l=10,r=20,t=35,b=30),bargap=.3)
            st.plotly_chart(fig,width="stretch",config={'displaylogo':False})
        st.markdown('### Design performance catalogue')
        st.caption('Whole-design predictions across all variants and stores · select a period above · missing data is never shown as zero.' if selection[0]=='All' else 'Showing '+selection[0]+' products only. Forecasts require a single-season design.')
        toolbar=st.columns([2,1])
        with toolbar[0]:
            options=['Highest expected sales','Highest recorded sales','Largest below-expectation gap'] if not is_future else ['Highest expected sales','Highest recorded stock']
            order=st.selectbox('Sort designs',options,key='pred12_sort_'+str(is_future))
        with toolbar[1]:
            per=st.selectbox('Designs per page',[6,12,24],index=1,key='pred12_per')
        sort_col={'Highest expected sales':'predicted_net_units','Highest recorded sales':'sold','Largest below-expectation gap':gap,'Highest recorded stock':'on_hand'}[order]
        ordered=d.sort_values([sort_col,'design_id'],ascending=[order=='Largest below-expectation gap',True],na_position='last')
        pages=max(1,(len(ordered)+per-1)//per)
        # Keep page state local to the filter combination and clamp on data refresh.
        page_key='pred12_page_'+selection[0]+target+horizon+str(per)+order+family_choice+str(st.session_state.get('pred11_level_4',[]))+str(colours)+str(sizes)+search
        pg=max(1,min(pages,int(st.session_state.get(page_key,1))))
        st.session_state[page_key]=pg
        start=(pg-1)*per; shown=ordered.iloc[start:start+per]
        st.caption(f'Showing {start+1:,}–{start+len(shown):,} of {len(ordered):,} designs')
        sources=predictive_photo_sources(); cards=[]
        photo_variants=select_matching_variants(detail,shown.design_id)
        for _,v in shown.iterrows():
            src, photo_item, photo_note=resolve_design_photo(photo_variants,v.design_id,v.representative_item_id,sources,colours,sizes)
            if isinstance(src,Path):
                try: src=card_thumbnail(str(src),src.stat().st_mtime)
                except Exception: src=None
            cards.append(predictive_card_html(v,is_future,supply,exp,act,gap,src,scenario if is_future else False,photo_note))
        st.markdown(PREDICTIVE_CARD_CSS+'<div class="pred-grid">'+''.join(cards)+'</div>',unsafe_allow_html=True)
        def change_page(target_page):
            st.session_state[page_key]=max(1,min(pages,target_page))
            website_request_top(st.session_state)
        _,previous,indicator,nxt,_=st.columns([2,1.5,2,1.5,2])
        with previous:
            st.button('‹ Previous',key='pred12_prev',disabled=pg<=1,on_click=change_page,args=(pg-1,),width="stretch")
        with indicator:
            st.markdown(f'<div style="text-align:center;padding:9px;color:#586982;font-weight:650">Page {pg:,} of {pages:,}</div>',unsafe_allow_html=True)
        with nxt:
            st.button('Next ›',key='pred12_next',disabled=pg>=pages,on_click=change_page,args=(pg+1,),width="stretch")
        with st.expander('Reconcile a design with the Visual product catalogue — individual SKU details'):
            st.caption(f'Period: {period.start_time.date()} to {end.date()}. Includes all stores and variants of the selected design. Use identical dates and store filters in the original catalogue. The stock snapshot is unchanged. No SKU-level forecasts are generated.')
            choices=sorted(d.design_id.astype(str).unique())
            picked=st.selectbox('Design to inspect',choices,key='pred14_reconcile_design')
            rows=select_matching_variants(detail,[picked])
            if rows.empty: st.info('No corresponding rows in the live reporting table.')
            else:
                if is_future:
                    sku=rows.groupby(['item_id','invent_color','invent_size'],dropna=False).on_hand.sum(min_count=1).reset_index()
                    st.caption('Future month: recorded stock only; no actual sales or SKU forecast.')
                else:
                    sku=summary(rows,['item_id','invent_color','invent_size'])
                    t=totals(rows)
                    c=st.columns(4)
                    for col,(label,value,kind) in zip(c,[('Whole design sold',t['sold'],'num'),('Whole design on hand',t['on_hand'],'num'),('Whole design supply',t['receiving'],'num'),('Whole design actual ST',t['sell_through'],'pct')]): col.metric(label,fmt(value,kind))
                    sku=sku[['item_id','invent_color','invent_size','sold','on_hand','receiving','sell_through']]
                ideas_table88(st,sku,hide_index=True,width="stretch",column_config={'sell_through':st.column_config.NumberColumn('Actual flush-out',format='percent')} if not is_future else {})
                st.download_button('Download SKU reconciliation',sku.to_csv(index=False).encode('utf-8'),'sku_reconciliation.csv','text/csv',key='pred14_reconcile_download')
        st.markdown('#### All designs')
        cols=['design_id','sold','predicted_net_units',supply,act,exp,gap] if not is_future else ['design_id','predicted_net_units',supply,exp]
        view=d[cols].copy(); conf={c:st.column_config.NumberColumn(c.replace('_',' ').title(),format='percent') for c in [act,exp] if c in view}
        ideas_table88(st,view,hide_index=True,width="stretch",column_config=conf)
        st.download_button('Download filtered results',d.to_csv(index=False).encode('utf-8'),'sell_through_filtered.csv','text/csv')
        gp=choice.parent/'quality_gates.csv'
        if gp.is_file():
            with st.expander('Historical quality gates — experimental',expanded=True): ideas_table88(st,pd.read_csv(gp),hide_index=True)

    # The single global wordmark lives in the fixed header; leave native collapse controls visible.
    # Settings are in the shared entrypoint, not owned by an individual page.
    with st.sidebar.expander('Settings',expanded=False):
        auto=st.toggle('Auto-refresh actual data (30 sec)',value=False,key='web30_auto')
        st.toggle('Use live database photos on saved forecast pages',value=False,key='ideas65_live_photos',help='Off uses the bundled catalogue and approved local photos, so forecast pages do not wait for PostgreSQL image queries.')
        st.caption('Read-only reporting. Predictions use saved notebook runs.')
    def dashboard(page):
        website_apply_scroll(st)
        if page=='IST review':
            website_ist_workspace(st,root); return
        if page=='Predictive sell-through':
            monthly_predictive_page(); return
        if page=='Item-wise predictive sell-through':
            itemwise_workspace(st,root,itemwise_photo_sources,card_thumbnail,multi); return
        if page=='Store-wise predictive sell-through':
            storewise_workspace(st,root,itemwise_photo_sources,card_thumbnail,multi,load_live); return
        if st.button('Refresh data now',key='refresh_data'): st.session_state.pop('_ideas_v67_cache',None); load_live.clear(); load_images.clear(); csv_file.clear()
        try:
            with st.spinner('Reading live PostgreSQL reporting data…'):
                raw,master,loaded=load_live()
        except ValueError as e: st.error(str(e)); st.stop()
        except Exception as e: st.error(f'Data load failed ({type(e).__name__}). Check .env, PostgreSQL connection, and Notebook 01 data quality.'); st.stop()
        st.caption(f'PostgreSQL read: {loaded}  |  Source rows: {len(raw):,}  |  Inventory snapshot date unconfirmed')
        dated=raw.sales_date.dropna()
        if dated.empty: st.error('No dated sales found.'); st.stop()
        mn,mx=dated.min().date(),dated.max().date()
        if page in ['Retail overview','Sell-through intelligence','Product explorer','Visual product catalogue']:
            with st.container(border=True):
                st.markdown('**Filter workspace**')
                family_choice=st.radio('Product family',['All','Bags','Shoes','Other / review'],horizontal=True,key='a_family')
                m=master if family_choice=='All' else master.loc[master.family.eq(family_choice)]
                m=resolve_workspace_gender(m,workspace_gender_mapping(root))
                c=st.columns(3)
                with c[0]: m=multi(m,'workspace_gender','Category / gender','a_')
                with c[1]: m=multi(m,'level_3','Sub-category / collection','a_')
                with c[2]: m=multi(m,'level_4','Product type / detailed category','a_')
                c=st.columns(3)
                with c[0]: m=multi(m,'store_name','Store','a_')
                with c[1]: m=multi(m,'invent_color','Colour','a_')
                with c[2]: m=multi(m,'invent_size','Size','a_')
                with st.expander('More filters: product, item, price'):
                    m=multi(m,'product_name','Product name','a_'); m=multi(m,'product_search_name','Design / search name','a_'); m=multi(m,'item_id','Item ID','a_')
                    price=m.retail_price.dropna()
                    if not price.empty and price.min()<price.max():
                        lo,hi=st.slider('Retail price (PKR)',float(price.min()),float(price.max()),(float(price.min()),float(price.max())),key='a_price_'+str(price.min())+'_'+str(price.max()))
                        if (lo,hi)!=(float(price.min()),float(price.max())): m=m[m.retail_price.between(lo,hi)]
                date_key='a_dates_'+str(mn)+'_'+str(mx)
                if st.button('Reset dates to full history',key='reset_'+date_key):
                    st.session_state[date_key]=(mn,mx)
                dates=st.date_input('Sales date range',value=(mn,mx),min_value=mn,max_value=mx,key=date_key)
                if len(dates)!=2: st.info('Select both start and end date.'); return
                start,end=dates
                st.caption('Bags/Shoes uses product names first, source category as fallback. Detailed categories retain original source labels, which may conflict. Date filters affect sales only, not inventory history.')
            if m.empty: st.info('No products match your filters.'); return
            d,tx=calculate(m,raw,start,end)
            if (start,end)!=(mn,mx): st.warning('Selected-period sales are paired with the imported stock snapshot, not stock as of the selected end date. This is not historical as-of sell-through.')
            if d.missing_stock.any() or d.negative_stock.any(): st.caption(f'Stock quality: {d.missing_stock.sum():,} missing keys · {d.negative_stock.sum():,} negative keys. KPIs use recorded stock only.')
            kpis(d)
            st.caption('Flush out = sold / (sold + physical on hand). Aggregate quantities first, never average ratios.')
            if page=='Visual product catalogue':
                st.subheader('Visual product catalogue')
                st.caption('Each card represents one item across the selected stores and variants. Gender uses the Item ID product master; conflicting records appear under Other / review. Product photographs come from your Shopify export.')
                try:
                    images,image_note=load_images()
                except Exception as e:
                    images=pd.DataFrame(columns=['item_id','image_url'])
                    image_note=f'Image mapping could not be read ({type(e).__name__}). Check raw.product_images.'
                if image_note: st.info(image_note)
                cat=catalogue_data(d,images)
                mapped=int(cat.has_image.sum())
                a,b,c=st.columns(3)
                a.metric('Items in selection',f'{len(cat):,}')
                b.metric('Items with photos',f'{mapped:,}')
                c.metric('Photo coverage',f'{mapped/len(cat):.1%}' if len(cat) else '—')
                with st.container(border=True):
                    st.markdown('**Category quantities & commercial performance**')
                    x,y=st.columns([1.5,1])
                    with x: chart(rank_chart(d,'level_4','sold',n=12),'gallery_category')
                    with y:
                        category=summary(d,['level_4']).sort_values('sold',ascending=False,na_position='last')
                        table(category[['level_4','sold','on_hand','receiving','sell_through']])
                c=st.columns([2.5,1.5,1.4,1])
                with c[0]: search=st.text_input('Search catalogue',placeholder='Item ID, design or product name',key='gallery_search')
                with c[1]: ordering=st.selectbox('Sort by',['Photos first · best sellers','Highest sold','Lowest sold','Highest flush out','Lowest flush out','Highest stock'],key='gallery_order')
                with c[2]: only_images=st.checkbox('Only items with photos',value=True,key='gallery_images_only')
                with c[3]: page_size=st.selectbox('Items per page',[8,12,24,36],index=1,key='gallery_page_size')
                if search.strip():
                    q=search.strip()
                    match=pd.Series(False,index=cat.index)
                    for field in ['item_id','product_name','product_search_name','level_4']:
                        match |= cat[field].astype('string').str.contains(q,case=False,regex=False,na=False)
                    cat=cat[match]
                if only_images: cat=cat[cat.has_image]
                spec={'Photos first · best sellers':(['has_image','sold','item_id'],[False,False,True]),'Highest sold':(['sold','item_id'],[False,True]),'Lowest sold':(['sold','item_id'],[True,True]),'Highest flush out':(['sell_through','item_id'],[False,True]),'Lowest flush out':(['sell_through','item_id'],[True,True]),'Highest stock':(['on_hand','item_id'],[False,True])}
                cols,asc=spec[ordering]
                cat=cat.sort_values(cols,ascending=asc,na_position='last')
                if cat.empty:
                    st.info('No items match. Turn off Only items with photos to show unmapped items.')
                    return
                pages=(len(cat)+page_size-1)//page_size
                # Keep navigation state separate from widget state. Reset when
                # the ordered catalogue selection or page size changes.
                page_key='gallery_current_page_v7'
                signature=(page_size,tuple(cat.item_id.astype(str)))
                if st.session_state.get('gallery_signature_v7') != signature:
                    st.session_state['gallery_signature_v7']=signature
                    st.session_state[page_key]=1
                page_num=max(1,min(pages,int(st.session_state.get(page_key,1))))
                st.session_state[page_key]=page_num
                start_idx=(page_num-1)*page_size
                shown=cat.iloc[start_idx:start_idx+page_size]
                price_labels=d.groupby('item_id',dropna=False).retail_price.agg(retail_price_label)
                for i in range(0,len(shown),4):
                    row=shown.iloc[i:i+4]
                    for col,(_,r) in zip(st.columns(4),row.iterrows()):
                        with col:
                            with st.container(border=True):
                                if r.has_image:
                                    # Browser loads the original supplied URL; no fabricated product photographs.
                                    st.image(r.image_url,width="stretch")
                                else:
                                    st.markdown('<div style="height:150px;background:#E9EEF7;border-radius:8px;display:grid;place-items:center;color:#687F73">Photo not mapped</div>',unsafe_allow_html=True)
                                st.text(str(r.product_name) or str(r.item_id))
                                st.caption(f'Item {r.item_id} · {r.family} · {r.workspace_gender}')
                                st.caption(str(r.product_search_name))
                                st.markdown('**'+price_labels.get(r.item_id,'Retail price: Not available')+'**')
                                c1,c2=st.columns(2)
                                c1.metric('Receiving',fmt(r.receiving)); c2.metric('Sold',fmt(r.sold))
                                c1,c2=st.columns(2)
                                c1.metric('On hand',fmt(r.on_hand)); c2.metric('Flush out',fmt(r.sell_through,'pct'))
                                if pd.notna(r.sell_through) and 0<=r.sell_through<=1:
                                    st.progress(float(r.sell_through))
                                if r.missing_stock or r.negative_stock or r.negative_sales:
                                    st.caption('Review stock/sales data before interpreting.')
                                with st.expander('Store, colour & size details'):
                                    item_detail=d[d.item_id.astype(str).eq(str(r.item_id))]
                                    table(summary(item_detail,['store_name','invent_color','invent_size'])[['store_name','invent_color','invent_size','sold','on_hand','receiving','sell_through']])
                # Navigation sits immediately after the last row of cards.
                def go_to_catalogue_page(target):
                    st.session_state[page_key]=max(1,min(pages,target))
                    website_request_top(st.session_state)

                st.markdown('---')
                _,prev,indicator,nxt,_=st.columns([3,1.5,2,1.5,3])
                with prev:
                    st.button('‹ Previous',key='gallery_prev_v7',disabled=page_num<=1,
                              on_click=go_to_catalogue_page,args=(page_num-1,),width="stretch")
                with indicator:
                    st.markdown(f'<div style="text-align:center;padding:8px 0;font-weight:600;color:#1C2D46;white-space:nowrap">Page {page_num} of {pages}</div>',unsafe_allow_html=True)
                with nxt:
                    st.button('Next ›',key='gallery_next_v7',disabled=page_num>=pages,
                              on_click=go_to_catalogue_page,args=(page_num+1,),width="stretch")
                st.markdown(f'<div style="text-align:center;color:#687F73;font-size:.82rem;margin:4px 0 18px">Showing {start_idx+1:,}–{start_idx+len(shown):,} of {len(cat):,} items</div>',unsafe_allow_html=True)
                st.caption('Blank values are not converted into zero.')
                with st.expander('Catalogue data & export'):
                    table(cat.drop(columns=['image_url','has_image']))
                    st.download_button('Download filtered catalogue',cat.to_csv(index=False),'ideas_visual_catalogue.csv','text/csv',key='gallery_export')
                return
            if page=='Sell-through intelligence':
                st.subheader('Commercial performance | Winners and risks')
                st.caption('Current recorded sales and imported stock snapshot. Power BI reconciliation deferred. These are business-rule screens, not model-generated risk predictions.')
                c=st.columns(3)
                with c[0]: low,high=st.slider('Risk / winning flush-out thresholds (%)',0,100,(30,70),key='risk_bounds')
                with c[1]: minimum=st.number_input('Minimum calculated receiving',min_value=1,value=10,step=1,key='risk_min')
                with c[2]: view=st.radio('Design status grain',['Store × design','Design across stores'],key='status_grain')
                if low>=high: st.warning('Select different thresholds: risk below winning.'); return
                d=price_bands(d)
                keys=FKEY if view=='Store × design' else ['level_4','product_search_name']
                perf=classify(summary(d,keys),low/100,high/100,minimum)
                counts=perf.performance.value_counts()
                for col,label in zip(st.columns(4),['Winning','Average','At risk','No recorded sales / stock remains']): col.metric(label,int(counts.get(label,0)))
                st.caption(f"Low volume: {counts.get('Low volume',0):,} · Review data: {counts.get('Review data',0):,} · Other no recorded sales: {counts.get('No recorded sales',0):,}. Classification counts use the selected grain; all source categories can be filtered above.")
                st.markdown('### Best and lowest performers')
                c=st.columns([2,2,1])
                with c[0]: dim=st.selectbox('Breakdown',list(DIMENSIONS),key='rank_dim_v3')
                with c[1]: metric_label=st.selectbox('Rank by',['Net units sold','Sales value','Flush out','On hand'],key='rank_metric_v3')
                with c[2]: n=st.selectbox('Number of rows',[5,10,15,20,30],index=1,key='rank_n_v3')
                metric={'Net units sold':'sold','Sales value':'sales_value','Flush out':'sell_through','On hand':'on_hand'}[metric_label]
                dims=DIMENSIONS[dim]
                ranks=classify(summary(d,dims),low/100,high/100,minimum)
                ranks['label']=ranks[dims].astype('string').fillna('(Missing)').agg(' | '.join,axis=1)
                # For a fair flush-out leaderboard, let users include small denominators explicitly.
                if metric=='sell_through':
                    include_low=st.checkbox('Include low-volume entries in flush-out rankings',value=False,key='rank_low_v3')
                    if not include_low: ranks=ranks[~ranks.performance.eq('Low volume')]
                    st.caption('Invalid/missing-stock ratios and blank ratios excluded. Low-volume rows excluded by default. Equal metrics are ordered by label.')
                a,b=st.columns(2)
                with a:
                    st.markdown('**Highest performers**'); chart(comparison_chart(rank_data(ranks,metric,n),metric),'top_v3')
                with b:
                    st.markdown('**Lowest performers**'); chart(comparison_chart(rank_data(ranks,metric,n,True),metric),'bottom_v3')
                with st.expander('Full breakdown and metrics',expanded=False):
                    table(ranks.sort_values(metric,ascending=False,na_position='last'))
                    st.download_button('Download breakdown',ranks.to_csv(index=False),'ideas_performance_breakdown.csv','text/csv',key='export_breakdown_v3')
                st.markdown('### Design performance register')
                st.caption('At risk = low actual flush out with stock remaining, sufficient receiving and no flagged data issue. No recorded sales with stock is tracked separately; review before deciding action.')
                options=['Winning','Average','At risk','No recorded sales / stock remains','No recorded sales','Low volume','Review data']
                chosen=st.multiselect('Filter performance status',options,key='status_filter_v3',placeholder='All statuses')
                reg=perf[perf.performance.isin(chosen)] if chosen else perf
                reg=reg.sort_values(['on_hand','sell_through'],ascending=[False,True],na_position='last')
                table(reg)
                st.download_button('Download filtered design register',reg.to_csv(index=False),'ideas_design_performance.csv','text/csv',key='export_perf_v3')
                return
            clicked_item=None
            if page=='Retail overview':
                left,right=st.columns([2,1]);
                with left:
                    with st.container(border=True): st.subheader('Sales & quantity by month'); chart(monthly(tx,start,end),'month')
                with right:
                    with st.container(border=True): st.subheader('Category sales'); chart(rank_chart(d,'family','sold'),'family')
                metric=st.radio('Chart measure',['Net units sold','Sales value','Flush out','On hand'],horizontal=True,key='measure')
                measure={'Net units sold':'sold','Sales value':'sales_value','Flush out':'sell_through','On hand':'on_hand'}[metric]
                for pairs in [[('invent_size','Size performance'),('workspace_gender','Category / gender')],[('level_3','Sub-category / collection'),('level_4','Detailed product types')],[('product_name','Top product names'),('item_id','Top item IDs'),('invent_color','Colour performance')],[('store_name','Store performance'),('product_search_name','Design performance')]]:
                    for col,(dim,title) in zip(st.columns(len(pairs)),pairs):
                        with col:
                            with st.container(border=True):
                                st.subheader(title)
                                fig=rank_chart(d,dim,measure)
                                if dim=='item_id':
                                    event=st.plotly_chart(fig,width="stretch",theme=None,key='rank_item_id_select',on_select='rerun',selection_mode='points',config={'displaylogo':False})
                                    points=event.selection.points
                                    if points: clicked_item=str(points[-1].get('y',''))
                                    st.caption('Click an item bar to open its product card below.')
                                else: chart(fig,'rank_'+dim)
            st.subheader('Product drill-down')
            item_summary=summary(d,['item_id','product_name']).sort_values('sold',ascending=False)
            options=item_summary.item_id.dropna().astype(str).unique().tolist()
            if options:
                labels=item_summary.drop_duplicates('item_id').set_index('item_id').product_name.to_dict()
                item_key='item_'+page
                previous_click=st.session_state.get('previous_item_chart_click')
                if clicked_item and clicked_item in options and clicked_item!=previous_click: st.session_state[item_key]=clicked_item
                if page=='Retail overview': st.session_state['previous_item_chart_click']=clicked_item
                if st.session_state.get(item_key) not in options: st.session_state[item_key]=options[0]
                chosen=st.selectbox('Select an item to view its flush-out card',options,format_func=lambda x:f'{x} — {labels.get(x, "")}',key=item_key)
                p=d[d.item_id.astype(str).eq(chosen)]
                with st.container(border=True):
                    a,b=st.columns([1,4])
                    with a: product_image(chosen)
                    with b:
                        st.markdown(f'**{labels.get(chosen,chosen)}**'); st.caption(f'Item {chosen} · selected stores and variants')
                        st.markdown('**'+retail_price_label(p.retail_price)+'**'); kpis(p,True)
                    table(summary(p,['location_id','store_name','invent_color','invent_size']))
                    st.markdown('**Selected item — monthly sales**')
                    chart(monthly(tx.loc[tx.item_id.astype(str).eq(chosen)],start,end),'item_month_'+page)
            st.subheader('Item performance register'); table(item_summary)
            st.download_button('Export filtered product register',item_summary.to_csv(index=False),'ideas_product_performance.csv','text/csv')
        elif page=='Forecast & projection':
            st.info('Unapproved pilot results only — store + detailed category + design. Not item, colour or size level. Forecasts are saved notebook outputs, not live inference.')
            f=get_file('forecast_daily_store_design.csv',FKEY+['timestamp','p50','p10','p90','baseline_28day','selected_model','selected_daily_net_sales'])
            p=get_file('sell_through_projection_store_design_14d.csv',FKEY+['sold','on_hand','receiving','sell_through','forecast_net_units_14d','scenario_additional_units','projected_on_hand','projected_sell_through','projection_status'])
            if f is None or p is None: return
            p=forecast_families(p,master)
            c=st.columns(4)
            for col,(dim,label) in zip(c,[('family','Family'),('store_name','Store'),('level_4','Product type'),('product_search_name','Design')]):
                with col: p=multi(p,dim,label,'f_')
            if p.empty: st.info('No forecasted combinations match.'); return
            f=f.merge(p[FKEY].drop_duplicates(),on=FKEY,how='inner'); f['timestamp']=pd.to_datetime(f.timestamp)
            full_keys=master[FKEY].drop_duplicates(); covered=len(full_keys.merge(p[FKEY].drop_duplicates(),on=FKEY))
            live_detail,_=calculate(master,raw,mn,mx)
            live=summary(live_detail,FKEY)[FKEY+['sold','on_hand']]
            freshness=p[FKEY+['sold','on_hand']].merge(live,on=FKEY,how='left',suffixes=('_saved','_live'),indicator=True)
            changed=(freshness._merge.ne('both') | ~np.isclose(freshness.sold_saved,freshness.sold_live,equal_nan=True) | ~np.isclose(freshness.on_hand_saved,freshness.on_hand_live,equal_nan=True))
            if changed.any(): st.warning(f'{int(changed.sum())} selected forecast combinations differ from the current database. Saved projections may be stale; rerun both notebooks.')
            st.caption(f'Selected forecast coverage: {covered:,} / {len(full_keys):,} live store-design combinations. Forecast file updated {datetime.fromtimestamp((report/"forecast_daily_store_design.csv").stat().st_mtime):%d %b %Y %H:%M}.')
            if len(f):
                if f.timestamp.min().normalize()!=pd.Timestamp(mx)+pd.Timedelta(days=1): st.warning('Forecast cutoff does not match latest sales date. Rerun notebooks before using projections.')
                st.caption(f'Forecast: {f.timestamp.min().date()} to {f.timestamp.max().date()} · Selected model: {", ".join(sorted(f.selected_model.dropna().astype(str).unique()))}')
                t=f.groupby('timestamp')[['p50','baseline_28day','selected_daily_net_sales']].sum(min_count=1).reset_index()
                fig=go.Figure();
                for k,label,color,dash in [('p50','Chronos-2 median',GREEN,'solid'),('baseline_28day','28-day baseline',GREY,'dot'),('selected_daily_net_sales','Validation-selected',GOLD,'dash')]: fig.add_scatter(x=t.timestamp,y=t[k],name=label,line=dict(color=color,dash=dash))
                chart(style(fig,350),'forecast_trend')
            st.subheader('14-day projected flush out')
            v=p[p.projected_sell_through.notna()]; denom=v.receiving.sum(min_count=1); sold=v.sold.sum(min_count=1); extra=v.scenario_additional_units.sum(min_count=1)
            for col,(label,x,k) in zip(st.columns(4),[('Current flush out',sold/denom if pd.notna(denom) and denom>0 else np.nan,'pct'),('Additional sales',extra,'num'),('Projected stock',v.projected_on_hand.sum(min_count=1),'num'),('Projected flush out',(sold+extra)/denom if pd.notna(denom) and denom>0 else np.nan,'pct')]): col.metric(label,fmt(x,k))
            st.caption(f'{len(v)} of {len(p)} selected combinations have valid scenarios. Assumes no new receipts/transfers; sales capped at stock. Projections remain unapproved.')
            thresh=st.slider('Demo risk threshold (%)',0,100,40)/100
            p['risk_flag']=np.select([p.projected_sell_through.isna(),p.projected_sell_through.lt(thresh)],['Review data','Below demo threshold'],default='At / above threshold')
            st.caption('Risk threshold is illustrative, not a business-approved target.'); table(p)
            st.download_button('Export projections',p.to_csv(index=False),'ideas_forecast_projections.csv','text/csv')
        elif page=='Model evaluation':
            metrics=get_file('forecast_metrics_store_design.csv',['split','model','MAE','WAPE_pct','bias_units'])
            b=get_file('forecast_backtest_store_design.csv',FKEY+['timestamp','target','p50','baseline_28day'])
            if metrics is None or b is None: return
            st.subheader('Forecast accuracy · Original validation & test'); st.caption('Lower WAPE and MAE are better. WAPE is already expressed in percentage points. Metrics cover the entire pilot.')
            table(metrics)
            a,c=st.columns(2)
            with a: chart(style(px.bar(metrics,x='split',y='WAPE_pct',color='model',barmode='group',labels={'WAPE_pct':'WAPE (%)'})),'wape')
            with c: chart(style(px.bar(metrics,x='split',y='MAE',color='model',barmode='group')),'mae')
            comparison_path=report/'forecast_model_comparison_v2.csv'
            if comparison_path.is_file():
                comparisons=csv_file(str(comparison_path),comparison_path.stat().st_mtime)
                if {'split','model','WAPE_14day','MAE_14day','actual_units','predicted_units'}<=set(comparisons):
                    st.subheader('14-day model experiments')
                    st.warning('Experimental only. The same validation and test periods were reused for model comparisons; no model has been approved.')
                    table(comparisons)
                    chart(style(px.bar(comparisons,x='model',y='WAPE_14day',color='split',barmode='group',labels={'WAPE_14day':'14-day WAPE (%)'}),420),'experiment_wape_v3')
            b['timestamp']=pd.to_datetime(b.timestamp)
            st.subheader('Test predictions vs. actuals')
            c=st.columns(2)
            with c[0]: b=multi(b,'store_name','Store','e_')
            with c[1]: b=multi(b,'product_search_name','Design','e_')
            t=b.groupby('timestamp')[['target','p50','baseline_28day']].sum(min_count=1).reset_index()
            chart(style(px.line(t,x='timestamp',y=['target','p50','baseline_28day'],labels={'value':'Net units','variable':'Series'}),350),'test_trend'); table(b)
        else:
            st.subheader('Source verification')
            ideas_table88(st,pd.DataFrame({'Check':['Raw rows','Dated rows','Undated rows','Inventory keys','Missing physical stock keys','Negative stock keys','Missing available stock keys','Net sales units','Physical stock units','Available stock units'],'Value':[len(raw),raw.sales_date.notna().sum(),raw.sales_date.isna().sum(),len(master),master.on_hand.isna().sum(),master.on_hand.lt(0).sum(),master.available_onhand.isna().sum(),raw.qty.sum(),master.on_hand.sum(),master.available_onhand.sum()]}),hide_index=True)
            st.caption('Snapshot and receipt dates, DAX daily on-hand definition, and completeness of daily sales are not yet confirmed.')
            table(master[master.on_hand.isna()|master.on_hand.lt(0)])
            st.subheader('Product family classification review')
            review=master[['item_id','product_name','product_search_name','level_4','family']].drop_duplicates().copy()
            review['source_family']=family(review.level_4)
            review=review[review.source_family.ne(review.family)]
            st.caption(f'{review.item_id.nunique():,} items have a derived family different from the original category. Source labels and forecast keys remain unchanged; confirm these mappings with merchandising.')
            table(review)

    # Native page routes (browser URLs, active sidebar navigation and built-in collapse).
    # Capture the key per callable to avoid late-bound closures.
    def route(key):
        def render_inner():
            website_page_change(st.session_state,key)
            website_header(st,root,key)
            if key == "Demand forecast":
                req=st.session_state.pop('_dec62_demand_request',None)
                if req:
                    family,by_design,term=req
                    if by_design and term.startswith('Item '):
                        by_design=False;term=term[5:]
                    for k in list(st.session_state):
                        if k.startswith(('dp44_','dp50_design_','dp54_open','dp58_store_')):st.session_state.pop(k,None)
                    st.session_state.update({'dp43_family':family,'dp49_view':'Design-wise' if by_design else 'Item-wise','dp43_store':'All','dp43_search':term,'dp43_gender':'All','dp43_only':False,'dp43_breakdown':False,'dp43_horizon_dec15':16})
                    if by_design and not term.startswith('Item '):
                        st.session_state['dp50_design_'+family+'_product_search_name']=[term]
                website_apply_scroll(st)
                _build_demand_workspace_v46()(st,root,key,resolved_family,load_gender_catalogue,itemwise_gender,itemwise_photo_catalogue)
            elif key=='Store ASP':
                website_apply_scroll(st)
                asp86_page(st,root,load_live)
            elif key in ("Campaign intelligence","Year-End intelligence"):
                website_apply_scroll(st)
                campaign73_workspace(st,root,itemwise_photo_sources,card_thumbnail,year_end_only=(key=="Year-End intelligence"))
            else:
                actual_page=key in ('Retail overview','Visual product catalogue','Sell-through intelligence','Product explorer','Forecast & projection','Model evaluation','Source verification')
                if actual_page and auto:
                    st.fragment(run_every='30s')(lambda:dashboard(key))()
                else:
                    dashboard(key)
            website_footer(st)
        def render():
            import time
            started=time.perf_counter()
            try: render_inner()
            finally: print(f'[IDEAS V67] {key} server render: {time.perf_counter()-started:.2f}s',flush=True)
        return render
    pages=[]
    for key,title,slug,icon,_,_ in WEBSITE_PAGES:
        pages.append(st.Page(route(key),title=title,icon=icon,url_path=slug,default=(key=='Retail overview')))
    global _DEC62_DEMAND_PAGE
    _DEC62_DEMAND_PAGE=pages[6]
    current=st.navigation({'Workspace':pages[:2]+[pages[-1]],'Predictions':pages[2:5],'Planning':pages[5:6],'Demand planning':pages[6:7],'Campaign planning':pages[7:-1]},position='sidebar')
    if st.sidebar.button('Reload cached data',key='v64_reload_cache'):
        st.session_state.pop('_ideas_v67_cache',None)
        load_live.clear();load_images.clear();csv_file.clear();card_thumbnail.clear()
        st.rerun()
    st.sidebar.caption('IDEAS · Outcomes 01 & 02 · Read-only workspace')
    current.run()

if __name__=='__main__': main()
