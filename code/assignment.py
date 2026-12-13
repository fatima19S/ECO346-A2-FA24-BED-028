"""ECO346 Assignment 2, Section B | FA24-BED-028.
Run from any directory: python code/assignment.py
Data are read directly from the instructor's GitHub URLs.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from statsmodels.tsa.filters.hp_filter import hpfilter

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'figures'
FIG.mkdir(exist_ok=True)
URL = 'https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/'
CODES = ['AGO', 'CAN', 'DZA', 'OMN', 'NZL', 'PAK']
FOCUS = 'AGO'
BASE = 1950
NAMES = dict(zip(CODES, ['Angola', 'Canada', 'Algeria', 'Oman', 'New Zealand', 'Pakistan']))
COLORS = dict(zip(CODES, ['#B34C27', '#2465A5', '#167B70', '#8655A6', '#A0780B', '#364151']))
VARS = ['gdppc_ppp', 'life_exp', 'u5mr', 'ter_gross', 'internet', 'lfp_female', 'fertility', 'urban']
SIX = VARS[:6]
LABELS = dict(zip(VARS, ['GDP per capita', 'Life expectancy', 'Under-5 mortality', 'Tertiary enrollment', 'Internet use', 'Women’s LFP', 'Fertility', 'Urban population']))
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False, 'axes.titleweight':'bold', 'svg.fonttype':'none', 'axes.labelcolor':'#333333', 'xtick.color':'#333333', 'ytick.color':'#333333'})

def save(fig, name):
    fig.savefig(FIG / (name + '.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)

def spread_labels(values, gap):
    """Separate label positions without changing actual data coordinates."""
    ordered = sorted(values, key=values.get)
    out = {}
    for i,k in enumerate(ordered):
        out[k] = max(values[k], out[ordered[i-1]] + gap) if i else values[k]
    shift = np.mean([out[k]-values[k] for k in ordered])
    return {k:out[k]-shift for k in ordered}

def load():
    wdi = pd.read_csv(URL + 'wdi_multi.csv')
    countries = pd.read_csv(URL + 'countries.csv')
    mpd = pd.read_csv(URL + 'mpd2023.csv')
    # groupby.last takes the most recent NON-MISSING value independently for each indicator.
    recent = wdi.loc[wdi.year.between(2019, 2024)].sort_values('year')
    cross = recent.groupby('iso3')[VARS].last().dropna()
    # Metadata match by country code, not country spelling.
    cross = cross.join(countries.drop_duplicates('iso3').set_index('iso3')[['country']], how='left')
    assert len(cross) == 137, f'Expected 137 WDI countries, got {len(cross)}'
    p = mpd.loc[mpd.year.between(1950,2022) & ~mpd.countrycode.isin(['RUS','SUN','CSK','YUG'])]
    panel = p.pivot(index='year', columns='countrycode', values='gdppc').reindex(range(1950,2023)).dropna(axis=1)
    assert panel.shape == (73,141), f'Expected 73 years x 141 countries, got {panel.shape}'
    assert set(CODES).issubset(cross.index) and set(CODES).issubset(panel.columns)
    assert (panel > 0).all().all() and (cross.gdppc_ppp > 0).all()
    return cross, panel

def solve(cross, panel):
    # Q1: fixed goalposts, not observed sample minima and maxima.
    scores = pd.DataFrame(index=cross.index)
    scores['gdppc_ppp'] = (np.log(cross.gdppc_ppp)-np.log(100))/(np.log(75000)-np.log(100))
    scores['life_exp'] = (cross.life_exp-20)/65
    scores['u5mr'] = (200-cross.u5mr)/200
    for v in ['ter_gross','internet','lfp_female']:
        scores[v] = cross[v]/100
    scores = scores.clip(0,1)
    indices = pd.DataFrame({'I1':scores[SIX[:5]].mean(axis=1),
                            'I2':scores[SIX[:5]].prod(axis=1)**(1/5),
                            'I3':scores[SIX].mean(axis=1)})
    # Competition ranking: tied scores receive the same best rank.
    ranks = indices.rank(ascending=False, method='min').astype(int)
    selected = ranks.loc[CODES]
    fig, ax = plt.subplots(figsize=(9,6.5))
    for c in CODES:
        ax.plot(range(3), selected.loc[c], 'o-', lw=2.3, color=COLORS[c], zorder=3)
    positions = spread_labels(selected.I3.to_dict(), 5)
    for c in CODES:
        ax.annotate(NAMES[c], (2,selected.loc[c,'I3']), (2.18,positions[c]), color=COLORS[c], va='center', arrowprops={'arrowstyle':'-', 'color':COLORS[c], 'lw':.8})
    ax.set(xlim=(-.15,3.02), ylim=(140,-4), xticks=range(3), xticklabels=['I1\nArithmetic, 5','I2\nGeometric, 5','I3\nArithmetic, 6'], ylabel='World rank (1 = highest)', title='Figure 1. Development ranks under three index designs')
    ax.grid(axis='y',alpha=.22); save(fig,'figure_1')
    formula = (selected.I2-selected.I1).abs().mean()
    indicators = (selected.I3-selected.I1).abs().mean()

    # Q2: raw indicator correlations, including log GDP, NOT reversed mortality scores.
    x = cross[VARS].copy(); x['gdppc_ppp'] = np.log(x.gdppc_ppp)
    corr = x.corr(method='spearman')
    # Mean absolute correlation to the other seven, excluding the self-correlation.
    strength = (corr.abs().sum(axis=1)-1)/(len(VARS)-1)
    least = strength.idxmin()
    # Cluster on signed correlation: positively associated indicators sit together.
    distance = (1-corr.to_numpy()).clip(0,2); np.fill_diagonal(distance,0)
    order = corr.index[leaves_list(linkage(squareform(distance, checks=False),method='average'))]
    h = corr.loc[order,order]
    fig, ax = plt.subplots(figsize=(10,8))
    im = ax.imshow(h, cmap='RdBu_r', vmin=-1,vmax=1)
    ax.set_xticks(range(8),[LABELS[v] for v in order],rotation=45,ha='right')
    ax.set_yticks(range(8),[LABELS[v] for v in order])
    for i in range(8):
        for j in range(8):
            v=h.iloc[i,j]; ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>.65 else '#222222')
    fig.colorbar(im,ax=ax,shrink=.75,label='Spearman correlation')
    ax.set_title('Figure 2a. Indicator associations across 137 countries',pad=15); save(fig,'figure_2a')
    fig, axes = plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True,layout='constrained')
    short=['GDP','Life exp.','Child survival','Tertiary','Internet','Women’s LFP']
    for c,ax in zip(CODES,axes.flat):
        ax.barh(range(6),scores.loc[c,SIX],color=COLORS[c],alpha=.9)
        ax.set_yticks(range(6),short); ax.set_ylim(5.5,-.5); ax.set_xlim(0,1.08)
        ax.set_title(NAMES[c]); ax.grid(axis='x',alpha=.18); ax.set_axisbelow(True)
        for i,v in enumerate(scores.loc[c,SIX]): ax.text(v+.015,i,f'{v:.2f}',va='center',fontsize=8)
    fig.supxlabel('Goalpost score (0–1; higher = better)'); fig.suptitle('Figure 2b. Six development profiles',fontweight='bold'); save(fig,'figure_2b')

    # Q3: the same Angola series shown in four ways.
    y = panel[FOCUS]; logy=np.log(y); ma=logy.rolling(5,center=True,min_periods=5).mean()
    cycle, hp = hpfilter(logy,lamb=100)
    indexed = 100*y/y.loc[BASE]
    growth = 100*(logy.loc[2022]-logy.loc[1950])/72
    fig, axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    ax=axes[0,0]; ax.plot(y,color=COLORS[FOCUS]); ax.set(title='(a) GDP per capita — linear scale',ylabel='GDP per capita'); ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:,.0f}'))
    ax=axes[0,1]; ax.plot(y,color=COLORS[FOCUS]); ax.set_yscale('log'); ax.set(title='(b) GDP per capita — log scale',ylabel='GDP per capita (log axis)'); ax.set_yticks([1000,2000,4000,8000],['1,000','2,000','4,000','8,000'])
    ax=axes[1,0]; ax.plot(indexed,color=COLORS[FOCUS]); ax.axhline(100,color='gray',ls='--',lw=1); ax.set(title=f'(c) GDP per capita index ({BASE} = 100)',ylabel='Index')
    ax=axes[1,1]; ax.plot(logy,color='#888888',lw=1.3,label='Log GDP per capita'); ax.plot(ma,color='#167B70',lw=2,label='Centered 5-year MA'); ax.plot(hp,color=COLORS[FOCUS],lw=2,label='HP trend (λ = 100)'); ax.set(title='(d) Log GDP per capita and smooth trends',ylabel='Natural log GDP per capita'); ax.legend(frameon=False,fontsize=8)
    for ax in axes.flat: ax.set(xlabel='Year',xlim=(1950,2022)); ax.grid(alpha=.18)
    fig.suptitle('Figure 3. Angola’s growth, 1950–2022',fontweight='bold'); save(fig,'figure_3')

    # Q4a: all 141 trajectories; six countries emphasized.
    fig, ax=plt.subplots(figsize=(11,7))
    ax.plot(panel.index,panel.to_numpy(),color='#B9B9B9',lw=.55,alpha=.55)
    for c in CODES: ax.plot(panel.index,panel[c],color=COLORS[c],lw=2.2,zorder=4)
    pos=spread_labels(np.log(panel.loc[2022,CODES]).to_dict(),.15)
    for c in CODES: ax.annotate(NAMES[c],(2022,panel.loc[2022,c]),(2025,np.exp(pos[c])),color=COLORS[c],va='center',arrowprops={'arrowstyle':'-','color':COLORS[c],'lw':.7})
    ax.set_yscale('log'); ax.set(xlim=(1950,2038),xlabel='Year',ylabel='GDP per capita (log axis)',title='Figure 4a. Six countries among 141 world trajectories'); ax.grid(axis='y',alpha=.18); save(fig,'figure_4a')
    # Q4b: first threshold crossing; normalize by the actual doubling-year value.
    doubles={}; event={}
    fig,ax=plt.subplots(figsize=(10,6))
    for c in CODES:
        s=panel[c]; hits=s[s>=2*s.loc[1950]]
        if hits.empty:
            doubles[c]=None; continue
        d=int(hits.index[0]); doubles[c]=d
        z=100*s/s.loc[d]; z.index=z.index-d; z=z.loc[-10:25]; event[c]=z
        ax.plot(z,color=COLORS[c],lw=2,label=f'{NAMES[c]} ({d})')
    ax.axvline(0,color='gray',ls='--',lw=1); ax.axhline(100,color='gray',ls=':',lw=1)
    ax.set(xlim=(-10,25),xlabel='Years relative to first doubling (t = 0)',ylabel='GDP per capita index (t = 0: 100)',title='Figure 4b. Growth before and after first doubling'); ax.legend(frameon=False,ncol=2); ax.grid(alpha=.18); save(fig,'figure_4b')
    # Q4c: sample standard deviations, as in R sd() and pandas std().
    group_sd=np.log(panel[CODES]).std(axis=1,ddof=1)
    world_sd=np.log(panel).std(axis=1,ddof=1)
    fig,ax=plt.subplots(figsize=(10,5.5))
    ax.plot(group_sd,color='#B34C27',lw=2.4,label='Assigned six countries'); ax.plot(world_sd,color='#364151',lw=2.1,label='All 141 countries')
    ax.set(xlim=(1950,2022),xlabel='Year',ylabel='SD of log GDP per capita',title='Figure 4c. Sigma convergence, 1950–2022'); ax.legend(frameon=False); ax.grid(alpha=.18); save(fig,'figure_4c')

    # Generate the actual numerical answers and interpretation notes for the README.
    def direction(a,b): return 'converged' if b<a else ('diverged' if b>a else 'showed no net change')
    best='Changing the formula (I1 to I2) produced the larger average absolute rank movement' if formula>indicators else 'Adding women’s participation (I1 to I3) produced the larger average absolute rank movement' if indicators>formula else 'Both changes produced the same average absolute rank movement'
    # Angola and Algeria are useful contrasting female participation profiles.
    a=scores.loc['AGO']; d=scores.loc['DZA']
    rankrows='\n'.join(f'| {NAMES[c]} | {selected.loc[c,"I1"]} | {selected.loc[c,"I2"]} | {selected.loc[c,"I3"]} |' for c in CODES)
    doublerows='\n'.join(f'| {NAMES[c]} | {doubles[c]} |' for c in CODES)
    corr_gdp= corr.loc['gdppc_ppp','life_exp']; corr_net=corr.loc['gdppc_ppp','internet']; corr_lfp=corr.loc['gdppc_ppp','lfp_female']
    end_event='; '.join(f'{NAMES[c]}: {z.iloc[-1]:.1f} at t={z.index[-1]:+d}' for c,z in event.items())
    readme=f'''# ECO346 Assignment 2 — FA24-BED-028 (Section B)

Focus country: **Angola**. Comparison countries: Canada, Algeria, Oman, New Zealand and Pakistan.

Data: instructor’s DVTE repository. WDI complete cross-section: {len(cross)} countries. Maddison balanced panel: {panel.shape[1]} countries, {panel.shape[0]} years.

## Q1 — Ranking the world three ways

![Figure 1](figures/figure_1.svg)

| Country | I1 rank | I2 rank | I3 rank |
|---|---:|---:|---:|
{rankrows}

**Angola’s world ranks:** I1 = {selected.loc[FOCUS,'I1']}; I2 = {selected.loc[FOCUS,'I2']}; I3 = {selected.loc[FOCUS,'I3']}.

### Interpretation draft (review and rewrite in your own words)

{best}. The average changes for the six countries were {formula:.2f} places for I1 to I2 and {indicators:.2f} places for I1 to I3. Income is positively associated with life expectancy (Spearman rho = {corr_gdp:.2f}) and internet use ({corr_net:.2f}), so several components tend to move together. The geometric mean penalizes uneven achievement because a very low score cannot be offset as easily by a high score elsewhere. Women’s participation has a correlation of {corr_lfp:.2f} with income, so including it can capture a different dimension of development. Angola moves from rank {selected.loc[FOCUS,'I1']} to {selected.loc[FOCUS,'I2']} and {selected.loc[FOCUS,'I3']}. A single league table should not be treated as a definitive measure of overall development; the chosen indicators and aggregation rule matter.

## Q2 — Relationships and profiles

![Figure 2a](figures/figure_2a.svg)

![Figure 2b](figures/figure_2b.svg)

**Least correlated indicator:** {LABELS[least]} (`{least}`); mean absolute Spearman correlation with the other seven = {strength.loc[least]:.3f}.

### Interpretation draft (review and rewrite in your own words)

{LABELS[least]} has the lowest average absolute correlation with the other seven indicators. This suggests that it captures a relatively distinct dimension; adding it to a composite index may alter rankings rather than simply reinforcing existing patterns. Angola and Algeria illustrate why development profiles should be examined separately. Angola’s female participation score is {a.lfp_female:.2f}, compared with its tertiary enrollment score of {a.ter_gross:.2f} and internet score of {a.internet:.2f}. Algeria’s female participation score is {d.lfp_female:.2f}, compared with its income score of {d.gdppc_ppp:.2f} and internet score of {d.internet:.2f}. These uneven profiles show why better outcomes in one dimension do not guarantee better outcomes in another. I used small multiples because they make each country’s strengths and weaknesses clear on identical scales. Their limitation is that comparing one indicator across separate panels requires more visual effort than overlaid lines.

## Q3 — Angola’s growth in four views

![Figure 3](figures/figure_3.svg)

**Base year:** {BASE}. **Average annual log growth:** {growth:.2f}%.

GDP per capita: {y.loc[1950]:,.2f} in 1950; {y.loc[2022]:,.2f} in 2022.

### Interpretation draft (review and rewrite in your own words)

The logarithmic axis is more informative about Angola’s growth because equal vertical distances represent equal proportional changes rather than equal changes in dollars. The linear graph highlights the large increase in GDP per capita during the 2000s, but the log graph also makes earlier growth and decline easier to compare. I chose {BASE} as the base year because it is the beginning of the observed series. The index reaches {indexed.loc[2022]:.1f} in 2022, relative to 100 in the base year. Choosing a different base would rescale the index without changing the timing of turning points or percentage growth between years. During 2018–2022, actual GDP per capita decreased from {y.loc[2018]:,.0f} to {y.loc[2022]:,.0f}. The centered moving average smooths nearby observations but ends in 2020 because 2021 and 2022 lack two future observations. The HP trend is above the moving average in 2018–2020 and continues declining through 2022. It uses the full series and a smoothness penalty, but its endpoint estimates are sensitive to missing future data.

## Q4 — Trajectories and convergence

![Figure 4a](figures/figure_4a.svg)

![Figure 4b](figures/figure_4b.svg)

![Figure 4c](figures/figure_4c.svg)

**Angola’s doubling year:** {doubles[FOCUS]}. **Six-country sample SD of log GDP per capita:** 1950 = {group_sd.loc[1950]:.2f}; 2022 = {group_sd.loc[2022]:.2f}.

| Country | First doubling year |
|---|---:|
{doublerows}

### Interpretation draft (review and rewrite in your own words)

The six selected countries {direction(group_sd.loc[1950],group_sd.loc[2022])} between 1950 and 2022, as their standard deviation of log GDP per capita changed from {group_sd.loc[1950]:.2f} to {group_sd.loc[2022]:.2f}. Over the same period, the 141-country sample {direction(world_sd.loc[1950],world_sd.loc[2022])}, with dispersion moving from {world_sd.loc[1950]:.2f} to {world_sd.loc[2022]:.2f}. These are measures of relative income dispersion rather than absolute dollar gaps. Figure 4a compares countries in calendar time, while Figure 4b aligns their first doubling years at zero. This reveals how quickly each economy grew or slowed after reaching a comparable milestone, even if the milestone occurred in different historical periods. Angola first doubled its 1950 income in {doubles[FOCUS]}. At t = {event[FOCUS].index[-1]:+d}, Angola’s index was {event[FOCUS].iloc[-1]:.1f}. Comparing the countries at the same event time helps distinguish differences in post-doubling growth. The six-country group is small and not a random or representative world sample, so its convergence pattern cannot be generalized to the entire world.

## Reproduction

Run `python code/assignment.py` after installing pandas, numpy, matplotlib, scipy and statsmodels. The script reads all three CSVs directly from the course repository. Rank ties use competition ranks. Least correlation is measured by mean absolute Spearman correlation excluding the diagonal. Standard deviations use the sample convention (n−1). Figures are SVG.
'''
    (ROOT/'README.md').write_text(readme,encoding='utf-8')
    print('WDI countries:',len(cross),'| Panel:',panel.shape)
    print('\nWorld ranks:\n',selected.to_string())
    print('\nMean absolute rank shifts:',formula,indicators)
    print('\nMean absolute correlations:\n',strength.sort_values().to_string())
    print('\nGoalpost scores:\n',scores.loc[CODES].round(3).to_string())
    print('\nAngola growth:',round(growth,2),'Base:',BASE)
    print('\nAngola recent trend comparison:\n',pd.DataFrame({'log GDP':logy,'MA':ma,'HP':hp}).loc[2018:2022].round(4).to_string())
    print('\nDoubling years:',doubles,'\nEvent endpoints:',end_event)
    print('\nGroup SD 1950/2022:',group_sd.loc[[1950,2022]].round(2).to_dict())
    print('World SD 1950/2022:',world_sd.loc[[1950,2022]].round(2).to_dict())
    print('Population SD alternatives:',np.log(panel[CODES]).std(axis=1,ddof=0).loc[[1950,2022]].round(2).to_dict())
    print('\nSaved seven SVGs and README.md in',ROOT)

if __name__=='__main__':
    solve(*load())

