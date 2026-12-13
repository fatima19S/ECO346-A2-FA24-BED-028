# ECO346 Assignment 2 — FA24-BED-028 (Section B)

Focus country: **Angola**. Comparison countries: Canada, Algeria, Oman, New Zealand and Pakistan.

Data: instructor’s DVTE repository. WDI complete cross-section: 137 countries. Maddison balanced panel: 141 countries, 73 years.

## Q1 — Ranking the world three ways

![Figure 1](figures/figure_1.svg)

| Country | I1 rank | I2 rank | I3 rank |
|---|---:|---:|---:|
| Angola | 121 | 122 | 115 |
| Canada | 23 | 24 | 19 |
| Algeria | 82 | 79 | 94 |
| Oman | 60 | 64 | 74 |
| New Zealand | 28 | 27 | 16 |
| Pakistan | 116 | 117 | 128 |

**Angola’s world ranks:** I1 = 121; I2 = 122; I3 = 115.

### Interpretation draft (review and rewrite in your own words)

Adding women’s participation (I1 to I3) produced the larger average absolute rank movement. The average changes for the six countries were 1.83 places for I1 to I2 and 10.00 places for I1 to I3. Income is positively associated with life expectancy (Spearman rho = 0.86) and internet use (0.86), so several components tend to move together. The geometric mean penalizes uneven achievement because a very low score cannot be offset as easily by a high score elsewhere. Women’s participation has a correlation of 0.13 with income, so including it can capture a different dimension of development. Angola moves from rank 121 to 122 and 115. A single league table should not be treated as a definitive measure of overall development; the chosen indicators and aggregation rule matter.

## Q2 — Relationships and profiles

![Figure 2a](figures/figure_2a.svg)

![Figure 2b](figures/figure_2b.svg)

**Least correlated indicator:** Women’s LFP (`lfp_female`); mean absolute Spearman correlation with the other seven = 0.044.

### Interpretation draft (review and rewrite in your own words)

Women’s LFP has the lowest average absolute correlation with the other seven indicators. This suggests that it captures a relatively distinct dimension; adding it to a composite index may alter rankings rather than simply reinforcing existing patterns. Angola and Algeria illustrate why development profiles should be examined separately. Angola’s female participation score is 0.72, compared with its tertiary enrollment score of 0.10 and internet score of 0.41. Algeria’s female participation score is 0.14, compared with its income score of 0.76 and internet score of 0.77. These uneven profiles show why better outcomes in one dimension do not guarantee better outcomes in another. I used small multiples because they make each country’s strengths and weaknesses clear on identical scales. Their limitation is that comparing one indicator across separate panels requires more visual effort than overlaid lines.

## Q3 — Angola’s growth in four views

![Figure 3](figures/figure_3.svg)

**Base year:** 1950. **Average annual log growth:** 1.80%.

GDP per capita: 1,677.00 in 1950; 6,118.90 in 2022.

### Interpretation draft (review and rewrite in your own words)

The logarithmic axis is more informative about Angola’s growth because equal vertical distances represent equal proportional changes rather than equal changes in dollars. The linear graph highlights the large increase in GDP per capita during the 2000s, but the log graph also makes earlier growth and decline easier to compare. I chose 1950 as the base year because it is the beginning of the observed series. The index reaches 364.9 in 2022, relative to 100 in the base year. Choosing a different base would rescale the index without changing the timing of turning points or percentage growth between years. During 2018–2022, actual GDP per capita decreased from 7,180 to 6,119. The centered moving average smooths nearby observations but ends in 2020 because 2021 and 2022 lack two future observations. The HP trend is above the moving average in 2018–2020 and continues declining through 2022. It uses the full series and a smoothness penalty, but its endpoint estimates are sensitive to missing future data.

## Q4 — Trajectories and convergence

![Figure 4a](figures/figure_4a.svg)

![Figure 4b](figures/figure_4b.svg)

![Figure 4c](figures/figure_4c.svg)

**Angola’s doubling year:** 2005. **Six-country sample SD of log GDP per capita:** 1950 = 1.17; 2022 = 1.00.

| Country | First doubling year |
|---|---:|
| Angola | 2005 |
| Canada | 1976 |
| Algeria | 1977 |
| Oman | 1967 |
| New Zealand | 2001 |
| Pakistan | 1983 |

### Interpretation draft (review and rewrite in your own words)

The six selected countries converged between 1950 and 2022, as their standard deviation of log GDP per capita changed from 1.17 to 1.00. Over the same period, the 141-country sample diverged, with dispersion moving from 0.94 to 1.27. These are measures of relative income dispersion rather than absolute dollar gaps. Figure 4a compares countries in calendar time, while Figure 4b aligns their first doubling years at zero. This reveals how quickly each economy grew or slowed after reaching a comparable milestone, even if the milestone occurred in different historical periods. Angola first doubled its 1950 income in 2005. At t = +17, Angola’s index was 165.0. Comparing the countries at the same event time helps distinguish differences in post-doubling growth. The six-country group is small and not a random or representative world sample, so its convergence pattern cannot be generalized to the entire world.

## Reproduction

Run `python code/assignment.py` after installing pandas, numpy, matplotlib, scipy and statsmodels. The script reads all three CSVs directly from the course repository. Rank ties use competition ranks. Least correlation is measured by mean absolute Spearman correlation excluding the diagonal. Standard deviations use the sample convention (n−1). Figures are SVG.
