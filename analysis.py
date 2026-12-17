# # Europharma: replenishment lead time and stock-outs
# **SIMULATED data.** Tests show how the method works; they are not findings about the real company.
# 
# Hypotheses fixed before testing, alpha = 0.05. Long lead time = more than 3 days.
# - Pair 1 H0: stock-out share is equal for short and long lead time.
# - Pair 2 H0: stock-out share is equal for imported and local drugs.

# ## Cleaning
# 1. Drop exact duplicates.
# 2. Parse both date formats.
# 3. Translate Russian city names.
# 4. Drop rows with impossible lead time (the tested variable, not guessed).
# 5. Negative stock -> missing.
# 6. Fill missing price and demand with the category median and flag them. Stock stays missing.

import pandas as pd, numpy as np
from scipy.stats import chi2_contingency
raw = pd.read_csv('data_raw.csv')
df = raw.drop_duplicates().copy()
a = pd.to_datetime(df.order_date, format='%Y-%m-%d', errors='coerce')
df['order_date'] = a.fillna(pd.to_datetime(df.order_date, format='%d.%m.%Y', errors='coerce'))
df['city'] = df.city.replace({'Алматы':'Almaty','Астана':'Astana','Шымкент':'Shymkent','Караганда':'Karaganda','Актобе':'Aktobe','Атырау':'Atyrau','Актау':'Aktau','Тараз':'Taraz'})
df = df[df.lead_time_days.between(1,14)].copy()
df.loc[df.stock_at_order<0,'stock_at_order'] = np.nan
for c in ['unit_price_kzt','avg_daily_demand']:
    df[c+'_imputed'] = df[c].isna().astype(int)
    df[c] = df[c].fillna(df.groupby('drug_category')[c].transform('median'))
df['long_lead'] = (df.lead_time_days>3).astype(int)
assert df.order_date.notna().all() and not df.order_id.duplicated().any()
df.sort_values('order_id').to_csv('data_clean.csv', index=False)
print(len(raw), '->', len(df))

# ## Hypothesis tests (chi-square)

for col in ['long_lead','origin']:
    t = pd.crosstab(df[col], df.stockout)
    chi2,p,_,_ = chi2_contingency(t)
    print(t, '\n', df.groupby(col).stockout.mean(), f'\nchi2={chi2:.2f}  p={p:.4g}  ->', 'H0 rejected' if p<0.05 else 'H0 not rejected', '\n')

# ## Check: does city explain the gap?
# Lead time depends on city by construction, so on real data compare within cities too.

print(df.pivot_table(index='city', columns='long_lead', values='stockout', aggfunc=['mean','count']).round(3))
