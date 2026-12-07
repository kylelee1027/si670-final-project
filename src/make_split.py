# one shared 70/15/15 split for the combined data, grouped so no artist or lot is in two splits
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

df = pd.read_csv('data/combined/combined.csv')
strat = df['museum'] + '_' + df['on_view'].astype(str)  # keeps each museum's on-view rate in every split
groups = df['group_key']

outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
trval_idx, test_idx = next(outer.split(df, strat, groups))
inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42)
tr_rel, val_rel = next(inner.split(df.iloc[trval_idx], strat.iloc[trval_idx], groups.iloc[trval_idx]))

df['split'] = 'test'
df.loc[trval_idx[tr_rel], 'split'] = 'train'
df.loc[trval_idx[val_rel], 'split'] = 'val'

# sanity check: no group shows up in two splits
for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
    assert not set(groups[df['split'] == a]) & set(groups[df['split'] == b])

df[['museum', 'object_id', 'split']].to_csv('data/combined/split.csv', index=False)
print(df.groupby(['split', 'museum'])['on_view'].mean().round(4))
