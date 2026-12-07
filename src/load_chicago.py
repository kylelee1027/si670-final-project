# turn the Art Institute of Chicago dump (one json file per artwork) into one csv
import json
from pathlib import Path
import pandas as pd

keep = ['id', 'main_reference_number', 'is_on_view', 'date_start', 'date_end',
        'artwork_type_title', 'classification_title', 'department_title', 'place_of_origin',
        'medium_display', 'artist_title', 'credit_line', 'fiscal_year', 'is_public_domain']


def max_cm(dims):
    # largest height/width/depth/diameter listed for the artwork
    vals = []
    for d in dims or []:
        for k in ['height', 'width', 'depth', 'diameter']:
            if isinstance(d.get(k), (int, float)) and d[k] > 0:
                vals.append(d[k])
    return max(vals) if vals else None


rows = []
for f in sorted(Path('data/chicago_art').glob('*.json')):
    with open(f) as fh:
        data = json.load(fh)
    row = {k: data.get(k) for k in keep}
    row['max_dim_cm'] = max_cm(data.get('dimensions_detail'))
    rows.append(row)

pd.DataFrame(rows).to_csv('data/combined/chicago_slim.csv', index=False)
