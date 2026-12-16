# clean all three museums into the same columns, then take 25k from each
import re
import unicodedata
import numpy as np
import pandas as pd

# coarse object types shared across museums, first match wins
# \b stops short words matching inside others ('cap' in 'landscape')
""" NOTE FOR THE GRADERS 
    We used Claude for this portion to help with some of the preprocessing and analysis for deciding which words to use for our bucketing
"""
type_rules = [
    ('photograph', r'photo|negative|daguerreotype|albumen|gelatin silver|cyanotype'),
    ('print', r'print|etching|engraving|lithograph|woodcut|woodblock|ephemera|poster|stencil|rubbing'),
    ('drawing', r'drawing|watercolor|pastel'),
    ('book_manuscript', r'book|bound volume|manuscript|codex|codices|portfolio|album|calligraph'),
    ('painting', r'painting|miniature|\bicons?\b'),
    ('arms_armor', r'arms|armor|armour|sword|tsuba|kozuka|firearm|helmet|weapon|dagger|arrow|archery|\bkni(?:fe|ves)\b'),
    ('textile_costume', r'textile|lace|embroider|velvet|garment|costume|sampler|tapestr|carpet|\brugs?\b|\bfans?\b|shoe|\bhats?\b|\bdress|ensemble|\bsuit\b|\bcoat|jacket|collar|glove|necktie|stocking|shirt|\bcaps?\b|scarf|purse|\bboots?\b|\bpumps?\b|handkerchief|shawl|robe|kimono'),
    ('small_antiquities', r'\bseals?\b|sealing|scarab|tablet|amulet|\bbeads?\b|implement|cuneiform|shabti|ushabti'),
    ('sculpture', r'sculpt|statue|figure|bronzes|terracotta|stucco|relief|carving|\bmasks?\b'),
    ('ceramic_glass', r'ceramic|porcelain|pottery|vase|vessel|glass|earthenware|stoneware|\bplates?\b|\bbowls?\b|pitcher|\bjars?\b|\bcups?\b|\bjugs?\b'),
    ('metal_jewelry', r'metal|silver|gold|jewel|\bgems?\b|enamel|\bcoins?\b|medal|plaquette|ornament|earring|bracelet|\brings?\b|button|\bwatch|horology|necklace|brooch|pendant'),
    ('furniture_decorative', r'furniture|woodwork|lacquer|\bjade|ivor|decorative|\bwood|basket|instrument|chordophone|aerophone|idiophone|membranophone|chair|table|\bframes?\b|netsuke|inr|snuff'),
]

# coarse regions, first match wins
region_rules = [
    ('greco_roman', r'greek|greece|roman|rome|etrus|cypr|attic|hellenist|byzant'),
    ('egypt_near_east', r'egypt|coptic|mesopotam|assyr|babylon|sumer|iran|persia|iraq|syria|islamic|ottoman|turk|arab|levant|anatoli|near east|israel|jordan|lebanon|yemen|morocc|tunisi|algeri'),
    ('east_asia', r'japan|china|chinese|korea|tibet|mongol|taiwan'),
    ('south_se_asia', r'india|pakistan|nepal|sri lanka|thai|cambod|khmer|vietnam|indones|java|burm|myanmar|lao|malay|philippin|bangladesh'),
    ('sub_saharan_africa', r'africa|nigeria|ghana|congo|mali|benin|cameroon|ethiop|kenya|yoruba|sierra leone|ivory coast|cote d|gabon|angola|zimbabwe'),
    ('oceania', r'oceania|papua|new guinea|polynes|melanes|micrones|hawai|maori|new zealand|austral|fiji|samoa|solomon'),
    ('latin_america', r'mexic|peru|andean|maya|aztec|olmec|colomb|costa rica|panama|guatemal|ecuador|brazil|argentin|chile|bolivi|venezuel|cuba|puerto|caribbean|mesoameric|nazca|moche|inca'),
    ('north_america', r'america|united states|u\.s\.|canad|native american|navajo|lakota|haida|tlingit|inuit'),
    ('eastern_europe', r'russia|poland|polish|czech|bohemi|hungar|ukrain|romania|serbia|bulgar|croatia|slovak|latvia|lithuan|eston'),
    ('western_europe', r'france|french|ital|spain|spanish|portug|german|austria|switz|swiss|netherland|dutch|flemish|flanders|belgi|england|english|britain|british|scotland|scottish|ireland|irish|wales|denmark|danish|swed|norw|finland|finnish|europe|venice|venetian|florence|florentine'),
]

cols = ['museum', 'object_id', 'on_view', 'group_key', 'has_artist', 'date_start', 'date_end',
        'log_max_dim_cm', 'object_type', 'region', 'acquisition_type', 'acquisition_year',
        'public_domain', 'medium_text', 'department']


def bucket(text, rules, default):
    text = text.fillna('').str.lower()
    return np.select([text.str.contains(p) for _, p in rules], [name for name, _ in rules], default=default)


def clean_year(s, low=-10000):
    y = pd.to_numeric(s, errors='coerce')
    return y.where((y >= low) & (y <= 2026))


def clean_name(name):
    # lowercase, no accents or punctuation, so the same artist matches across museums
    if not isinstance(name, str):
        return None
    name = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode()
    name = ' '.join(re.sub(r'[^a-z0-9 ]', '', name.lower()).split())
    if name == '' or re.search(r'unknown|anonymous|unidentified|^artist$', name):
        return None
    return name


def get_lot(acc):
    # accession lot, e.g. 67.265.9 -> 67.265 and C.I.42.43.1 -> C.I.42.43
    acc = acc.astype(str)
    return acc.str.extract(r'^((?:[A-Za-z]+\.)*[^.]+(?:\.[^.]+)?)')[0].fillna(acc)


def acquisition(credit):
    credit = credit.fillna('').str.lower()
    return np.select([credit.str.contains('bequest'), credit.str.contains('gift|donat|given'),
                      credit.str.contains('purchase|fund|endowment|acquired')],
                     ['bequest', 'gift', 'purchase'], default='other')


def max_cm(text):
    # largest number given in cm in a free-text dimensions string
    if not isinstance(text, str):
        return np.nan
    nums = []
    for part in re.findall(r'([\d.\s x×]+)\s*cm', text):
        nums += [float(n) for n in re.findall(r'\d+(?:\.\d+)?', part)]
    return max(nums) if nums else np.nan


def finish(df, museum):
    # cleanup that's the same for every museum
    df['museum'] = museum
    df['date_start'] = clean_year(df['date_start'])
    df['date_end'] = clean_year(df['date_end'])
    df['acquisition_year'] = clean_year(df['acquisition_year'], low=1700)
    size = pd.to_numeric(df['max_dim_cm'], errors='coerce')
    df['log_max_dim_cm'] = np.log1p(size.where(size > 0))
    df['has_artist'] = df['artist'].notna().astype(int)
    # group by artist when known, otherwise by accession lot
    df['group_key'] = np.where(df['artist'].notna(), 'artist_' + df['artist'].fillna(''),
                               museum + '_lot_' + get_lot(df['accession']))
    df['medium_text'] = df['medium_text'].fillna('').astype(str)
    return df[cols]


def chicago():
    c = pd.read_csv('data/combined/chicago_slim.csv', low_memory=False)
    c = c[c['is_on_view'].notna()]
    acc = c['main_reference_number'].astype(str)
    acc_year = pd.to_numeric(acc.str.extract(r'^(\d{4})\.')[0], errors='coerce')
    df = pd.DataFrame({
        'object_id': c['id'],
        'on_view': c['is_on_view'].astype(str).str.lower().eq('true').astype(int),
        'artist': c['artist_title'].map(clean_name),
        'accession': acc,
        'date_start': c['date_start'],
        'date_end': c['date_end'],
        'max_dim_cm': c['max_dim_cm'],
        'object_type': bucket(c['artwork_type_title'].fillna('') + ' ' + c['classification_title'].fillna(''), type_rules, 'other'),
        'region': bucket(c['place_of_origin'], region_rules, 'unknown'),
        'acquisition_type': acquisition(c['credit_line']),
        'acquisition_year': acc_year.fillna(pd.to_numeric(c['fiscal_year'], errors='coerce')),
        'public_domain': c['is_public_domain'].astype(str).str.lower().eq('true').astype(int),
        'medium_text': c['medium_display'],
        'department': c['department_title'],
    })
    return finish(df, 'chicago')


def cleveland():
    c = pd.read_csv('data/cleveland_art/data.csv', usecols=['id', 'accession_number', 'share_license_status', 'current_location',
                                                            'creation_date_earliest', 'creation_date_latest', 'technique', 'department',
                                                            'type', 'measurements', 'creditline', 'culture', 'creators'])
    # cap each accession lot at 20 rows: a few manuscripts are cataloged page by page (1942.152 has 857 pages)
    c = c.loc[np.sort(c.assign(lot=get_lot(c['accession_number'])).sample(frac=1, random_state=42).groupby('lot').head(20).index)]
    loc = c['current_location'].fillna('').str.strip()
    on_view = (loc != '') & ~loc.str.startswith('ILMA')  # ILMA is the library, not a gallery
    acc = c['accession_number'].astype(str)
    df = pd.DataFrame({
        'object_id': c['id'],
        'on_view': on_view.astype(int),
        'artist': c['creators'].fillna('').str.split(r'\(').str[0].map(clean_name),
        'accession': acc,
        'date_start': c['creation_date_earliest'],
        'date_end': c['creation_date_latest'],
        'max_dim_cm': c['measurements'].map(max_cm),
        'object_type': bucket(c['type'], type_rules, 'other'),
        'region': bucket(c['culture'].fillna('') + ' ' + c['creators'].fillna(''), region_rules, 'unknown'),
        'acquisition_type': acquisition(c['creditline']),
        'acquisition_year': pd.to_numeric(acc.str.extract(r'^(\d{4})\.')[0], errors='coerce'),
        'public_domain': c['share_license_status'].eq('CC0').astype(int),
        'medium_text': c['technique'],
        'department': c['department'],
    })
    return finish(df, 'cleveland')


def met():
    m = pd.read_csv('data/met_art/MetObjects.csv', low_memory=False,
                    usecols=['Object Number', 'Object ID', 'Gallery Number', 'Department', 'AccessionYear',
                             'Object Name', 'Culture', 'Artist Display Name', 'Artist Nationality',
                             'Object Begin Date', 'Object End Date', 'Medium', 'Dimensions', 'Credit Line',
                             'Country', 'Region', 'Classification', 'Is Public Domain'])
    gallery = m['Gallery Number'].astype(str).str.strip()
    on_view = m['Gallery Number'].notna() & (gallery != '') & (gallery != 'nan')
    # the met packs multiple artists as 'a|b|c', keep the first
    first_artist = m['Artist Display Name'].fillna('').astype(str).str.split('|').str[0]
    first_nationality = m['Artist Nationality'].fillna('').astype(str).str.split('|').str[0]
    region_text = m['Culture'].fillna('') + ' ' + m['Country'].fillna('') + ' ' + m['Region'].fillna('') + ' ' + first_nationality
    df = pd.DataFrame({
        'object_id': m['Object ID'],
        'on_view': on_view.astype(int),
        'artist': first_artist.map(clean_name),
        'accession': m['Object Number'].astype(str),
        'date_start': m['Object Begin Date'],
        'date_end': m['Object End Date'],
        'max_dim_cm': m['Dimensions'].map(max_cm),
        'object_type': bucket(m['Classification'].fillna('') + ' ' + m['Object Name'].fillna(''), type_rules, 'other'),
        'region': bucket(region_text, region_rules, 'unknown'),
        'acquisition_type': acquisition(m['Credit Line']),
        'acquisition_year': pd.to_numeric(m['AccessionYear'].astype(str).str.extract(r'(\d{4})')[0], errors='coerce'),
        'public_domain': m['Is Public Domain'].astype(str).str.lower().eq('true').astype(int),
        'medium_text': m['Medium'],
        'department': m['Department'],
    })
    return finish(df, 'met')


parts = []
for name, clean in [('cleveland', cleveland), ('met', met), ('chicago', chicago)]:
    full = clean()
    full.to_csv(f'data/combined/{name}_clean.csv', index=False)
    print(name, len(full), 'rows,', round(full['on_view'].mean(), 4), 'on view')
    # 25k per museum, keeping each museum's real on-view rate
    parts.append(full.groupby('on_view', group_keys=False).sample(frac=25000 / len(full), random_state=42))

pd.concat(parts, ignore_index=True).to_csv('data/combined/combined.csv', index=False)
