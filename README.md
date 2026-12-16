# Predicting which artworks are on view

Predicts whether an artwork is on public view or in storage from catalog metadata, using the Met, Cleveland Museum of Art, and Art Institute of Chicago open-access collections.

## Setup

```
pip install pandas numpy scikit-learn matplotlib jupyter
```

Run every command below from the project root (the scripts use relative paths).

## Data layout

Put the raw data here (these folders are gitignored):

```
data/
  met_art/MetObjects.csv
  cleveland_art/data.csv
  chicago_art/*.json        # one JSON file per artwork
  combined/                 # created by you, filled by the scripts
```

The scripts do not create `data/combined/`, so make it first:

```
mkdir -p data/combined
```

## Build the files (run in this order)

```
python src/load_chicago.py     # chicago_art/*.json -> data/combined/chicago_slim.csv
python src/build_combined.py   # cleans all three museums into one schema
python src/make_split.py       # grouped train/val/test split
```

| Script | Reads | Writes |
|---|---|---|
| `src/load_chicago.py` | `data/chicago_art/*.json` | `data/combined/chicago_slim.csv` |
| `src/build_combined.py` | `chicago_slim.csv`, `cleveland_art/data.csv`, `met_art/MetObjects.csv` | `data/combined/{chicago,cleveland,met}_clean.csv` (full cleaned data) and `combined.csv` (25k sampled per museum, 75k total) |
| `src/make_split.py` | `combined.csv` | `data/combined/split.csv` (museum, object_id, split) |

`load_chicago.py` and `build_combined.py` are the slow steps (Chicago has many small files and the Met CSV is about 340 MB). All sampling and splitting use `random_state=42`, so reruns give the same files.

## Run the models

Open the notebooks with `jupyter lab` and run all cells.

- `combined_model.ipynb`: needs `combined.csv` and `split.csv`. It compares logistic regression, kNN, random forest, and gradient boosting, then runs the own/pooled/left-out comparison, repeated splits, the no-paper test, and feature importance. It writes `figures/transfer.png` and `figures/feature_importance.png`. The grid searches take a while.
- `met_analysis.ipynb`, `cleveland_analysis.ipynb`, `chicago_analysis.ipynb`: the same models on a single museum, read from the raw files in `data/`. They do not need the scripts above.
- `eda.ipynb`: exploratory plots.

## Note
Claude Sonnet 5.5 was used to generate this README file
