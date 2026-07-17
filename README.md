# Word2Vec Implementation

A from-scratch Word2Vec (skip-gram with negative sampling) written in plain
NumPy, with no deep-learning frameworks. It is trained on movie scripts, using
preprocessing tailored to script formatting (scene headings, editing
directions, voice annotations and similar).

## Files
- `w2v.py` — preprocessing, training loop and embedding logic
- `test.py` — loads the trained model and queries word similarities
- `word2vec_model.json` — trained embeddings
- `data`, `more_data` — movie script text used for training
- `report_w2v.pdf` — write-up

## Run
Requires `numpy`.

```
python w2v.py
python test.py
```
