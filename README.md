# NeighborCart

An explainable item-to-item recommendation engine using adjusted cosine similarity. It learns from a user/item/rating CSV, stores a portable JSON model, and recommends unseen items with the neighbor count and fallback reason included.

## Features

- User-mean centered item similarity.
- Co-rater shrinkage to reduce noisy similarities from small overlaps.
- Personalized scores from the user's own rating deviations.
- Item-average fallback for cold-start users or items without neighbor signal.
- Deterministic ranking and JSON model persistence.
- Python standard-library runtime only.

## Run it

Python 3.11 or newer is required.

```console
python -m pip install .
neighborcart train examples/ratings.csv --model ratings-model.json --shrinkage 2
neighborcart recommend ratings-model.json u4 --limit 5
```

The default CSV headers are `user_id`, `item_id`, and `rating`; custom names can be passed to `train`.

## Scoring idea

For a candidate item, NeighborCart weights the user's centered ratings by similarity to that candidate. The user's average rating is added back to the weighted adjustment. Positive and negative neighbors can both contribute. If there is no similarity signal, the item average is used. The score is a ranking estimate, not a calibrated probability.

## Layout and tests

```text
src/neighborcart/   model, CSV reader, and CLI
tests/              standard-library unit tests
examples/           a small ratings matrix in long form
docs/               design and known limits
```

```console
python -m unittest discover -s tests -v
```

See [design](docs/design.md) and [known limits](docs/limits.md). The included ratings are illustrative only.
