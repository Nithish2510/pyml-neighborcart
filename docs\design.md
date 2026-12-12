# Design notes

NeighborCart uses adjusted cosine item-item collaborative filtering. Each user's ratings
are centered around that user's mean before item similarities are computed over co-raters.
A shrinkage factor reduces similarity when only a few users rated both items. To recommend,
the model combines item similarities with the user's rating deviations and adds the user's
mean back. When no neighbor signal exists, it falls back to the item mean; unknown users
receive item-average recommendations.

The JSON model stores ratings and pairwise similarities, so the CLI can serve recommendations
without retraining. Tie-breaking is stable by item ID.
