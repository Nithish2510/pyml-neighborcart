# Known limits

- Pairwise similarity storage grows quadratically with the number of items.
- The model uses explicit numeric ratings and does not handle implicit clicks or ranking labels.
- New items have no learned neighbors; new users rely on item averages.
- There is no time decay, fairness control, privacy filtering, or offline ranking evaluation.
- Similarity is not evidence that a recommendation is appropriate for every user.
