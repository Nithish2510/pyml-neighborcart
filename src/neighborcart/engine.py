"""Adjusted-cosine item-item collaborative filtering."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Recommendation:
    item_id: str
    score: float
    reason: str
    neighbors_used: int


@dataclass(frozen=True)
class ItemKNNModel:
    user_ratings: dict[str, dict[str, float]]
    user_means: dict[str, float]
    item_means: dict[str, float]
    similarities: dict[str, dict[str, float]]
    global_mean: float
    shrinkage: float

    def recommend(self, user_id: str, limit: int = 5) -> list[Recommendation]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        seen = self.user_ratings.get(user_id, {})
        candidates = sorted(set(self.item_means) - set(seen))
        output = []
        for item in candidates:
            numerator = denominator = 0.0
            contributors = []
            for neighbor, rating in seen.items():
                similarity = self.similarities.get(item, {}).get(neighbor, 0.0)
                if abs(similarity) > 1e-12:
                    centered = rating - self.user_means[user_id]
                    numerator += similarity * centered
                    denominator += abs(similarity)
                    contributors.append((abs(similarity), neighbor))
            if denominator > 1e-12:
                score = self.user_means[user_id] + numerator / denominator
                reason = "similar rated items"
            elif item in self.item_means:
                score, reason = self.item_means[item], "item average fallback"
            else:
                score, reason = self.global_mean, "global average fallback"
            output.append(Recommendation(item, score, reason, len(contributors)))
        output.sort(key=lambda rec: (-rec.score, rec.item_id))
        return output[:limit]

    def to_json(self) -> str:
        return json.dumps({"format": "neighborcart-model-v1", **asdict(self)}, indent=2)

    @classmethod
    def from_json(cls, content: str) -> "ItemKNNModel":
        data = json.loads(content)
        if data.pop("format", None) != "neighborcart-model-v1":
            raise ValueError("unsupported NeighborCart model format")
        for key in ("user_means", "item_means"):
            data[key] = {str(k): float(v) for k, v in data[key].items()}
        data["user_ratings"] = {str(user): {str(item): float(rating) for item, rating in values.items()}
                                for user, values in data["user_ratings"].items()}
        data["similarities"] = {str(item): {str(other): float(value) for other, value in values.items()}
                                for item, values in data["similarities"].items()}
        return cls(**data)


def fit(ratings: Iterable[tuple[str, str, float]], *, shrinkage: float = 5.0) -> ItemKNNModel:
    if shrinkage < 0:
        raise ValueError("shrinkage must be non-negative")
    users: dict[str, dict[str, float]] = {}
    for user, item, rating in ratings:
        user, item, rating = str(user).strip(), str(item).strip(), float(rating)
        if not user or not item or not math.isfinite(rating):
            raise ValueError("user and item IDs must be non-empty and rating must be finite")
        if item in users.setdefault(user, {}):
            raise ValueError(f"duplicate rating for user {user!r} and item {item!r}")
        users[user][item] = rating
    if not users:
        raise ValueError("at least one rating is required")
    user_means = {user: sum(values.values()) / len(values) for user, values in users.items()}
    by_item: dict[str, dict[str, float]] = {}
    for user, values in users.items():
        for item, rating in values.items():
            by_item.setdefault(item, {})[user] = rating - user_means[user]
    item_ids = sorted(by_item)
    similarities: dict[str, dict[str, float]] = {item: {item: 1.0} for item in item_ids}
    for left_index, left in enumerate(item_ids):
        for right in item_ids[left_index + 1:]:
            common = set(by_item[left]) & set(by_item[right])
            if not common:
                similarity = 0.0
            else:
                dot = sum(by_item[left][user] * by_item[right][user] for user in common)
                norm_left = math.sqrt(sum(by_item[left][user] ** 2 for user in common))
                norm_right = math.sqrt(sum(by_item[right][user] ** 2 for user in common))
                raw = dot / (norm_left * norm_right) if norm_left and norm_right else 0.0
                similarity = raw * len(common) / (len(common) + shrinkage)
            similarities[left][right] = similarity
            similarities[right][left] = similarity
    item_means = {item: sum(users[user][item] for user in item_ratings) / len(item_ratings)
                  for item, item_ratings in by_item.items()}
    all_values = [rating for values in users.values() for rating in values.values()]
    return ItemKNNModel(users, user_means, item_means, similarities,
                        sum(all_values) / len(all_values), shrinkage)


def read_ratings_csv(path: str | Path, user_column: str = "user_id",
                     item_column: str = "item_id", rating_column: str = "rating"):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        missing = {user_column, item_column, rating_column} - set(names)
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")
        rows = []
        for line, row in enumerate(reader, start=2):
            try:
                rows.append((row[user_column], row[item_column], float(row[rating_column])))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid rating on CSV line {line}") from exc
    return rows
