"""Command-line interface for NeighborCart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine import ItemKNNModel, fit, read_ratings_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neighborcart", description="Build explainable item recommendations.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fit item similarities from ratings CSV")
    train.add_argument("csv")
    train.add_argument("--model", default="neighborcart-model.json")
    train.add_argument("--shrinkage", type=float, default=5.0)
    train.add_argument("--user-column", default="user_id")
    train.add_argument("--item-column", default="item_id")
    train.add_argument("--rating-column", default="rating")
    recommend = commands.add_parser("recommend", help="list unseen items for a user")
    recommend.add_argument("model")
    recommend.add_argument("user_id")
    recommend.add_argument("--limit", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            ratings = read_ratings_csv(args.csv, args.user_column, args.item_column, args.rating_column)
            model = fit(ratings, shrinkage=args.shrinkage)
            Path(args.model).write_text(model.to_json(), encoding="utf-8")
            print(json.dumps({"model": args.model, "ratings": len(ratings),
                              "users": len(model.user_ratings), "items": len(model.item_means)}, indent=2))
        else:
            model = ItemKNNModel.from_json(Path(args.model).read_text(encoding="utf-8"))
            print(json.dumps([recommendation.__dict__
                              for recommendation in model.recommend(args.user_id, args.limit)], indent=2))
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"neighborcart: error: {exc}\n")
