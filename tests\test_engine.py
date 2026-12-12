import unittest

from neighborcart.engine import ItemKNNModel, fit


class NeighborCartTests(unittest.TestCase):
    def setUp(self):
        self.ratings = [
            ("u1", "tea", 5), ("u1", "coffee", 1), ("u1", "cocoa", 4),
            ("u2", "tea", 4), ("u2", "coffee", 1), ("u2", "cocoa", 5),
            ("u3", "tea", 1), ("u3", "coffee", 5), ("u3", "cocoa", 1),
            ("u4", "tea", 5), ("u4", "coffee", 1),
        ]

    def test_recommends_unseen_items_and_explains_scores(self):
        model = fit(self.ratings, shrinkage=0.5)
        recs = model.recommend("u4", limit=3)
        self.assertTrue(recs)
        self.assertNotIn("tea", [item.item_id for item in recs])
        self.assertEqual(recs[0].item_id, "cocoa")
        self.assertGreater(recs[0].neighbors_used, 0)

    def test_cold_start_falls_back_to_item_average(self):
        recs = fit(self.ratings).recommend("new-user", 2)
        self.assertEqual(recs[0].reason, "item average fallback")

    def test_round_trip_and_validation(self):
        model = fit(self.ratings)
        self.assertEqual(ItemKNNModel.from_json(model.to_json()), model)
        with self.assertRaises(ValueError):
            fit([("u", "i", 3), ("u", "i", 4)])
        with self.assertRaises(ValueError):
            fit([])


if __name__ == "__main__":
    unittest.main()
