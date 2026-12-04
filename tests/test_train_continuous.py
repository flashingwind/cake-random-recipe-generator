import unittest

from ml.train_continuous import eligible_flour


class EligibleFlourTests(unittest.TestCase):
    def test_only_explicit_cake_flour_is_eligible(self):
        self.assertTrue(eligible_flour({"flour": "薄力粉"}))
        self.assertTrue(eligible_flour({"flour": " 薄力粉 "}))

    def test_ambiguous_or_non_cake_flour_is_excluded(self):
        excluded = [
            None, "", "小麦粉", "強力粉", "中力粉", "準強力粉",
            "全粒粉", "米粉", "天ぷら粉", "薄力粉・強力粉",
            "薄力粉・コーンスターチ", "全粒粉・薄力粉",
        ]
        for flour in excluded:
            with self.subTest(flour=flour):
                self.assertFalse(eligible_flour({"flour": flour}))


if __name__ == "__main__":
    unittest.main()
