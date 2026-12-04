import unittest

from ml.train_continuous import eligible_flour


class EligibleFlourTests(unittest.TestCase):
    def test_registered_core_cakes_assume_cake_flour_for_generic_wheat_flour(self):
        for category in ["パウンドケーキ", "ジェノワーズ", "シフォンケーキ"]:
            with self.subTest(category=category):
                self.assertTrue(eligible_flour({"category": category, "flour": "小麦粉"}))

    def test_explicit_cake_flour_is_eligible(self):
        self.assertTrue(eligible_flour({"category": "カステラ", "flour": "薄力粉"}))

    def test_non_convertible_flour_is_excluded(self):
        for category, flour in [
            ("パウンドケーキ", "米粉"), ("ジェノワーズ", "米粉"),
            ("ジェノワーズ", "天ぷら粉"), ("ジェノワーズ", "薄力粉・コーンスターチ"),
            ("ジェノワーズ", "強力粉"), ("シフォンケーキ", "全粒粉"),
            ("マフィン", "小麦粉"), ("ホットケーキ", "小麦粉"),
            ("パウンドケーキ", "米粉+小麦粉"),
            ("スコーン", "薄力粉・準強力粉"), ("ワッフル", "薄力粉・強力粉"),
            ("ソーダブレッド", "全粒粉・薄力粉"), ("ソーダブレッド", "小麦粉（plain flour）"), ("ホットケーキ", "強力粉"),
        ]:
            with self.subTest(category=category, flour=flour):
                self.assertFalse(eligible_flour({"category": category, "flour": flour}))


if __name__ == "__main__":
    unittest.main()
