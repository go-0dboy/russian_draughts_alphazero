import unittest
from replay_split import split_shards, window


class SplitTests(unittest.TestCase):
    def test_same_game_different_targets(self):
        rows = [("a",10,20,1,1,1,"p1","game"), ("b",10,20,1,2,2,"p2","game")]
        for seed in range(100):
            train, val = split_shards(rows, .5, seed)
            self.assertFalse(train and val)
            self.assertEqual(len(train)+len(val), 2)
            self.assertEqual(split_shards(rows, .5, seed, {"game"}), (train, []))

    def test_append_and_relocation(self):
        rows = [(f"run_x/worker_0000/game_{i:08}.rdz",10,20,1,1,i,str(i),str(i)) for i in range(100)]
        for n in range(1,100):
            for old, new in zip(split_shards(rows[:n], .1, 20260922),
                                split_shards(rows[:n+1], .1, 20260922)):
                self.assertTrue(set(old) <= set(new))
        clone = ("copy/worker_0002/game_00000000.rdz", *rows[0][1:])
        self.assertEqual(len(window(rows + [clone], 0)), 100)
        self.assertEqual(window(rows[::-1], 3), rows[-3:])
        self.assertEqual(len(split_shards(rows, 0, 1)[1]), 0)


if __name__ == "__main__":
    unittest.main()
