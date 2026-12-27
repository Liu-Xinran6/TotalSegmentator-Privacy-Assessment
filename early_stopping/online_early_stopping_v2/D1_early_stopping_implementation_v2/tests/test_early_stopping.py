"""Synthetic unit tests and regression tests on the recorded aggregate curves."""
import csv
import json
import math
from pathlib import Path
import unittest

from early_stopping import EarlyStopping

FIX = Path(__file__).parent / 'fixtures'


class TestEarlyStopping(unittest.TestCase):
    def test_first_check_selects_checkpoint(self):
        s = EarlyStopping()
        self.assertFalse(s.update(25, .4))
        self.assertEqual(s.selected_epoch, 25)
        self.assertEqual(s.bad_checks, 0)

    def test_exact_min_delta_does_not_reset_patience(self):
        s = EarlyStopping(min_delta=.125)
        s.update(25, .5)
        s.update(50, .625)
        self.assertEqual(s.selected_epoch, 25)
        self.assertEqual(s.bad_checks, 1)

    def test_improvement_resets_patience(self):
        s = EarlyStopping()
        for e, v in [(25,.5),(50,.501),(75,.49),(100,.52)]:
            self.assertFalse(s.update(e,v))
        self.assertEqual(s.selected_epoch, 100)
        self.assertEqual(s.bad_checks, 0)

    def test_three_failed_checks_stop_and_restore_accepted_best(self):
        s = EarlyStopping()
        for e, v in [(25,.7468),(50,.7473),(75,.7409)]:
            self.assertFalse(s.update(e,v))
        self.assertTrue(s.update(100,.7512))
        self.assertEqual(s.selected_epoch, 25)
        self.assertEqual(s.stop_trigger_epoch, 100)
        with self.assertRaises(RuntimeError):
            s.update(125,.8)

    def test_no_trigger_before_training_limit(self):
        s = EarlyStopping()
        for e,v in [(25,.5),(50,.51),(75,.52)]:
            self.assertFalse(s.update(e,v))
        self.assertIsNone(s.stop_trigger_epoch)
        self.assertEqual(s.result(75)['actual_completed_epoch'], 75)

    def test_reject_invalid_dice(self):
        for value in [math.nan, math.inf, -0.1, 1.1]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                EarlyStopping().update(25,value)

    def test_reject_missing_validation_check(self):
        with self.assertRaises(ValueError):
            EarlyStopping().update(50,.5)

    def test_replay_three_recorded_splits(self):
        for split in [1,2,3]:
            with self.subTest(split=split):
                s = EarlyStopping()
                with (FIX / f'split{split}_validation_dice.csv').open() as f:
                    for r in csv.DictReader(f):
                        if s.update(int(r['epoch']),float(r['validation_mean_dice'])):
                            break
                expected = json.loads((FIX / f'split{split}_selection.json').read_text())
                self.assertEqual(s.selected_epoch,expected['selected_epoch'])
                self.assertEqual(s.stop_trigger_epoch,expected['stop_trigger_epoch'])
                self.assertAlmostEqual(s.selected_dice,expected['selected_validation_dice'],places=14)


if __name__ == '__main__':
    unittest.main()
