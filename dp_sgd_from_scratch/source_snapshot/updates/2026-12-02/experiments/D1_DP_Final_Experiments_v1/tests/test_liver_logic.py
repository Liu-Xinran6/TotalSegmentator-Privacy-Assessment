import unittest
import numpy as np
from liver_protocol import liver_label_id, binary_labels
from liver_metrics import measure, aggregate

class LiverLogicTests(unittest.TestCase):
    def test_selects_liver_by_name_not_guessed_label(self):
        organs={1:('spleen',['spleen']),5:('liver',['liver']),9:('pancreas',['pancreas'])}
        self.assertEqual(liver_label_id(organs),5)
        with self.assertRaises(ValueError):
            liver_label_id({1:('spleen',[])})

    def test_relabel_only_liver_to_one(self):
        original=np.array([[[0,5],[2,9]]],dtype=np.uint8)
        transformed=binary_labels(original,5)
        self.assertEqual(transformed.tolist(),[[[0,1],[0,0]]])
        self.assertEqual(transformed.dtype,np.uint8)
        self.assertEqual(original.tolist(),[[[0,5],[2,9]]])

    def test_rejects_bad_label_map(self):
        for label in [np.array([1.2]),np.array([[[11]]],dtype=np.uint8)]:
            with self.assertRaises(ValueError): binary_labels(label,5)

    def test_dice_empty_prediction(self):
        gt=np.zeros((2,2,2),dtype=np.uint8);gt[0,0,0]=1
        pred=np.zeros_like(gt)
        m=aggregate([measure(pred,gt)])
        self.assertEqual(m['validation_liver_dice_micro'],0.0)
        self.assertEqual(m['validation_liver_recall'],0.0)
        self.assertEqual(m['validation_foreground_prediction_fraction'],0.0)

    def test_present_and_absent_validation_liver(self):
        gt=np.array([[[1,1,0,0]]],dtype=np.uint8)
        pred=np.array([[[1,0,1,0]]],dtype=np.uint8)
        empty=np.zeros_like(gt)
        m=aggregate([measure(pred,gt),measure(empty,empty)])
        self.assertAlmostEqual(m['validation_liver_dice_micro'],.5)
        self.assertEqual(m['validation_positive_scans'],1)
        self.assertEqual(m['validation_scans'],2)

    def test_all_empty_ground_truth_not_scored(self):
        empty=np.zeros((2,2,2),dtype=np.uint8)
        with self.assertRaises(ValueError): aggregate([measure(empty,empty)])

if __name__=='__main__': unittest.main()
