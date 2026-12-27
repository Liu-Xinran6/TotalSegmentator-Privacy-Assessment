import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from train_dp_pilot import frozen_partitions, STEPS, PLANNED_STEPS


class TestFrozenPartitions(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        m, v, t = [f'm{i}' for i in range(51)], [f'v{i}' for i in range(10)], [f't{i}' for i in range(41)]
        self.s = self.root / 'bundle/splits/split_1.json'
        self.p = self.root / 'protocol_split1_600ep_v1/protocol.json'
        self.a = self.root / 'protocol_split1_600ep_v1/mia_splits/split_1.json'
        self.write(self.s, {'members': m, 'non_members': v+t})
        self.write(self.p, {'source_sha256': hashlib.sha256(self.s.read_bytes()).hexdigest(), 'validation_ids': v, 'mia_test_nonmember_ids': t})
        self.write(self.a, {'members': m, 'non_members': t})

    def write(self, path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))

    def test_valid_frozen_partitions(self):
        self.assertEqual(list(map(len, frozen_partitions(self.root))), [51,10,41])

    def test_source_change_rejected(self):
        self.s.write_text(self.s.read_text()+' ')
        with self.assertRaises(ValueError): frozen_partitions(self.root)

    def test_overlap_rejected(self):
        p = json.loads(self.p.read_text())
        p['validation_ids'][0] = p['mia_test_nonmember_ids'][0]
        self.write(self.p,p)
        with self.assertRaises(ValueError): frozen_partitions(self.root)

    def test_mia_mismatch_rejected(self):
        a = json.loads(self.a.read_text())
        a['members'][0] = 'not_a_member'
        self.write(self.a,a)
        with self.assertRaises(ValueError): frozen_partitions(self.root)

    def test_fixed_schedule(self):
        self.assertEqual(STEPS,2600)
        self.assertEqual(PLANNED_STEPS,7800)
