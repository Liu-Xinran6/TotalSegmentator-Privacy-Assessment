import hashlib, json, tempfile, unittest
from pathlib import Path
from noise_diagnostic_protocol import freeze_diagnostic_protocol

class ProtocolTest(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        p=self.root/'dataset_scaling_v1/protocols';p.mkdir(parents=True)
        (p/'split_n200_v1.json').write_text('{"synthetic": true}')
        self.hashes={'synthetic_scan':'synthetic_hash'}
        obj=dict(n_train=200,steps=2600,q=.01,denominator=2,C=1,delta=1e-5,
                 lr=.01,momentum=.99,lr_horizon_steps=7800,
                 validation_steps=[650,1300,1950,2600],
                 sigma=.885009765625,accounted_epsilon=4.257261,
                 input_sha256=self.hashes,
                 split_sha256=hashlib.sha256((p/'split_n200_v1.json').read_bytes()).hexdigest())
        (p/'training_n200_fixed_steps_v1.json').write_text(json.dumps(obj))
    def test_create_idempotent(self):
        first=freeze_diagnostic_protocol(self.root,self.hashes,.6,7.99,8.)
        self.assertEqual(first, freeze_diagnostic_protocol(self.root,self.hashes,.6,7.99,8.))
        p=self.root/'dataset_scaling_v1/protocols/training_n200_noise_diag_eps8_v1.json'
        self.assertTrue(p.exists())
        self.assertEqual(json.loads(p.read_text())['target_epsilon'],8.)
    def test_no_overwrite(self):
        freeze_diagnostic_protocol(self.root,self.hashes,.6,7.99,8.)
        with self.assertRaises(ValueError):
            freeze_diagnostic_protocol(self.root,self.hashes,.7,7.98,8.)
    def test_input_change_rejected(self):
        with self.assertRaises(ValueError):
            freeze_diagnostic_protocol(self.root,{'different':'hash'},.6,7.99,8.)
    def test_privacy_range_rejected(self):
        with self.assertRaises(ValueError):
            freeze_diagnostic_protocol(self.root,self.hashes,.6,9,8.)
        with self.assertRaises(ValueError):
            freeze_diagnostic_protocol(self.root,self.hashes,.6,7,30.)

if __name__=='__main__':unittest.main()
