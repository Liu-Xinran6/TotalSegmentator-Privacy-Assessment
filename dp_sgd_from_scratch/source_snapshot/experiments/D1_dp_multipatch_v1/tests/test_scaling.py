import tempfile, unittest, json, hashlib
from pathlib import Path
from unittest.mock import patch
import torch
from train_dp import run_steps
from scaling_protocol import expanded_partitions, freeze_run_protocol

class ScalingTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name); self.scale=self.root/'scratch'
        self.m=[f's{i}' for i in range(51)]
        self.v=[f's{i}' for i in range(51,61)]
        self.t=[f's{i}' for i in range(61,102)]
        self.order=[f's{i}' for i in range(102,1086)]
        p=self.root/'dataset_scaling_v1/protocols'; p.mkdir(parents=True)
        self.split=p/'split_n200_v1.json'
        self.write(self.split,dict(n_train=200,members=self.m+self.order[:149],validation_ids=self.v,mia_test_nonmember_ids=self.t))
        self.write(p/'candidate_order_v1.json',dict(ordered_ids=self.order))
        original=self.root/'bundle/preprocessed'; original.mkdir(parents=True)
        for i in self.m+self.v: (original/f'{i}.npz').write_bytes(i.encode())
        self.extra=self.scale/'preprocessed/scaling_v1'; self.extra.mkdir(parents=True)
        records=[]
        for i in self.order[:149]:
            (self.extra/f'{i}.npz').write_bytes(i.encode())
            records.append(dict(id=i,status='accepted',sha256=hashlib.sha256(i.encode()).hexdigest()))
        self.write(self.extra/'journal.json',records)
    def write(self,p,obj): p.write_text(json.dumps(obj))
    def check(self): return expanded_partitions(self.root,self.scale,self.m,self.v,self.t)
    def test_valid_and_frozen_hashes(self):
        m,v,paths,hashes=self.check(); self.assertEqual((len(m),len(v),len(paths)),(200,10,210))
        a=freeze_run_protocol(self.root,hashes,.885,4.25)
        self.assertEqual(a,freeze_run_protocol(self.root,hashes,.885,4.25))
        with self.assertRaises(ValueError): freeze_run_protocol(self.root,hashes,.9,4.25)
    def test_tampered_scan_rejected(self):
        (self.extra/f'{self.order[0]}.npz').write_bytes(b'changed')
        with self.assertRaises(ValueError): self.check()
    def test_overlap_rejected(self):
        data=json.loads(self.split.read_text()); data['members'][-1]=self.t[0]; self.write(self.split,data)
        with self.assertRaises(ValueError): self.check()
    def test_q_propagates_to_sampling_and_accountant(self):
        model=torch.nn.Linear(1,1); opt=torch.optim.SGD(model.parameters(),lr=.01)
        with patch('train_dp.sample_poisson',return_value=[]) as sample, patch('train_dp.private_step') as step:
            run_steps(model,opt,None,200,1,0,None,None,None,planned_steps=7800,sample_rate=.01)
            sample.assert_called_once_with(200,.01,None)
            self.assertEqual(step.call_args.kwargs['sample_rate'],.01)
            self.assertEqual(step.call_args.kwargs['expected_batch_size'],2.)
