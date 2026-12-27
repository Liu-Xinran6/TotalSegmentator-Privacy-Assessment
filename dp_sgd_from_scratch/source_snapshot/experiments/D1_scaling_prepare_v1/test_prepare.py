import unittest
from prepare_scaling import candidate_order, make_split
class Tests(unittest.TestCase):
    def test_order_and_exclusions(self):
        rows=[dict(image_id=f's{i}',split='train' if i<5 else 'test') for i in range(6)]
        full={x['image_id'] for x in rows}
        a=candidate_order(rows,{'s0'},full)
        self.assertEqual(set(a),{'s1','s2','s3','s4'})
        self.assertEqual(a,candidate_order(rows[::-1],{'s0'},full))
    def test_duplicate(self):
        r=dict(image_id='s1',split='train')
        with self.assertRaises(ValueError): candidate_order([r,r],set(),{'s1'})
    def test_missing(self):
        with self.assertRaises(ValueError): candidate_order([dict(image_id='s1',split='train')],{'s2'},{'s1'})
    def test_nested(self):
        m=[f's{i}' for i in range(51)];v=[f's{i}' for i in range(51,61)];t=[f's{i}' for i in range(61,102)];a=[f's{i}' for i in range(102,551)]
        small=make_split(m,v,t,a,200);large=make_split(m,v,t,a,500)
        self.assertEqual(small['members'],large['members'][:200]);self.assertEqual(len(large['members']),500)
        with self.assertRaises(ValueError): make_split(m,v,t,[v[0]]+a,200)
if __name__=='__main__': unittest.main()
