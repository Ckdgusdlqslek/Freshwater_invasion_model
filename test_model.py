import unittest
import torch
from inference import predict
class TestReplicatorModel(unittest.TestCase):
    def test_simplex_and_support(self):
        out=predict([3,2]+[0]*169,[0]*15,[2,3])
        p=out["composition"]
        self.assertEqual(tuple(p.shape),(171,))
        self.assertTrue(torch.isfinite(p).all())
        self.assertAlmostEqual(p.sum().item(),1.,places=6)
        self.assertTrue((p[2:]==0).all())
        self.assertEqual(tuple(out["lambda"].shape),(171,171))
        self.assertTrue((out["lambda"].diag()==0).all())
        self.assertEqual(set(out["candidate_growth"]),{2,3})
    def test_invalid_inputs(self):
        for count,env,ids in [([0]*171,[0]*15,[]),([3,2]+[0]*169,[0]*15,[0]),([3,2]+[0]*169,[0]*14,[])]:
            with self.assertRaises(ValueError):predict(count,env,ids)
if __name__=="__main__":unittest.main()
