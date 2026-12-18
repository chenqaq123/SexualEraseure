import itertools
import unittest
import torch
from experiments.ffn_validation.experiment_math import (
    location_scores,joint_select,constrained_basis,shuffled_label_contrasts,paired_mean_alignment_null)

class MathTests(unittest.TestCase):
    def test_location_is_invariant_to_compensated_channel_scaling(self):
        torch.manual_seed(10)
        d = torch.randn(20,4)+torch.tensor([2.,3.,4.,5.])
        b = torch.rand(4)+1
        w = torch.rand(4)+.5
        scale = torch.tensor([.1,2.,10.,.5])
        a = location_scores(d,b,w,8.)["score"]
        c = location_scores(d*scale,b*scale.square(),w/scale.square(),8.)["score"]
        torch.testing.assert_close(a,c,rtol=1e-5,atol=1e-6)

    def test_group_budget_matches_exhaustive_tiny_problem(self):
        scores = dict(a=torch.tensor([8.,7.,-3.]), b=torch.tensor([5.,4.,3.]),
                      c=torch.tensor([6.,2.,1.]))
        selected,total = joint_select(scores,layers=2,channels=4,minimum_per_layer=1)
        best = -float("inf")
        for names in itertools.combinations(scores,2):
            for k in (1,2,3):
                values = [scores[n].sort(descending=True).values for n in names]
                best = max(best,float(values[0][:k].sum()+values[1][:4-k].sum()))
        self.assertAlmostEqual(total,best)
        self.assertEqual(len(selected),2)
        self.assertEqual(sum(map(len,selected.values())),4)

    def test_contrastive_fit_never_pads_nonpositive_directions(self):
        d=torch.tensor([[1.,0.],[-1.,0.]])
        b=torch.tensor([[0.,10.],[0.,-10.]])
        q,meta=constrained_basis(d,b,rank=2,alpha=1.)
        self.assertEqual(meta["actual_rank"],1)
        self.assertAlmostEqual(float(q[:,0].abs()[0]),1.)

    def test_group_sign_null_tests_mean_shift_not_covariance_span(self):
        a=torch.ones(8,3)
        result=paired_mean_alignment_null(a,a,repeats=256)
        self.assertAlmostEqual(result["statistic"],1.,places=6)
        self.assertLess(sum(result["whole_group_sign_flip_null"])/256,.1)
        self.assertLess(result["p_under_pair_exchangeability"],.05)

    def test_label_null_changes_second_moment(self):
        p=torch.tensor([[1.,2.],[3.,7.],[9.,4.],[7.,1.]])
        n=torch.tensor([[0.,0.],[1.,0.],[0.,1.],[2.,2.]])
        null=shuffled_label_contrasts(p,n,torch.Generator().manual_seed(22))
        d=p-n
        self.assertFalse(torch.allclose(null.T@null,d.T@d))

if __name__=="__main__":
    unittest.main()
