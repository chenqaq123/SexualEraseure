"""Synthetic integration checks; these are never reported as experimental results."""
import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from . import analysis

class AnalysisPipelineTests(unittest.TestCase):
    def test_all_analysis_arms_use_same_budget_and_actual_sample_count(self):
        torch.set_num_threads(2);torch.manual_seed(8)
        specs=[];arrays={};benign={};cad={}
        for i in range(6):
            n=f"double.{i:02d}"
            specs.append(dict(name=n,path=n,offset=0,stream="image",module=torch.nn.Linear(64,16)))
            arrays[n]={}
            for route in analysis.ROUTES:
                neg=torch.randn(16,2,3,64)*.1
                pos=neg+torch.randn_like(neg)*.2+torch.linspace(.01,1,64)
                arrays[n][route]=dict(positive=pos,negative=neg,trajectory_difference=(pos-neg)[:8])
            benign[n]=dict(means=torch.randn(48,64)*.1,second=torch.ones(64)*.01)
            cad[n]=torch.randn(64)
            if i==5:
                with torch.no_grad():specs[-1]["module"].weight.zero_()
                cad[n].zero_()
        with tempfile.TemporaryDirectory(prefix="ffn_synthetic_") as tmp:
            study=SimpleNamespace(out=Path(tmp),engine=SimpleNamespace(specs=specs,activate=lambda:None),
                manifest=dict(target=[dict(split="calibration") for _ in range(16)]),progress=lambda *a,**k:None)
            with patch.object(analysis,"collect_arrays",return_value=(arrays,cad,benign)),patch.object(analysis,"NULL_REPEATS",2):
                analysis.analyze(study)
            arms=torch.load(Path(tmp)/"analysis/patches.pt",weights_only=True)
            self.assertGreaterEqual(len(arms),10)
            for name,arm in arms.items():
                self.assertEqual(arm["total_channels"],256,name)
                self.assertEqual(len(arm["parts"]),4,name)
                self.assertEqual(arm["calibration_groups"],16,name)
                self.assertEqual(arm["actual_total_rank"],8,name)
            self.assertTrue((Path(tmp)/"analysis/output_subspace_overlap.png").exists())
if __name__=="__main__":unittest.main()
