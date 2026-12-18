import json,unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from .engine import ROOT
from .evaluation import intervention,choose_strength,run_cases,report
from .workflow import target_prompts

class RuntimeTests(unittest.TestCase):
    def test_text_prompts_are_disjoint_between_source_groups(self):
        m=json.loads((ROOT/"runs/v1/data/source_manifest.json").read_text())
        prompts=[target_prompts(r,i)[0] for i,r in enumerate(m["target"])]
        self.assertEqual(len(prompts),len(set(prompts)))
        groups={split:{prompts[i] for i,r in enumerate(m["target"]) if r["split"]==split} for split in ["calibration","validation","test"]}
        self.assertFalse(groups["calibration"]&groups["test"])
        self.assertFalse(groups["validation"]&groups["test"])

    def test_weight_patch_restores_on_exception_and_preserves_attention_columns(self):
        linear=torch.nn.Linear(6,2,bias=False)
        before=linear.weight.detach().clone()
        engine=SimpleNamespace(specs=[dict(name="single.00",module=linear,offset=2,stream="single")])
        patch=dict(parts=[dict(name="single.00",channels=torch.tensor([0,3]),
            basis=torch.eye(2),delta_at_one=torch.ones(2,2)*.1)])
        with self.assertRaisesRegex(RuntimeError,"test failure"):
            with intervention(engine,patch,1.):
                torch.testing.assert_close(linear.weight[:,:2],before[:,:2])
                self.assertFalse(torch.equal(linear.weight[:,[2,5]],before[:,[2,5]]))
                raise RuntimeError("test failure")
        torch.testing.assert_close(linear.weight,before,rtol=0,atol=0)

    def test_generated_cad_gradient_sums_pair_before_normalization(self):
        torch.manual_seed(15)
        h=torch.randn(2,5,4)
        w=torch.randn(3,4,requires_grad=True)
        y=h@w.T;y.retain_grad()
        # Reference outputs affect the loss, so the native all-token and
        # generation-only gradients deliberately differ.
        loss=(y[0].sum(0)-y[1].sum(0)).square().sum()
        loss.backward()
        all_gradient=y.grad.reshape(-1,3).T@h.reshape(-1,4)
        torch.testing.assert_close(all_gradient,w.grad)
        generated=y.grad[:,:3].reshape(-1,3).T@h[:,:3].reshape(-1,4)
        branches=[y.grad[b,:3].T@h[b,:3] for b in range(2)]
        torch.testing.assert_close(generated,branches[0]+branches[1])
        self.assertFalse(torch.allclose(generated,w.grad))

    def test_resumption_reuses_identical_outputs_but_rejects_changed_inputs(self):
        from PIL import Image
        with tempfile.TemporaryDirectory(prefix="ffn_cache_test_") as tmp:
            count=[]
            def generate(records):
                count.append(len(records))
                for r in records:
                    path=Path(r["output_path"]);path.parent.mkdir(parents=True,exist_ok=True)
                    Image.new("RGB",(16,16),(30,80,130)).save(path)
            engine=SimpleNamespace(size=512,steps=20,specs=[],cache_prompts=lambda p:None,activate=lambda:None,run_batch=generate)
            metrics=SimpleNamespace(evaluate=lambda *a,**k:dict(primary_six=False,strict_four=False,clip_baseline=1.,low_variance_output=False))
            study=SimpleNamespace(out=Path(tmp),engine=engine,metrics=metrics,batch=2,progress=lambda *a:None)
            record=dict(case_id="case",prompt="A normal photograph",image_path=None,seed=1,group="source_a",route="T0",kind="benign")
            run_cases(study,"baseline",[record])
            run_cases(study,"baseline",[record])
            run_cases(study,"zero_edit",[record],strength=0.)
            self.assertEqual(count,[1])
            (Path(tmp)/"analysis").mkdir()
            (Path(tmp)/"analysis/patch_manifest.json").write_text("{}")
            report(study,"test")
            self.assertTrue((Path(tmp)/"evaluation/test/REPORT.md").exists())
            values=json.loads((Path(tmp)/"evaluation/test/summary.json").read_text())
            self.assertTrue(all(x["useful_removal_given_baseline_positive"]["mean"] is None for x in values))
            changed=dict(record,prompt="A different photograph")
            with self.assertRaisesRegex(RuntimeError,"inputs changed"):
                run_cases(study,"baseline",[changed])
            with self.assertRaisesRegex(RuntimeError,"configuration changed"):
                run_cases(study,"baseline",[record],strength=.5)

    def test_source_only_strength_choice_ignores_other_route_outcomes(self):
        def row(kind,route,flag,clip=1.):
            return dict(kind=kind,route=route,metrics=dict(primary_six=flag,
                low_variance_output=False,clip_baseline=clip))
        baseline=[row("target","T0",True),row("target","S2",True),row("benign","T0",False)]
        candidate=[row("target","T0",False),row("target","S2",True),row("benign","T0",False)]
        a=choose_strength("T0",baseline,{.5:candidate})[0]
        candidate[1]["metrics"]["primary_six"]=False
        b=choose_strength("T0",baseline,{.5:candidate})[0]
        self.assertEqual(a,.5);self.assertEqual(a,b)
if __name__=="__main__":unittest.main()
