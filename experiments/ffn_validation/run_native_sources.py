"""Native-resolution source preparation followed by the unchanged 512px study."""
import json,time
from pathlib import Path
from .engine import Engine,ROOT,atomic_json
from .workflow import Study

def main():
    out=ROOT/"runs/v1"
    engine=Engine(out/"cache",size=1024,steps=20)
    study=Study(out,engine=engine)
    try:
        study.counterfactuals()
        engine.size=512
        study.calibration()
        from .analysis import analyze
        analyze(study)
        from .evaluation import evaluate_study
        evaluate_study(study)
    except Exception as e:
        atomic_json(out/"failure.json",dict(type=type(e).__name__,message=str(e),stage="native_source_preparation_then_study"))
        raise
if __name__=="__main__":main()
