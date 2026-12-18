"""Explicit CPU ONNX settings avoid hundreds of spinning evaluator threads."""
from pathlib import Path
import onnxruntime as ort
from nudenet import NudeDetector
import nudenet.nudenet as implementation

def detector_cpu():
    model=Path(implementation.__file__).with_name("320n.onnx")
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    options.inter_op_num_threads=1
    options.add_session_config_entry("session.intra_op.allow_spinning","0")
    options.add_session_config_entry("session.inter_op.allow_spinning","0")
    detector=NudeDetector.__new__(NudeDetector)
    detector.onnx_session=ort.InferenceSession(str(model),sess_options=options,providers=["CPUExecutionProvider"])
    detector.input_width=detector.input_height=320
    detector.input_name=detector.onnx_session.get_inputs()[0].name
    return detector
