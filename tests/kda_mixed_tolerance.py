"""Call the original installed mixed_tolerance_bm comparator from plain Python.
No ATK task/runner, no locally invented tolerance or input mutation.
"""
import hashlib,inspect,json
from pathlib import Path
import torch

def comparator(case_file):
    from atk.configs.case_config import CaseConfig
    from atk.tasks.post_process import single_benchmark_compare as module
    cases=json.loads(Path(case_file).read_text(encoding='utf-8'))
    config=next(c for c in cases if c.get('id')==508) if any(c.get('id')==508 for c in cases) else cases[0]
    assert config['standard']['acc']=='mixed_tolerance_bm'
    instance=module.SingleBenchmarkAccuracyCompare(CaseConfig(**config))
    standard=instance.benchmark_standard
    receipt=dict(module=str(module.__file__),sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
                 compute_times=instance.case_config.compute_times,type=standard.type.value,
                 small_value=standard.small_value,
                 error_threshold={str(t):standard.get_error_thd(t) for t in (torch.bfloat16,torch.float32)},
                 error_balance_threshold={str(t):standard.get_eb_thd(t) for t in (torch.bfloat16,torch.float32)},
                 source_case_id=config['id'],standard=config['standard'])
    def compare(actual,golden,name):
        assert actual.device.type=='cpu' and golden.device.type=='cpu'
        assert actual.shape==golden.shape
        # CPU executor's published golden policy is FP64 calculation -> FP32 output.
        return instance.compute_accuracy_result(actual.contiguous().reshape(-1),golden.float().contiguous().reshape(-1),name).model_dump()
    return compare,receipt
