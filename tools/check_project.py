"""Run offline tests and persist an honest validation report."""
from datetime import datetime,timezone
import io
import faulthandler
import json
from pathlib import Path
import time
import unittest
import sys


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('derived/autonomous_validation.json'))
    p.add_argument('--verbose',action='store_true')
    a=p.parse_args();started=time.monotonic();stream=io.StringIO()
    suite=unittest.defaultTestLoader.discover('tests',pattern='test_*.py')
    def ids(suite):
        for test in suite:
            if isinstance(test,unittest.TestSuite):yield from ids(test)
            else:yield test.id()
    test_ids=list(ids(suite))
    class Progress:
        def write(self,value):stream.write(value);sys.stderr.write(value);sys.stderr.flush()
        def flush(self):stream.flush();sys.stderr.flush()
    if a.verbose:faulthandler.dump_traceback_later(90,repeat=False)
    result=unittest.TextTestRunner(stream=Progress() if a.verbose else stream,verbosity=2 if a.verbose else 1).run(suite)
    if a.verbose:faulthandler.cancel_dump_traceback_later()
    report=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),tests=result.testsRun,
                failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
                success=result.wasSuccessful(),elapsed_seconds=time.monotonic()-started,
                log=stream.getvalue(),gameplay_verified=False,cuda_execution_verified=False)
    report['cleanrl_execution_verified']=result.wasSuccessful() and any(
        name.endswith('test_upstream_training_all_interfaces') for name in test_ids)
    try:
        import torch
        report.update(torch_version=str(torch.__version__),cuda_available=torch.cuda.is_available())
        report['cuda_execution_verified']=torch.cuda.is_available() and result.wasSuccessful() and any(
            name.endswith('test_cuda_cleanrl_execution') for name in test_ids) and not any(
            'test_cuda_cleanrl_execution' in str(test) for test,_ in result.skipped)
    except ImportError:pass
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(stream.getvalue());print(a.output)
    raise SystemExit(not result.wasSuccessful())
