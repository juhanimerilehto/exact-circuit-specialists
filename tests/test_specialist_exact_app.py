import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from model import specialist_exact_app as app

PROMPT='Begin with 2 qubits in zero. Prepare independent real factors cos(t/2)|0> + sin(t/2)|1>. Angles in radians: q0=0.600000; q1=-0.700000.'
CIRCUIT='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nry(0.6) q[0];\nry(-0.7) q[1];\n'


class ExactAppTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory=Path(self.tmp.name)
        self.output=self.directory/'output'
        self.requests=[dict(id='case',prompt=PROMPT)]

    def invoke(self,callback,requests=None,seconds=15):
        with patch.object(app,'execute_worker',callback):
            return app.run_batch(app.ROOT,requests or self.requests,self.output,self.directory,seconds)

    @staticmethod
    def receipt(raw=CIRCUIT, finish='eos', attempt=1):
        def fake(bundle,output,lock_root,deadline):
            directory=output/'internal'
            directory.mkdir()
            (directory/'REAL-first.jsonl').write_text(json.dumps(dict(id='case',circuit=raw,
                    finish_reason=finish,attempt=attempt))+'\n',encoding='utf-8')
            return dict(forced_deadline_termination=False,exit_code=0,both_exited=True,completed_at=0)
        return fake

    def test_exact_delivery_and_off_contract_hold(self):
        rows=self.invoke(self.receipt(),[*self.requests,dict(id='other',prompt=PROMPT+' Then measure q0.')])
        self.assertEqual(rows,[dict(id='case',status='verified',circuit=CIRCUIT),
                               dict(id='other',status='request_outside_verified_contract')])
        self.assertEqual(app.read(self.output/'results.json'),rows)

    def test_wrong_angle_is_withheld(self):
        rows=self.invoke(self.receipt(CIRCUIT.replace('0.6','0.61')))
        self.assertEqual(rows[0]['status'],'first_circuit_failed_verification')
        self.assertNotIn('circuit',rows[0])

    def test_missing_eos_is_withheld(self):
        self.assertEqual(self.invoke(self.receipt(finish='token_budget')),[dict(id='case',status='incomplete_first_response')])

    def test_malformed_first_receipt_is_withheld(self):
        self.assertEqual(self.invoke(self.receipt(attempt=2)),[dict(id='case',status='inference_unavailable')])

    def test_missing_worker_is_withheld(self):
        with patch.object(app,'execute_worker',side_effect=OSError):
            rows=app.run_batch(app.ROOT,self.requests,self.output,self.directory,10)
        self.assertEqual(rows,[dict(id='case',status='inference_unavailable')])

    def test_verifier_error_is_withheld(self):
        with patch.object(app,'verify_first_circuit',side_effect=RuntimeError):
            rows=self.invoke(self.receipt())
        self.assertEqual(rows,[dict(id='case',status='verification_unavailable')])

    def test_nonexact_batch_uses_no_worker(self):
        with patch.object(app,'execute_worker',side_effect=AssertionError):
            rows=app.run_batch(app.ROOT,[dict(id='no',prompt='Prepare a Bell state.')],self.output,self.directory,10)
        self.assertEqual(rows,[dict(id='no',status='request_outside_verified_contract')])

    def test_real_worker_deadline_kills_process_and_withholds(self):
        def blocked(bundle,output,lock_root,deadline):
            directory=output/'internal'
            marker=directory/'process-identity.json'
            code=('import os,sys,time; from pathlib import Path; from model.baseline import join_job; '
                  'join_job(os.environ["QCM_ENTANGLED_JOB"]); Path(sys.argv[1]).touch(); time.sleep(30)')
            return app.supervise_one([sys.executable,'-B','-c',code,str(marker)],directory,deadline,
                                     marker=marker,grace=0,cwd=app.ROOT)
        self.assertEqual(self.invoke(blocked,seconds=6),[dict(id='case',status='inference_timeout')])
        evidence=app.read(self.output/'internal/process-exit.json')
        self.assertTrue(evidence['forced_deadline_termination'] and evidence['both_exited'])

    def test_existing_destination_rejected(self):
        self.output.mkdir()
        self.assertRaises(FileExistsError,self.invoke,self.receipt())

    def test_duplicate_input_key_and_id_rejected(self):
        path=self.directory/'requests.jsonl'
        path.write_text('{"id":"a","id":"b","prompt":"state"}\n',encoding='utf-8')
        self.assertRaises(ValueError,app.read_requests,path)
        path.write_text((json.dumps(self.requests[0])+'\n')*2,encoding='utf-8')
        self.assertRaises(ValueError,app.read_requests,path)


if __name__=='__main__':
    unittest.main()
