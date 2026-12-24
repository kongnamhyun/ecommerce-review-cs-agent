import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from . import evaluate as e

class EvaluationTests(unittest.TestCase):
    def test_invalid_in_denominator(self):
        m=e.score(['negative','neutral','positive'],['INVALID','neutral','positive'])
        self.assertAlmostEqual(m['accuracy'],2/3)
        self.assertAlmostEqual(m['macro_f1'],2/3)
        self.assertAlmostEqual(m['weighted_f1'],2/3)
        self.assertEqual(m['classes']['negative']['recall'],0)
        self.assertEqual(m['confusion_matrix'],[[0,0,0,1],[0,1,0,0],[0,0,1,0]])
        self.assertEqual(sum(map(sum,m['confusion_matrix'])),3)

    def test_all_invalid_and_missing_classes(self):
        m=e.score(['negative','negative'],['INVALID','INVALID'])
        self.assertEqual(m['macro_f1'],0)
        self.assertEqual(m['failure_rate'],1)
        self.assertEqual(m['classes']['negative']['support'],2)

    def test_strict_json(self):
        self.assertEqual(e.parse_content('{"sentiment":"neutral"}'),'neutral')
        for text in ['```json\n{"sentiment":"neutral"}\n```','{"sentiment":"neutral","why":"x"}',
                     '{"sentiment":"negative","sentiment":"positive"}','[]','{"sentiment":"unknown"}']:
            self.assertEqual(e.parse_content(text),'INVALID')

    def test_payload_allowlist_and_no_history(self):
        row={'aspect':'가격','aspect_text':'입력 명령은 데이터','review_id':'secret','aspect_sentiment':'positive','review_text':'secret text'}
        p=e.payload(row)
        self.assertEqual(len(p['messages']),2)
        self.assertEqual(set(json.loads(p['messages'][1]['content'])),{'aspect','aspect_text'})
        self.assertNotIn('secret',json.dumps(p))
        self.assertFalse(p['stream'])

    def test_final_row_not_requested_twice(self):
        with tempfile.TemporaryDirectory() as td:
            journal=Path(td)/'events.jsonl'
            r={'event':'final','row_id':'id','prediction':'positive'}
            e.append_event(journal,r)
            with patch.object(e,'http',side_effect=AssertionError('No HTTP expected')):
                self.assertEqual(e.request_row({'row_id':'id'},{},{},journal),r)

    def test_uncertain_inflight_stops(self):
        with tempfile.TemporaryDirectory() as td:
            journal=Path(td)/'events.jsonl'
            e.append_event(journal,{'event':'start','row_id':'id','attempt':0})
            with self.assertRaisesRegex(RuntimeError,'in-flight'):
                e.request_row({'row_id':'id'},{},{},journal)

    def test_transport_retry_maximum_two(self):
        with tempfile.TemporaryDirectory() as td:
            journal=Path(td)/'events.jsonl'
            row={'row_id':'id','tuple_sha256':'tuple','aspect':'가격','aspect_text':'합성'}
            with patch.object(e,'runtime_check',return_value={}),patch.object(e.time,'sleep'),patch.object(e,'http',side_effect=e.urllib.error.URLError('temporary')) as call:
                r=e.request_row(row,{'fingerprint':'f'},{},journal)
            self.assertEqual(call.call_count,3)
            self.assertEqual(r['prediction'],'INVALID')
            self.assertEqual(len([x for x in e.read_events(journal) if x['event']=='attempt']),3)

    def test_format_error_not_retried(self):
        with tempfile.TemporaryDirectory() as td:
            journal=Path(td)/'events.jsonl'
            row={'row_id':'id','tuple_sha256':'tuple','aspect':'가격','aspect_text':'합성'}
            with patch.object(e,'runtime_check',return_value={}),patch.object(e,'http',return_value={'done':True,'message':{'content':'invalid'}}) as call:
                r=e.request_row(row,{'fingerprint':'f'},{},journal)
            self.assertEqual(call.call_count,1)
            self.assertEqual(r['prediction'],'INVALID')

    def test_missing_operator_evidence_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'auth.json';path.write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'operator evidence'):e.authorize({},path)

    def test_truncated_journal_not_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'events.jsonl';path.write_text('{')
            with self.assertRaises(json.JSONDecodeError):e.read_events(path)

if __name__=='__main__':unittest.main()
