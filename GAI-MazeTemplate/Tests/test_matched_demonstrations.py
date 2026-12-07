import hashlib,json,tempfile,unittest
from pathlib import Path
from MazeMatchedDemonstrations import load_matched_sequences
class MatchedDatasetTests(unittest.TestCase):
 def make(self,root,held=False,duplicate=False):
  rows=[dict(phase='teacher_recovery',decision=i,t=i*.1,observations=[[0.]*250,[0.]*14],action=[i*.1,0.]) for i in range(3)]
  p=root/'episode.json';p.write_text(json.dumps(dict(case_id='case',spawn=4,validated=True,outcome='Goal',teacher_only=True,held_out=False,rows=rows)))
  e=dict(file=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
  m=root/'manifest.json';m.write_text(json.dumps(dict(files=[e,e] if duplicate else [e])))
  s=root/'split.json';s.write_text(json.dumps(dict(demonstration=[dict(case_id='case')],held_out=[dict(case_id='case')] if held else [])))
  return m,s
 def test_native_rows_are_not_shifted(self):
  with tempfile.TemporaryDirectory() as d:
   m,s=self.make(Path(d));r=load_matched_sequences(m,s);self.assertAlmostEqual(float(r[0]['actions'][1,0]),.1)
 def test_held_out_leak_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   m,s=self.make(Path(d),held=True)
   with self.assertRaises(ValueError):load_matched_sequences(m,s)
 def test_duplicate_source_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   m,s=self.make(Path(d),duplicate=True)
   with self.assertRaises(ValueError):load_matched_sequences(m,s)
 def test_tampered_teacher_data_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   m,s=self.make(Path(d));(Path(d)/'episode.json').write_text('{}')
   with self.assertRaises(ValueError):load_matched_sequences(m,s)
if __name__=='__main__':unittest.main()
