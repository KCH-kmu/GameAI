import unittest,json,tempfile,hashlib
from pathlib import Path
from MazePolicyRecoveryData import load_policy_recovery_sequences

class PolicyRecoveryDataTests(unittest.TestCase):
 def fixture(self,root):
  split=dict(training=[],development=[],sealed_final=[],existing20_excluded_from_training=[]);files=[]
  for s in [2,4,5,6]:
   key=f'train{s}';case=root/f'case{s}.json';case.write_text('{}')
   split['training'].append(dict(case_id=key,source_episode=key,file=str(case),sha256=hashlib.sha256(case.read_bytes()).hexdigest()))
   rows=[dict(observations=[[0.]*250,[0.]*14],action=[.1,.2],phase='teacher_recovery',decision=i,t=i*.1) for i in range(2)]
   r=dict(case_id=key,source_episode=key,spawn=s,validated=True,outcome='Goal',teacher_only=True,partition='training',rows=rows)
   p=root/f'teacher{s}.json';p.write_text(json.dumps(r));files.append(dict(file=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
  m=root/'manifest.json';m.write_text(json.dumps(dict(files=files)));p=root/'split.json';p.write_text(json.dumps(split));return m,p,split
 def test_training_only_sequences_load(self):
  with tempfile.TemporaryDirectory() as folder:
   m,p,_=self.fixture(Path(folder));self.assertEqual(len(load_policy_recovery_sequences(m,p)),4)
 def test_episode_reserved_for_final_cannot_enter_training(self):
  with tempfile.TemporaryDirectory() as folder:
   m,p,s=self.fixture(Path(folder));s['sealed_final'].append(dict(source_episode='train2'));p.write_text(json.dumps(s))
   with self.assertRaises(ValueError):load_policy_recovery_sequences(m,p)
 def test_development_episode_cannot_enter_training(self):
  with tempfile.TemporaryDirectory() as folder:
   m,p,s=self.fixture(Path(folder));s['development'].append(dict(source_episode='train5'));p.write_text(json.dumps(s))
   with self.assertRaises(ValueError):load_policy_recovery_sequences(m,p)
 def test_modified_teacher_is_rejected(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);m,p,_=self.fixture(root);(root/'teacher4.json').write_text('{}')
   with self.assertRaises(ValueError):load_policy_recovery_sequences(m,p)

if __name__=='__main__':unittest.main()
