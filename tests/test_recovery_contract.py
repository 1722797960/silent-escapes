import csv,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from generation_common import freeze_run_spec,load_manifest
from batch_selection import select_batch
class RecoveryContract(unittest.TestCase):
 def test_same_source_stream(self):
  path=Path('data/prompts/extension_manifest.csv')
  selected=[]
  with patch.dict(os.environ,SE_BATCH_IDS='data/metadata/first_batch.txt'):
   for g in ['sdxl','pixart_alpha']:
    cal=load_manifest(path,g,'calibration')
    self.assertEqual(len(cal),100)
    self.assertEqual(len(load_manifest(path,g,'locked_test')),200)
    batch=select_batch(cal)
    self.assertEqual(len(batch),10)
    selected.extend(r['source_id'] for r in batch)
  self.assertEqual(len(set(selected)),20)
  self.assertTrue({'v54_pixart_alpha_0053','v54_pixart_alpha_0061'}<=set(selected))
 def test_frozen_parameters(self):
  with tempfile.TemporaryDirectory() as d:
   spec=dict(stage='sdxl_generation',split='calibration',selected_rows=10,num_shards=1,config_sha256='a',manifest_sha256='b')
   freeze_run_spec(Path(d),spec)
   freeze_run_spec(Path(d),dict(spec,selected_rows=100,num_shards=2))
   with self.assertRaises(RuntimeError):freeze_run_spec(Path(d),dict(spec,config_sha256='other'))
   with self.assertRaises(RuntimeError):freeze_run_spec(Path(d),dict(spec,manifest_sha256='other'))
 def test_calibration_sensitivity(self):
  with Path('data/prompts/extension_manifest.csv').open(encoding='utf-8', newline='') as f:cal={x['source_id'] for x in csv.DictReader(f) if x['split']=='calibration'}
  keep=set(Path('data/metadata/calibration_without_overlap.txt').read_text().splitlines())
  self.assertEqual(len(keep),198)
  self.assertEqual(cal-keep,{'v54_pixart_alpha_0053','v54_pixart_alpha_0061'})
  self.assertTrue(keep<=cal)
