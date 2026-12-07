import unittest
import numpy as np
from project import gp,clean,metrics,baseline
class LocalTests(unittest.TestCase):
 def test_gp(self):
  a=gp(np.random.default_rng(42),128); b=gp(np.random.default_rng(42),128)
  self.assertTrue(np.isfinite(a).all()); np.testing.assert_array_equal(a,b)
 def test_clean(self):
  self.assertIsNone(clean(np.ones(20))); self.assertIsNone(clean(np.full(150,np.nan))); self.assertEqual(len(clean(np.ones(5000))),4096)
 def test_metrics(self):
  x=np.arange(20); y=np.arange(20,25); s=np.tile(y,(20,1)); self.assertEqual(metrics(x,y,s,1),(0.,0.,110.,1.))
 def test_baselines(self):
  r=np.random.default_rng(42); x=np.sin(np.arange(120)*2*np.pi/12)+r.normal(0,.1,120)
  for name in ['naive','arima','ets']:
   s=baseline(name,x,8,12,r,20); self.assertEqual(s.shape,(20,8)); self.assertTrue(np.isfinite(s).all())
 def test_tokenizer_if_installed(self):
  try: import chronos
  except ImportError: self.skipTest('Chronos not installed')
  from project import tokenizer,encode
  _,t=tokenizer(); x=np.ones(128,dtype='float32'); y=np.full(64,2,dtype='float32'); ids,mask,labels=encode(t,x,y); self.assertEqual(len(ids),193); self.assertTrue((labels[:128]==-100).all()); self.assertEqual(int(ids[-1]),1)
if __name__=='__main__': unittest.main()
