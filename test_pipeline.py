"""Fixtures test adapters and report logic, NOT pronunciation inference."""
import unittest
import numpy as np,pandas as pd
from pipeline import adapt_pronunciada,adapt_openpronounce,aligned_overlay,pitch_svg
class Test(unittest.TestCase):
    def test_pronunciada(self):
        d=adapt_pronunciada({'audio':{'issues':[]},'words':[{'text':'think','prob':.7,'start':0,'end':.5,'phones':[{'ipa':'θ','heard':'s','prob':.2,'start':0,'end':.1}]}]},1)
        self.assertTrue(d['reliable']);self.assertEqual(d['words'][0]['phones'][0]['heard'],'s');self.assertEqual(d['words'][0]['accept_prob'],.7)
        d=adapt_pronunciada({'audio':{'issues':['clipped'],'retry_recommended':True},'words':[]},1);self.assertFalse(d['reliable'])
    def test_openpronounce(self):
        raw={'reliable':True,'differences':{'alignment':{'reliable':True},'words':[{'word':'think','confidence':.8,'start':0,'end':.5,'mispronounced':True}]}}
        d=adapt_openpronounce(raw,1);self.assertAlmostEqual(d['words'][0]['accept_prob'],.2)
        d=adapt_openpronounce({'mode':'free','reliable':True,'words':[{'word':'think','confidence':.8,'unclear':True,'start':0,'end':.5}]},1);self.assertIsNone(d['words'][0]['accept_prob']);self.assertFalse(d['words'][0]['phones'])
    def test_overlay(self):
        t=np.arange(.01,1,.01); f=np.full(len(t),180.);f[20:25]=np.nan;fr=pd.DataFrame({'time_s':t,'f0_qc_hz':f}); w=[{'text':'think','interval':[0.,.5]},{'text':'now','interval':[.5,1.]}]
        self.assertIn('#117742',aligned_overlay(fr,0,1,w,fr,w));self.assertIsNone(aligned_overlay(fr,0,1,w,fr,[{'text':'different','interval':[0.,.5]}]));self.assertIn('Unvoiced',pitch_svg(fr,0,1,w))
if __name__=='__main__':unittest.main()
