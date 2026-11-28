import unittest
from model_inspector import normalize

class Contract(unittest.TestCase):
    def raw(self):
        return {'audio':{'issues':[]},'words':[{'text':'think','prob':.72,'start':0,'end':.5,'phones':[{'ipa':'θ','heard':'s','prob':.25,'start':.02,'end':.1}]}]}
    def test_read(self):
        d=normalize(self.raw(),'pronunciada',1,'Think!');self.assertEqual(d['words'][0]['display_score'],72)
    def test_mismatch(self):
        d=normalize(self.raw(),'pronunciada',1,'sink');self.assertIsNone(d['words'][0]['display_score'])
    def test_no_audio_quality(self):
        r=self.raw();del r['audio'];self.assertFalse(normalize(r,'pronunciada',1,'think')['display_eligible'])
    def test_parent_boundary(self):
        r=self.raw();r['words'][0]['phones'][0]['end']=.9;self.assertIsNone(normalize(r,'pronunciada',1,'think')['words'][0]['phones'][0]['interval'])
    def test_free(self):
        r={'mode':'free','reliable':True,'words':[{'word':'think','confidence':.8,'unclear':True,'start':0,'end':.5}]};self.assertIsNone(normalize(r,'openpronounce',1)['words'][0]['display_score'])
    def test_bad_alignment(self):
        r={'reliable':True,'differences':{'alignment':{'reliable':False},'words':[{'word':'think','confidence':.2,'start':0,'end':.5}]}};self.assertFalse(normalize(r,'openpronounce',1,'think')['display_eligible'])
