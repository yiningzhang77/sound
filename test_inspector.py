import unittest
from inspector import edit, groups, jsdata
class InspectorTests(unittest.TestCase):
 def test_edits(self):
  n, ops=edit(['SH','IY'],['S','IY']); self.assertEqual(n,1); self.assertEqual(ops[0]['kind'],'substitution candidate')
 def test_groups(self):
  w=[{'start':0,'end':.2},{'start':.3,'end':.5},{'start':2,'end':2.2}]; self.assertEqual([len(x) for x in groups(w)],[2,1])
 def test_script_escape(self):
  self.assertNotIn('<',jsdata({'text':'</script>'}))
