import unittest
from engine import SearchIndex, career_agent, cosine, vector
from llm import interpret
from commands import interpret_offline

class EngineTests(unittest.TestCase):
    def setUp(self): self.index=SearchIndex()
    def test_semantic_paraphrase(self):
        ranks=self.index.search('Python','ranking documents by meaning',level='Intern')
        self.assertIn('j02',[x['id'] for x in ranks[:3]])
    def test_filter_and_dismiss(self):
        r=self.index.search('Python','agents',mode='Remote',excluded=['j11'])
        self.assertTrue(r); self.assertTrue(all(j['mode']=='Remote' and j['id']!='j11' and j['level']=='Intern' for j in r))
    def test_hypothetical_is_not_evidence(self):
        r=self.index.search('Python','agents',learning=['RAG']); j=next(j for j in r if j['id']=='j01')
        self.assertIn('RAG',j['missing']); self.assertNotIn('RAG',j['matched']); self.assertGreater(j['hypothetical_score'],j['score'])
    def test_evidence_and_range(self):
        profile='Built APIs with Python.\nUsed SQL in a project.'
        for j in self.index.search(profile,'backend'):
            self.assertTrue(0<=j['score']<=100)
            for e in j['evidence']: self.assertIn(e['text'],profile)
    def test_empty(self):
        r=career_agent(SearchIndex([]),'Python','backend'); self.assertEqual(r['results'],[]); self.assertEqual(r['plan'],[])
    def test_application_kit_is_grounded(self):
        profile='Built a Python API. Wrote SQL queries.'
        result=career_agent(self.index,profile,'AI agents',learning=['RAG'])
        for job in result['results']:
            kit=job['application_kit']
            self.assertTrue(all(e in profile for e in kit['resume_excerpts']))
            self.assertEqual(kit['missing_skills'],job['missing'])
            self.assertFalse(any('RAG' in e for e in kit['resume_excerpts']))
    def test_offline_preferences(self):
        prefs={'goal':'backend','mode':'Any','level':'Intern'}
        result=interpret_offline('Remote only; focus on search engineering',prefs,lambda p:career_agent(self.index,'Python',**p))
        self.assertEqual(result['preferences'],{'goal':'search engineering','mode':'Remote','level':'Intern'})
        self.assertTrue(all(j['mode']=='Remote' for j in result['results']))
    def test_offline_ambiguous_preferences(self):
        prefs={'goal':'backend','mode':'Hybrid','level':'Intern'}
        result=interpret_offline('not remote only',prefs,lambda p:career_agent(self.index,'Python',**p))
        self.assertEqual(result['preferences'],prefs)
    def test_cosine(self): self.assertAlmostEqual(cosine(vector('Python'),vector('Python')),1)
    def test_llm_tools_mocked(self):
        replies=iter([{'role':'assistant','tool_calls':[{'id':'1','function':{'name':'update_preferences','arguments':'{"goal":"search by meaning","mode":"Remote","level":"Intern"}'}}]}, {'role':'assistant','tool_calls':[{'id':'2','function':{'name':'search_jobs','arguments':'{}'}}]}])
        r=interpret('remote only',{'goal':'backend','mode':'Any','level':'Intern'},lambda p:career_agent(self.index,'Python',**p),lambda m,t:next(replies))
        self.assertEqual(r['preferences']['mode'],'Remote'); self.assertTrue(all(j['mode']=='Remote' for j in r['results']))
    def test_llm_invalid_tool_args(self):
        response={'role':'assistant','tool_calls':[{'id':'1','function':{'name':'update_preferences','arguments':'{"goal":"x","mode":"bad","level":"Intern"}'}}]}
        r=interpret('x',{'goal':'backend','mode':'Any','level':'Intern'},lambda p:career_agent(self.index,'Python',**p),lambda m,t:response)
        self.assertEqual(r['preferences']['mode'],'Any')
if __name__=='__main__': unittest.main()
