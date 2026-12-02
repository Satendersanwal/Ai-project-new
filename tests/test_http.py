import json
import threading
import unittest
import urllib.request
import urllib.error
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from app import Handler, get_index


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        get_index()
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f'http://127.0.0.1:{cls.server.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as r:
            return r.read()

    def post(self, payload):
        request = urllib.request.Request(self.base + '/api/match', data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request, timeout=5) as r:
            return json.load(r)

    def test_health_and_frontend(self):
        self.assertTrue(json.loads(self.get('/api/health'))['ok'])
        self.assertIn(b'CareerLens', self.get('/'))
        self.assertIn(b'fetch', self.get('/app.js'))

    def test_search_and_evidence(self):
        result = self.post({'profile':'Built Python APIs. Used SQL.', 'goal':'semantic search', 'mode':'Remote'})
        self.assertTrue(result['results'])
        self.assertTrue(all(j['mode']=='Remote' and 'application_kit' in j for j in result['results']))

    def test_offline_agent_http(self):
        with patch.dict('os.environ', {'LLM_API_KEY':''}):
            result = self.post({'profile':'Python', 'message':'remote only; focus on search engineering'})
        self.assertEqual(result['preferences']['mode'], 'Remote')
        self.assertEqual(result['trace'][0]['tool'], 'offline_preference_parser')

    def test_invalid_inputs(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post({'profile':'Python', 'mode':'invalid'})
        self.assertEqual(ctx.exception.code,400)

    def test_evaluation(self):
        report = json.loads(self.get('/api/evaluation'))
        self.assertEqual(len(report['cases']),8)
        self.assertGreaterEqual(report['retrieval']['recall_at_3'],report['keyword']['recall_at_3'])
