"""Zero-dependency local HTTP server. Bind to loopback by default."""
import json
import os
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from engine import SearchIndex, career_agent
from llm import interpret
from evaluate import evaluate
from commands import interpret_offline

ROOT = Path(__file__).parent
INDEX = None

def get_index():
    global INDEX
    if INDEX is None:
        INDEX = SearchIndex(dense=os.environ.get('ROLE_RADAR_DENSE') == '1')
    return INDEX

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, kind='application/json; charset=utf-8'):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self'; script-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers(); self.wfile.write(data)
    def json_reply(self, status, obj):
        self.reply(status, json.dumps(obj).encode())
    def do_GET(self):
        paths = {'/':('index.html','text/html'), '/styles.css':('styles.css','text/css'), '/app.js':('app.js','text/javascript')}
        if self.path == '/api/evaluation':
            return self.json_reply(200, evaluate())
        if self.path == '/api/health':
            return self.json_reply(200, {'ok':True,'mode':get_index().mode,'llm':bool(os.getenv('LLM_API_KEY'))})
        if self.path not in paths:
            return self.json_reply(404, {'error':'Not found'})
        name, kind = paths[self.path]
        self.reply(200, (ROOT/'static'/name).read_bytes(), kind+'; charset=utf-8')
    def do_POST(self):
        if self.path != '/api/match':
            return self.json_reply(404, {'error':'Not found'})
        try:
            size = int(self.headers.get('Content-Length','0'))
            if not 0 < size <= 40000:
                return self.json_reply(413, {'error':'Request must be 1–40000 bytes'})
            data = json.loads(self.rfile.read(size))
            if not isinstance(data,dict): raise ValueError('Expected an object')
            profile, goal = data.get('profile',''), data.get('goal','')
            if not isinstance(profile,str) or not isinstance(goal,str) or not profile.strip() or len(profile)>12000 or len(goal)>1000:
                raise ValueError('Enter profile text (max 12000 characters) and goal (max 1000).')
            mode, level = data.get('mode','Any'), data.get('level','Intern')
            if mode not in ['Any','Remote','Hybrid','On-site'] or level not in ['Any','Intern','Full-time']:
                raise ValueError('Invalid filter')
            excluded, learning = data.get('excluded',[]), data.get('learning',[])
            if any(not isinstance(v,list) or len(v)>100 or not all(isinstance(x,str) for x in v) for v in (excluded,learning)):
                raise ValueError('Invalid selection')
            message = data.get('message','')
            if not isinstance(message,str) or len(message)>1000: raise ValueError('Invalid message')
            if message.strip():
                prefs={'goal':goal,'mode':mode,'level':level}
                agent = interpret if os.getenv('LLM_API_KEY') else interpret_offline
                self.json_reply(200, agent(message,prefs,lambda p: career_agent(get_index(),profile,p['goal'],p['mode'],p['level'],excluded,learning)))
            else:
                self.json_reply(200, career_agent(get_index(),profile,goal,mode,level,excluded,learning))
        except (ValueError, UnicodeError) as e:
            self.json_reply(400, {'error':str(e)})
        except Exception:
            self.json_reply(500, {'error':'Unable to complete search. Check the server configuration.'})
    def log_message(self, fmt, *args):
        pass  # Do not log profile text or request metadata in the demo.

if __name__ == '__main__':
    print('Initializing retrieval:', get_index().mode, flush=True)
    host, port = os.environ.get('HOST','127.0.0.1'), int(os.environ.get('PORT','8000'))
    print(f'CareerLens: http://{host}:{port}', flush=True)
    ThreadingHTTPServer((host,port),Handler).serve_forever()
