"""Candidate-side retrieval, evidence-based ranking, and a bounded tool-using agent."""
import json
import re
import math
import os
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent
JOBS = json.loads((ROOT / 'jobs.json').read_text())
CONCEPTS = {
    'Python': ['python'], 'FastAPI': ['fastapi'], 'RAG': ['rag', 'retrieval augmented generation', 'retrieval-augmented generation', 'retrieve knowledge', 'grounded generation'],
    'AI agents': ['ai agents', 'ai agent', 'tool-using', 'tool using', 'call tools', 'autonomous assistants', 'autonomous tool', 'copilots', 'agentic'],
    'vector search': ['vector search', 'vector retrieval', 'semantic search', 'search by meaning', 'ranking documents by meaning', 'semantic similarity', 'dense retrieval'],
    'embeddings': ['embeddings', 'embedding', 'dense vectors', 'sentence vectors', 'vector representations'],
    'SQL': ['sql', 'postgresql', 'mysql', 'relational data'], 'evaluation': ['evaluation', 'evaluate', 'retrieval quality', 'assess', 'relevance metrics'],
    'React': ['react', 'react.js', 'reactjs'], 'Node.js': ['node.js', 'nodejs', 'node'], 'TypeScript': ['typescript'], 'MongoDB': ['mongodb', 'mongo'],
    'REST': ['rest', 'restful', 'apis', 'api', 'application programming interfaces'], 'Docker': ['docker', 'containerized', 'containers'], 'PyTorch': ['pytorch'],
    'recommendation systems': ['recommendation systems', 'recommendations', 'job matching', 'recommender', 'matching jobs'],
    'testing': ['testing', 'tests', 'pytest', 'unit tests', 'automated tests'], 'CSS': ['css'], 'data pipelines': ['data pipelines', 'etl', 'event streams'], 'NLP': ['nlp', 'natural language processing', 'language model'],
}

def contains(text, phrase):
    return re.search(r'(?<![\w])' + re.escape(phrase) + r'(?![\w])', text, re.I) is not None

def concepts(text):
    return {key for key, aliases in CONCEPTS.items() if any(contains(text, a) for a in aliases)}

def vector(text):
    terms = Counter(re.findall(r'[a-z][a-z0-9+#.]{1,}', text.lower()))
    stop = set('the a an and with for to by of in on is that as at be it from or are i want build work using'.split())
    v = {k: 1 + math.log(n) for k, n in terms.items() if k not in stop}
    v.update({'concept:' + k: 3.0 for k in concepts(text)})
    return v

def cosine(a, b):
    norm = math.sqrt(sum(x*x for x in a.values()) * sum(x*x for x in b.values()))
    return sum(a[k]*b.get(k, 0) for k in a) / norm if norm else 0.0

def job_text(job):
    return job['title'] + ' ' + job['description'] + ' ' + ' '.join(job['skills'])

class SearchIndex:
    def __init__(self, jobs=JOBS, dense=False):
        self.jobs = jobs
        self.vectors = [vector(job_text(j)) for j in jobs]
        self.model = None
        if dense:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', trust_remote_code=False)
            self.embeddings = self.model.encode([job_text(j) for j in jobs], normalize_embeddings=True)
    @property
    def mode(self):
        return 'MiniLM dense + concept hybrid' if self.model else 'Concept-aware sparse retrieval'
    def similarities(self, query):
        query_vector = vector(query)
        sparse = [cosine(query_vector, v) for v in self.vectors]
        if not self.model or not query.strip():
            return sparse
        dense = self.embeddings @ self.model.encode(query, normalize_embeddings=True)
        return [0.65 * max(0, float(d)) + 0.35 * s for d, s in zip(dense, sparse)]
    def search(self, profile, goal, mode='Any', level='Intern', excluded=(), learning=()):
        lines = [line.strip() for line in re.split(r'\n+|(?<=[.!?])\s+', profile) if line.strip()]
        # Evidence never comes from the job description or the user's hypothetical skills.
        proof = {}
        for line in lines:
            for skill in concepts(line):
                proof.setdefault(skill, line)
        future = set(learning) & set(CONCEPTS)
        ps, qs = self.similarities(profile), self.similarities(goal)
        ranked = []
        for j, p, q in zip(self.jobs, ps, qs):
            if (mode != 'Any' and j['mode'] != mode) or (level != 'Any' and j['level'] != level) or j['id'] in excluded:
                continue
            required = set(j['skills']); matched = required & proof.keys(); missing = required - matched
            coverage = len(matched)/len(required)
            # Goal + profile relevance + explicitly evidenced skill coverage.
            goal_score = q if goal.strip() else p
            score = 100 * (.35*p + .30*goal_score + .35*coverage)
            gain = 35 * len(missing & future)/len(required)
            ranked.append({**j, 'score':round(score, 1), 'hypothetical_score':round(score+gain, 1), 'components':{'profile':round(p*100,1),'goal':round(goal_score*100,1),'coverage':round(coverage*100,1)}, 'matched':sorted(matched), 'missing':sorted(missing), 'evidence':[{'skill':s,'text':proof[s][:300]} for s in sorted(matched)]})
        return sorted(ranked, key=lambda j: (-j['hypothetical_score'] if future else -j['score'], j['id']))

LEARNING = {
 'embeddings':'Encode ten job descriptions and compare cosine similarity.', 'vector search':'Build top-k retrieval and evaluate Recall@3.', 'AI agents':'Implement a bounded tool loop with a stop condition and trace.', 'RAG':'Build a retriever and generate answers citing retrieved passages.', 'evaluation':'Create labeled queries and measure Recall@3 and MRR.', 'FastAPI':'Build a typed request endpoint and write integration tests.', 'SQL':'Create a normalized schema and query it with joins.', 'React':'Build a component with loading, error and empty states.', 'Python':'Implement and test a small data processing CLI.'
}

def application_kit(job):
    """Extractive resume tailoring: select real candidate text, never invent claims."""
    bullets = list(dict.fromkeys(e['text'] for e in job['evidence']))
    return {
        'job_id': job['id'], 'title': job['title'],
        'resume_excerpts': bullets,
        'missing_skills': job['missing'],
        'interview_questions': [f"Describe a project where you used {s}. What tradeoffs did you make?" for s in job['matched'][:3]],
        'disclaimer': 'Only excerpts from your profile are included. Verify context before using them; missing skills are not added as claims.'
    }

def career_agent(index, profile, goal, mode='Any', level='Intern', excluded=(), learning=()):
    """A deterministic, inspectable agent: tool selection depends on retrieved evidence.
    No LLM, network requests, or applications are sent. The loop has a fixed tool budget.
    """
    trace = [{'tool':'extract_profile','detail':f'Found {len(concepts(profile))} recognized skill concepts in the supplied profile.'}]
    results = index.search(profile, goal, mode, level, excluded, learning)
    trace.append({'tool':'retrieve_and_rank','detail':f'{len(results)} eligible demo jobs ranked with {index.mode}.'})
    if not results:
        trace.append({'tool':'inspect_constraints','detail':'No eligible jobs; keep preferences intact and suggest changing filters.'})
        return {'results':[], 'trace':trace, 'plan':[], 'message':'No jobs satisfy these filters. Try a different work mode or restore dismissed jobs.', 'mode':index.mode}
    for job in results:
        job['application_kit'] = application_kit(job)
    top = results[:3]
    trace.append({'tool':'audit_evidence','detail':f'Inspected {sum(len(j["evidence"]) for j in top)} profile excerpts across the top {len(top)} results.'})
    gaps = Counter(s for j in top for s in j['missing'])
    if gaps:
        plan = [{'skill':s,'jobs_unlocked':n,'action':LEARNING.get(s, f'Build a small project using {s} and document the outcome.')} for s,n in sorted(gaps.items(), key=lambda pair:(-pair[1],pair[0]))[:3]]
        trace.append({'tool':'plan_learning','detail':'Prioritized missing skills shared by the highest-ranked roles.'})
    else:
        plan = []
        trace.append({'tool':'prepare_interview','detail':'No listed skill gaps in the top results; focus on demonstrating existing evidence.'})
    if learning:
        trace.append({'tool':'simulate_learning','detail':'Recomputed coverage for selected future skills without altering actual evidence.'})
    trace.append({'tool':'stop','detail':'Return ranked jobs and evidence; no external action taken.'})
    return {'results':results,'trace':trace,'plan':plan,'message':'Ranked opportunities are suggestions, not hiring probabilities.', 'mode':index.mode}
