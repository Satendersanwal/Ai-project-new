"""Small, manually labeled synthetic benchmark. Not evidence of production accuracy."""
import re, json, argparse
from engine import SearchIndex, JOBS, job_text
CASES=[('build autonomous assistants that call tools',{'j01','j11'}),('ranking documents by meaning',{'j02'}),('relational data and application programming interfaces',{'j06','j10'}),('event streams and ETL',{'j08'}),('accessible web components and CSS',{'j07','j03'}),('automated tests and continuous integration',{'j12'}),('dense vectors and language model outputs',{'j09','j02'}),('explainable job recommendations',{'j05'})]
def tokens(s): return set(re.findall(r'\w+',s.lower()))-set('and the a an in of by with for to that'.split())
def metrics(rankings):
    recall=mrr=0
    for order, truth in rankings:
        recall+=len(set(order[:3])&truth)/len(truth)
        mrr+=next((1/(i+1) for i,j in enumerate(order) if j in truth),0)
    return {'recall_at_3':round(recall/len(rankings),3),'mrr':round(mrr/len(rankings),3)}
def evaluate(dense=False):
    index=SearchIndex(dense=dense); base=[]; semantic=[]; examples=[]
    for q,truth in CASES:
        b=sorted(JOBS,key=lambda j:(-len(tokens(q)&tokens(job_text(j))),j['id']))
        s=sorted(zip(JOBS,index.similarities(q)),key=lambda pair:(-pair[1],pair[0]['id']))
        a=[j['id'] for j in b]; c=[j['id'] for j,_ in s]; base.append((a,truth)); semantic.append((c,truth));examples.append({'query':q,'relevant':sorted(truth),'keyword_top3':a[:3],'retrieval_top3':c[:3]})
    return {'dataset':'8 hand-labeled queries, 12 synthetic jobs; development benchmark, not held-out','mode':index.mode,'keyword':metrics(base),'retrieval':metrics(semantic),'cases':examples}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dense',action='store_true');print(json.dumps(evaluate(p.parse_args().dense),indent=2))
