"""Real HTTP, two closed-loop concurrency settings, one server worker."""
from concurrent.futures import ThreadPoolExecutor
import argparse,json,time
import httpx
import numpy as np
from src.data_pipeline import HOME

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--base-url',default='http://127.0.0.1:8077');a=cli.parse_args()
    cases=json.loads((HOME/'data/http_cases.json').read_text());results={}
    assert len(cases)>=200
    with httpx.Client(base_url=a.base_url,timeout=30) as client:
        client.get('/health').raise_for_status()
        for request in cases[:25]:client.post('/predict',json=request).raise_for_status()
        for threads in [1,6]:
            def send(payload):
                start=time.perf_counter_ns();response=client.post('/predict',json=payload)
                elapsed=(time.perf_counter_ns()-start)/1e6
                response.raise_for_status();assert response.json()['case_id']==payload['case_id']
                return elapsed
            start=time.perf_counter()
            with ThreadPoolExecutor(max_workers=threads) as pool:timings=list(pool.map(send,cases))
            wall=time.perf_counter()-start
            results[str(threads)]={'requests':len(cases),'failures':0,'p50_ms':float(np.percentile(timings,50)),
                'p95_ms':float(np.percentile(timings,95)),'p99_ms':float(np.percentile(timings,99)),
                'requests_per_second':len(cases)/wall,'raw_ms':timings}
    output={'workload':'One customer per real loopback HTTP call; persistent connection pool; 25 warmups; one uvicorn worker',
        'hardware':'Apple M1','thread_limits':{'OMP_NUM_THREADS':1,'OPENBLAS_NUM_THREADS':1},'concurrency':results}
    (HOME/'artifacts/http_profile.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:{f:v for f,v in d.items() if f!='raw_ms'} for k,d in results.items()},indent=2))

if __name__=='__main__':main()
