"""Run with the extracted Cell 25 archive; does not train or change weights."""
import argparse, json
from pathlib import Path
from src import runtime

def main():
    parser=argparse.ArgumentParser();parser.add_argument('root');parser.add_argument('--output',default='model_smoke_results.json');args=parser.parse_args()
    runtime.initialize(args.root)
    results=[]
    for name in runtime.MODEL_NAMES:
        model=runtime.ensure_model(name)
        for lang,question in [('en','I need a cheap hotel.'),('ar','أبحث عن فندق رخيص.')]:
            r=runtime.reply(name,[{'role':'user','text':question}],lang,False)
            results.append({'model':name,'language':lang,'parameters':sum(p.numel() for p in model.parameters()),'response':r['response'],'language_match':r['detected_language']==lang,'valid_response':r['valid_response'],'latency_ms':r['response_time_ms']})
            print(name,lang,r['response'],flush=True)
    query=[{'role':'user','text':'I want an Indian restaurant in the west at a moderate price.'}]
    evidence=runtime.retrieve_hybrid_knowledge(query,'en')
    assert evidence['status']=='matched' and evidence['matching_records']==1
    assert any(str(x['record'].get('name','')).lower()=='meghna' for x in evidence['results'])
    Path(args.output).write_text(json.dumps({'model_checks':results,'retrieval':evidence},ensure_ascii=False,indent=2),encoding='utf8')
    assert all(r['valid_response'] and r['language_match'] for r in results), 'Review invalid or wrong-language responses; results saved.'
    print('All six inference smoke checks and travel retrieval passed.')
if __name__=='__main__':main()
