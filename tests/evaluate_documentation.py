import json, csv
from pathlib import Path
from src.documentation_rag import DocumentationRAG
ROOT=Path(__file__).resolve().parents[1]
# Designed checks; not an independent generalization benchmark.
CASES=[('How do I change the chatbot model?',{'models.en','usage.en'}),('Which model performs best in Arabic?',{'quality.en'}),('How does hybrid RAG retrieve records?',{'travel_rag.en'}),('How do I export my conversation?',{'export.en'}),('Can PolyChat make a real reservation?',{'limits.en'}),('How do I install the app?',{'setup.en'}),('كيف أختار النموذج؟',{'models.ar','usage.ar'}),('ما النموذج الأفضل في العربية؟',{'quality.ar'}),('كيف أصدر المحادثة؟',{'export.ar'}),('هل ينفذ حجوزات حقيقية؟',{'limits.ar'}),('What is the population of Mars?',set()),('ما عاصمة اليابان؟',set())]

def main():
    engine=DocumentationRAG(); rows=[]
    for q,gold in CASES:
        a=engine.answer(q); hits=a['used_sources']; passed=(bool(set(hits)&gold) if gold else not hits)
        rows.append({'question':q,'expected_sources':' | '.join(sorted(gold)),'selected_sources':' | '.join(hits),'pass':passed,'latency_ms':a['latency_ms'],'answer':a['answer'],'retrieved_sources':' | '.join(f"{r['id']} ({r['score']:.3f})" for r in a['sources'])})
    out=ROOT/'submission'; out.mkdir(exist_ok=True)
    with (out/'documentation_development_checks.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader();writer.writerows(rows)
    print(f'Documentation retrieval checks passed: {sum(r["pass"] for r in rows)}/{len(rows)}')
    for r in rows: print('PASS' if r['pass'] else 'FAIL',r['question'],r['selected_sources'])
    return rows
if __name__=='__main__': main()
