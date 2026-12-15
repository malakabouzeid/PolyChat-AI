"""Bilingual application-documentation retrieval and evidence-constrained generation."""
import json, re, time, unicodedata
from pathlib import Path
from urllib.request import Request, urlopen
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


STOP = set("a an the is are was were be been to of in on at by with from for and or as do does did how what which can could would should i you my your it this that please هل ما كيف من في على الى الي عن هو هي لي هل يمكنني أن ان".split())

def normalize(text):
    text = unicodedata.normalize('NFKC',str(text)).lower()
    text = re.sub(r'[\u064b-\u065f\u0670]', '', text)
    text = text.translate(str.maketrans('أإآىة','ااايه'))
    return ' '.join(w for w in re.findall(r'[^\W_]+',text,flags=re.UNICODE) if w not in STOP)


def language_of(text):
    return 'ar' if re.search(r'[\u0621-\u064a]',text) else 'en'


class DocumentationRAG:
    def __init__(self, docs_dir=None, threshold=.20):
        self.docs_dir = Path(docs_dir or Path(__file__).resolve().parents[1]/'docs')
        self.threshold = threshold
        self.indices = {}
        for lang in ('en','ar'):
            rows=[]
            for path in sorted(self.docs_dir.glob(f'*.{lang}.md')):
                title, body=path.read_text(encoding='utf-8').strip().split('\n\n',1)
                rows.append({'id':path.stem,'title':title.lstrip('# '),'text':body,'source':path.name})
            if not rows: raise ValueError(f'No documentation for {lang}')
            # Only real documentation is indexed; there are no canned query-answer pairs.
            vectorizer=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4),sublinear_tf=True)
            matrix=vectorizer.fit_transform([normalize(r['title']+' '+r['title']+' '+r['text']) for r in rows])
            self.indices[lang]=(rows,vectorizer,matrix)

    def retrieve(self,question,language='auto',top_k=3):
        lang=language_of(question) if language=='auto' else language
        rows,vectorizer,matrix=self.indices[lang]
        query=normalize(question)
        scores=cosine_similarity(vectorizer.transform([query]),matrix).ravel()
        # English out-of-scope guard: require a non-generic lexical match.
        if lang=='en':
            generic={'polychat','ai','app','application','system','assistant','chatbot','model','models'}
            words=set(query.split())-generic
            for i,row in enumerate(rows):
                if not words.intersection(set(normalize(row['title']+' '+row['text']).split())):
                    scores[i]=0
        ranked=sorted(range(len(rows)),key=lambda i:-scores[i])
        return [{**rows[i],'score':float(scores[i])} for i in ranked[:top_k] if scores[i]>=self.threshold]

    def answer(self,question,language='auto',ollama_model=None):
        start=time.perf_counter()
        lang=language_of(question) if language=='auto' else language
        sources=self.retrieve(question,lang)
        mode='extractive'; error=None; used=[]
        if not sources:
            answer=('لم أجد معلومات كافية في دليل التطبيق.' if lang=='ar' else 'I could not find sufficient information in the application documentation.')
            mode='abstained'
        else:
            used=[sources[0]]
            if ollama_model:
                # Local instruction model generates a selection of evidence IDs.
                # Only verbatim selected documentation is returned to the user.
                # This prevents unsupported generated facts entering the answer.
                evidence=[{'id':r['id'],'title':r['title'],'text':r['text']} for r in sources]
                evidence_text = "\n\n".join(
                    f"Document ID: {s['id']}\n"
                    f"Title: {s['title']}\n"
                    f"Content: {s['text']}"
                    for s in evidence
                )

                prompt = f"""
                You are a documentation evidence selector.

                Your task is to identify which supplied documents
                contain information that answers the question.

                Rules:
                1. Read the question and all supplied documents.
                2. Select one or two relevant document IDs.
                3. If a document directly answers the question,
                   you must select its ID.
                4. Copy the exact document IDs.
                5. Return an empty list only if no document
                   contains relevant information.
                6. Return only a JSON object with an "ids" list.
                7. Do not answer the question yourself.

                QUESTION:
                {question}

                AVAILABLE DOCUMENTS:
                {evidence_text}

                Return the JSON selection now.
                """

                payload = {
                    "model": ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "options": {
                        "temperature": 0,
                        "num_predict": 64,
                        "num_ctx": 4096
                    }
                }
                try:
                    request=Request('http://127.0.0.1:11434/api/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
                    with urlopen(request,timeout=90) as response:
                        generated=json.loads(json.load(response)['response'])
                    ids=generated['ids']; allowed={r['id']:r for r in sources}
                    if not isinstance(ids,list) or len(ids)>2 or any(not isinstance(i,str) or i not in allowed for i in ids):
                        raise ValueError('Invalid evidence selection')
                    used=[allowed[i] for i in dict.fromkeys(ids)]
                    mode='generative_evidence_selection'
                except Exception as exc:
                    error=str(exc); mode='extractive_fallback'
            answer='\n\n'.join(f"{r['text']} [{r['id']}]" for r in used) if used else ('لم أجد دليلاً كافياً.' if lang=='ar' else 'The retrieved evidence is insufficient.')
        return {'question':question,'language':lang,'answer':answer,'sources':sources,'used_sources':[r['id'] for r in used],'mode':mode,'generator_error':error,'latency_ms':(time.perf_counter()-start)*1000}
