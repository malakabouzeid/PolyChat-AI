# POLYCHAT_BILINGUAL_UI_V1
"""Streamlit frontend for the verified PolyChat model archive and documentation assistant."""
import json, os, threading
from html import escape
from pathlib import Path
import pandas as pd
import streamlit as st
from src.documentation_rag import DocumentationRAG
from src.ui_language import tr, hero_html
st.set_page_config(page_title='PolyChat AI', page_icon='💬', layout='wide')
st.sidebar.radio('Interface / الواجهة', ['en', 'ar'], format_func=lambda x: {'en': 'English', 'ar': 'العربية'}[x], key='pc_ui_language', horizontal=True)
if st.session_state.pc_ui_language == 'ar':
    st.markdown(hero_html('<style>\n    .pc-hero, .pc-evidence {direction:rtl;text-align:right;}\n    [data-testid="stSidebar"] [data-testid="stWidgetLabel"],\n    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {direction:rtl;text-align:right;}\n    [data-testid="stSidebar"] [role="radiogroup"] {direction:rtl;}\n    [data-testid="stHeading"] {direction:rtl;text-align:right;}\n    </style>'), unsafe_allow_html=True)
nav = st.session_state.setdefault('pc_navigation_preferences', {})
st.markdown(hero_html('\n<style>\n.block-container {\n    max-width: 1200px;\n    padding-top: 2rem;\n    padding-bottom: 3rem;\n}\n.pc-hero {\n    background: linear-gradient(125deg, #111827, #123e4a);\n    border: 1px solid #31515c;\n    border-radius: 22px;\n    padding: 30px;\n    margin-bottom: 22px;\n    color: #f1f5f9;\n}\n.pc-hero h1 {\n    font-size: 38px;\n    margin: 8px 0;\n    color: #f1f5f9;\n}\n.pc-kicker {\n    color: #5eead4;\n    font-size: 11px;\n    font-weight: 700;\n    letter-spacing: 3px;\n}\n.pc-subtitle {\n    color: #b8c8d8;\n    font-size: 14px;\n}\n.pc-message {\n    white-space: pre-wrap;\n    overflow-wrap: anywhere;\n    line-height: 1.8;\n    font-size: 15px;\n}\n.pc-evidence {\n    background: #142333;\n    border: 1px solid #334155;\n    border-left: 4px solid #2dd4bf;\n    border-radius: 14px;\n    padding: 22px;\n    margin: 10px 0;\n    color: #f1f5f9;\n}\n.pc-evidence h3 {\n    margin: 7px 0 18px;\n    color: #f1f5f9;\n}\n.pc-fields {\n    display: grid;\n    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));\n    gap: 15px;\n}\n.pc-field-label {\n    color: #94a3b8;\n    font-size: 11px;\n    text-transform: uppercase;\n    letter-spacing: 1px;\n}\n.pc-field-value {\n    color: #e2e8f0;\n    font-size: 15px;\n    margin-top: 4px;\n}\n[data-testid="stChatMessage"] {\n    border: 1px solid rgba(148,163,184,0.15);\n    border-radius: 16px;\n    padding: 16px;\n    margin-bottom: 12px;\n}\n[data-testid="stSidebar"] {\n    border-right: 1px solid rgba(148,163,184,0.15);\n}\n.stButton button, .stDownloadButton button {\n    border-radius: 10px;\n}\n</style>\n\n<div class="pc-hero">\n    <div class="pc-kicker">MULTILINGUAL INTELLIGENCE</div>\n    <h1>PolyChat AI</h1>\n    <div class="pc-subtitle">\n        Three neural architectures. Two RAG systems.\n        One bilingual AI workspace.\n    </div>\n</div>\n'), unsafe_allow_html=True)
st.caption(tr('Educational simulation. Database records are static, not live availability. No real reservations or transactions.'))

def render_bilingual(text):
    safe = escape(str(text))
    st.markdown(f'<div class="pc-message" dir="auto">{safe}</div>', unsafe_allow_html=True)

def render_evidence(item):
    record = item['record']
    name = record.get('name', record.get('trainID', item['document_id']))
    fields = {'type': 'Category', 'food': 'Cuisine', 'area': 'Area', 'pricerange': 'Price range', 'address': 'Address', 'phone': 'Phone', 'postcode': 'Postcode', 'stars': 'Stars', 'internet': 'Internet', 'parking': 'Parking', 'departure': 'Departure', 'destination': 'Destination', 'day': 'Day', 'leaveAt': 'Departure time', 'arriveBy': 'Arrival time', 'duration': 'Duration', 'price': 'Price'}
    cards = []
    for key, label in fields.items():
        value = record.get(key)
        if value not in (None, ''):
            cards.append(f'<div><div class="pc-field-label">{escape(tr(label))}</div><div class="pc-field-value" dir="auto">{escape(str(value))}</div></div>')
    content = ''.join(cards)
    st.markdown(f"""<div class="pc-evidence"><div class="pc-kicker">{escape(tr('DATABASE EVIDENCE'))}</div><h3 dir="auto">{escape(str(name))}</h3><div class="pc-fields">{content}</div></div>""", unsafe_allow_html=True)
    with st.expander(tr('View complete database record')):
        st.json(record, expanded=False)

@st.cache_resource
def doc_engine():
    return DocumentationRAG()

@st.cache_resource
def model_engine(root):
    from src import runtime
    runtime.initialize(root)
    return (runtime, threading.RLock())

def save_active_thread():
    state = st.session_state
    current = state.get('configuration')
    if current is not None:
        threads = state.setdefault('pc_threads', {})
        threads[current] = {'records': state.get('records', []), 'history': state.get('history', []), 'active_language': state.get('active_language')}

def activate_thread(configuration):
    state = st.session_state
    save_active_thread()
    threads = state.setdefault('pc_threads', {})
    thread = threads.setdefault(configuration, {'records': [], 'history': [], 'active_language': None})
    state.update(configuration=configuration, **thread)

def clear_active_thread():
    st.session_state.update(records=[], history=[], active_language=None)
    save_active_thread()
with st.sidebar:
    st.title('PolyChat')
    st.caption(tr('Bilingual AI workspace'))
    st.divider()
    workspace_options = ['AI Chat', 'Model Analytics']
    workspace = st.radio(tr('Workspace'), workspace_options, index=workspace_options.index(nav.get('workspace', 'AI Chat')), key='pc_workspace', format_func=tr)
    nav['workspace'] = workspace
    st.divider()
    st.subheader(tr('Assistant settings'))
    mode_options = ['Travel Assistant', 'Documentation Assistant']
    mode = st.radio(tr('Assistant mode'), mode_options, index=mode_options.index(nav.get('mode', 'Travel Assistant')), key='pc_assistant_mode', format_func=tr)
    nav['mode'] = mode
    preferences = st.session_state.setdefault('pc_preferences', {})
    prefs = preferences.setdefault(mode, {})
    languages = ['auto', 'en', 'ar']
    language = st.selectbox(tr('Language'), languages, index=languages.index(prefs.get('language', 'auto')), format_func=lambda x: tr({'auto': 'Automatic', 'en': 'English', 'ar': 'العربية'}[x]), key='pc_language_' + mode)
    prefs['language'] = language
    if mode == 'Travel Assistant':
        root = st.text_input(tr('Extracted model archive directory'), value=prefs.get('root', os.environ.get('POLYCHAT_ROOT', str(Path(__file__).parent))))
        models = ['Custom Transformer', 'LSTM', 'Pretrained mT5']
        model = st.selectbox(tr('Model'), models, index=models.index(prefs.get('model', 'Custom Transformer')), format_func=tr)
        use_rag = st.checkbox(tr('Enable Hybrid RAG'), prefs.get('use_rag', True))
        show_raw = st.checkbox(tr('Show unverified neural output'), prefs.get('show_raw', False))
        compare = st.checkbox(tr('Compare all three neural models on next message'), prefs.get('compare', False))
        prefs.update(root=root, model=model, use_rag=use_rag, show_raw=show_raw, compare=compare)
        key = (mode, language, root, model, use_rag, compare)
    else:
        use_generator = st.checkbox(tr('Use optional local Ollama instruction model'), prefs.get('use_generator', False))
        ollama_model = st.text_input(tr('Installed Ollama model tag'), prefs.get('ollama_model', 'qwen2.5:3b-instruct')) if use_generator else None
        prefs['use_generator'] = use_generator
        if ollama_model is not None:
            prefs['ollama_model'] = ollama_model
        key = (mode, language, ollama_model)
    activate_thread(key)
    st.caption(('المحادثة الحالية: {} رسائل' if st.session_state.pc_ui_language == 'ar' else 'Active conversation: {} exchanges').format(len(st.session_state.records)))
    st.caption(tr('Conversations are kept separately by assistant and configuration for this browser session.'))
    if st.button(tr('Clear Chat')):
        clear_active_thread()
    if st.session_state.records:
        st.download_button(tr('Download conversation CSV'), pd.DataFrame(st.session_state.records).to_csv(index=False).encode('utf-8-sig'), 'polychat_conversation.csv', 'text/csv')
        st.download_button(tr('Download conversation JSON'), json.dumps(st.session_state.records, ensure_ascii=False, indent=2, default=str).encode('utf-8'), 'polychat_conversation.json', 'application/json')
if workspace == 'Model Analytics':
    from src.analytics import render_analytics
    render_analytics()
    st.stop()

def show_record(record):
    with st.chat_message('user'):
        render_bilingual(record['question'])
    with st.chat_message('assistant'):
        if record['mode'] == 'docs':
            render_bilingual(record['answer'])
            st.caption(f"Answer mode: {record['answer_mode']} · {record['latency_ms']:.1f} ms")
            if record.get('generator_error'):
                st.warning(tr('Local generator unavailable or invalid; extractive fallback used.'))
            with st.expander(tr('Retrieved documentation and source scores')):
                for item in record['sources']:
                    st.markdown(f"**{item['title']}** · `{item['source']}` · {item['score']:.3f}")
                    st.write(item['text'])
        elif record['mode'] == 'comparison':
            cols = st.columns(3)
            for col, item in zip(cols, record['outputs']):
                with col:
                    st.subheader(item['model'])
                    st.write(item['response'] or '(Empty response)')
                    st.caption(f"Unverified neural output · {item['response_time_ms']:.1f} ms · language: {item['detected_language']}")
        else:
            r = record['result']
            primary = record['primary']
            if primary:
                st.write(record['status_message'])
                for item in r['retrieved_sources']:
                    render_evidence(item)
                    st.caption(f"Source: {item['source']} · {item['document_id']}")
            if not primary or show_raw:
                render_bilingual(r['response'] or '(Empty response)')
                st.caption(tr('Unverified neural generation — not a live service or confirmed booking.'))
            st.caption(f"{record['model']} · RAG: {r['retrieval_status']} · retrieval {r['retrieval_time_ms']:.1f} ms · generation {r['response_time_ms']:.1f} ms")
            if r['constraints']:
                st.json(r['constraints'], expanded=False)
for rec in st.session_state.records:
    show_record(rec)
question = st.chat_input(tr('Ask a question / اكتب سؤالك'))
if question:
    question = question.strip()
    try:
        if not question:
            st.stop()
        with st.spinner(tr('Processing…')):
            if mode == 'Documentation Assistant':
                a = doc_engine().answer(question, language, ollama_model)
                record = {'mode': 'docs', 'question': question, 'answer': a['answer'], 'answer_mode': a['mode'], 'sources': a['sources'], 'latency_ms': a['latency_ms'], 'generator_error': a['generator_error']}
            else:
                engine, lock = model_engine(str(Path(root).expanduser().resolve()))
                detected = engine.detect_chat_language(question)
                if language == 'auto' and detected not in ('en', 'ar'):
                    st.info(tr('Select English or Arabic explicitly for mixed or ambiguous text.'))
                    st.stop()
                lang = detected if language == 'auto' else language
                if st.session_state.active_language not in (None, lang):
                    st.session_state.history = []
                st.session_state.active_language = lang
                question = question.replace('[USER]', '').replace('[SYSTEM]', '').replace('[EN]', '').replace('[AR]', '').strip()
                history = st.session_state.history + [{'role': 'user', 'text': question}]
                with lock:
                    if compare:
                        outputs = [{'model': name, **engine.reply(name, history, lang, False)} for name in engine.MODEL_NAMES]
                        record = {'mode': 'comparison', 'question': question, 'outputs': outputs}
                    else:
                        r = engine.reply(model, history, lang, use_rag)
                        primary = use_rag and r['retrieval_status'] in ('matched', 'no_match', 'needs_clarification')
                        status = engine.rag_status_message(r, lang)
                        if primary:
                            response = status + (' ' + engine.compact_evidence(r['retrieved_sources'][0]) if r['retrieved_sources'] else '')
                        else:
                            response = r['response']
                        if primary or r['valid_response']:
                            st.session_state.history = history + [{'role': 'assistant', 'text': response}]
                        record = {'mode': 'travel', 'question': question, 'model': model, 'primary': primary, 'status_message': status, 'result': r}
            st.session_state.records.append(record)
            save_active_thread()
        st.rerun()
    except Exception as error:
        st.error(f'Unable to complete this request: {error}')
