# POLYCHAT_BILINGUAL_UI_V1
"""Read-only analytics for PolyChat AI's saved experiments."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from src.ui_language import tr
ROOT = Path(__file__).resolve().parents[1]

def read_csv(relative, columns):
    path = ROOT / relative
    try:
        df = pd.read_csv(path)
        missing = set(columns) - set(df.columns)
        if missing or df.empty:
            raise ValueError(f'Empty table or missing columns: {sorted(missing)}')
        return df
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.warning(f'Cannot load {relative}: {exc}')
        return None

def table(df, filename, key):
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button(tr('Download CSV'), df.to_csv(index=False).encode('utf-8-sig'), filename, 'text/csv', key=key)

def chart(df, category, value):
    if df is not None:
        st.bar_chart(df.set_index(category)[[value]], color='#2DD4BF')

def overview():
    metrics = {'BLEU': 'BLEU', 'chrF': 'chrF', 'ROUGE-L': 'ROUGE_L', 'Distinct-1': 'Distinct_1', 'Distinct-2': 'Distinct_2', 'Language match (%)': 'language_accuracy', 'Unique responses (%)': 'unique_response_percent', 'Batched latency (ms/response)': 'batched_ms_per_response'}
    df = read_csv('results/official/final_test_comparison.csv', ['model', 'parameters', 'samples', *metrics.values()])
    if df is None:
        return
    st.subheader(tr('Held-out model performance'))
    cols = st.columns(len(df))
    for col, (_, row) in zip(cols, df.iterrows()):
        with col:
            with st.container(border=True):
                st.caption(str(row['model']))
                st.metric(tr('Test BLEU'), f"{row['BLEU']:.2f}")
                st.caption(f"{row['parameters'] / 1000000.0:.2f}M parameters | {int(row['samples'])} examples")
    selected = st.selectbox(tr('Evaluation metric'), list(metrics), key='pc_heldout_metric', format_func=tr)
    chart(df, 'model', metrics[selected])
    st.caption(tr('Kaggle held-out generation: 400 examples per model, batch size 4. These overlap and diversity metrics do not measure factual accuracy.'))
    table(df, 'polychat_heldout_metrics.csv', 'pc_heldout_csv')
    st.info(tr('The Custom Transformer is the default selected using validation performance. mT5 uses a different tokenizer, so its loss, perplexity and token accuracy are not directly comparable with the scratch models.'))

def bilingual():
    st.subheader(tr('English and Arabic performance'))
    metrics = ['BLEU', 'chrF', 'ROUGE_L', 'Distinct_1', 'Distinct_2', 'language_accuracy']
    df = read_csv('results/final_test/test_language_comparison.csv', ['model', 'language', *metrics])
    if df is not None:
        metric = st.selectbox(tr('Language-specific metric'), metrics, key='pc_lang_metric', format_func=tr)
        data = df[df.language.isin(['en', 'ar'])].pivot(index='model', columns='language', values=metric)
        data = data.rename(columns={'en': 'English', 'ar': 'Arabic'})
        st.bar_chart(data, color=['#2DD4BF', '#818CF8'][:len(data.columns)])
        st.caption(tr('200 held-out generation examples per language and model. The archived batched latency is overall, not language-specific.'))
        table(df, 'polychat_language_metrics.csv', 'pc_lang_csv')
    st.subheader(tr('Numerical consistency'))
    numeric = read_csv('results/final_test/test_numeric_summary.csv', ['model', 'language', 'numeric_support_percent', 'flagged_response_percent', 'reference_number_recall_percent'])
    if numeric is not None:
        metric = st.selectbox(tr('Numerical consistency metric'), ['numeric_support_percent', 'reference_number_recall_percent', 'flagged_response_percent'], key='pc_num_metric', format_func=tr)
        chart(numeric[numeric.language == 'overall'], 'model', metric)
        st.caption(tr('Number overlap with reference responses is a diagnostic proxy, not a factual-accuracy score.'))
        table(numeric, 'polychat_numeric_metrics.csv', 'pc_num_csv')

def training():
    st.subheader(tr('Training and computational cost'))
    metrics = {'Parameters': 'parameters', 'Training duration (minutes)': 'training_minutes', 'Peak training GPU memory (GB, archived unit)': 'peak_gpu_memory_gb', 'Epochs completed': 'epochs_completed'}
    df = read_csv('results/official/all_models_validation_summary.csv', ['model', *metrics.values()])
    if df is not None:
        metric = st.selectbox(tr('Training metric'), list(metrics), key='pc_train_metric', format_func=tr)
        chart(df, 'model', metrics[metric])
        st.caption(tr('Original Kaggle experiments. Training duration excludes pilot runs; peak training memory is not local inference memory.'))
        table(df, 'polychat_training_summary.csv', 'pc_train_csv')
    st.subheader(tr('Validation versus held-out test'))
    metrics = ['BLEU', 'chrF', 'ROUGE_L', 'language_accuracy']
    df = read_csv('results/official/validation_vs_test.csv', ['model', *[f'{m}_{s}' for m in metrics for s in ('validation', 'test')]])
    if df is not None:
        metric = st.selectbox(tr('Split comparison metric'), metrics, key='pc_split_metric', format_func=tr)
        data = df.set_index('model')[[f'{metric}_validation', f'{metric}_test']]
        st.bar_chart(data.rename(columns={f'{metric}_validation': 'Validation', f'{metric}_test': 'Test'}), color=['#818CF8', '#2DD4BF'])
        table(df, 'polychat_validation_vs_test.csv', 'pc_split_csv')
    st.subheader(tr('Original experiment figures'))
    figures = {'Training and validation loss': 'all_models_training_validation_loss.png', 'Final test comparison': 'final_test_model_comparison.png', 'Validation versus test': 'validation_vs_test_comparison.png'}
    label = st.selectbox(tr('Figure'), list(figures), key='pc_fig', format_func=tr)
    path = ROOT / 'plots' / 'official' / figures[label]
    if path.is_file():
        st.image(str(path), use_container_width=True)
        st.download_button(tr('Download original figure'), path.read_bytes(), path.name, 'image/png', key='pc_fig_download')
    else:
        st.warning(f'Figure unavailable: {path.name}')
    st.caption(tr('Loss curves show optimization within each model; cross-tokenizer loss comparisons are not equivalent.'))

def rag():
    st.subheader(tr('Documentation RAG | Kaggle experiment'))
    metrics = ['strict_success_percent', 'retrieval_hit_percent', 'source_hit_percent', 'source_precision_percent', 'out_of_scope_rejection_percent', 'provenance_percent', 'mean_total_ms']
    df = read_csv('results/documentation_rag/documentation_rag_comparison.csv', ['approach', 'questions', *metrics])
    if df is not None:
        st.caption(tr('16 designed questions | Original Qwen2.5-1.5B-Instruct via Transformers'))
        metric = st.selectbox(tr('Kaggle RAG metric'), metrics, key='pc_kaggle_rag_metric', format_func=tr)
        chart(df, 'approach', metric)
        table(df, 'polychat_kaggle_rag.csv', 'pc_kaggle_rag_csv')
    st.divider()
    st.subheader(tr('Documentation RAG | Local deployment'))
    paths = sorted((ROOT / 'results/local_verification').glob('documentation_comparison_*.json'), reverse=True)
    if paths:
        filename = st.selectbox(tr('Saved local run'), [p.name for p in paths], key='pc_local_run', format_func=tr)
        path = next((p for p in paths if p.name == filename))
        try:
            local = pd.DataFrame(json.loads(path.read_text(encoding='utf-8'))['summary'])
            metrics = ['accuracy_pct', 'strict_accuracy_pct', 'english_accuracy_pct', 'arabic_accuracy_pct', 'out_of_scope_accuracy_pct', 'provenance_accuracy_pct', 'average_latency_ms']
            if local.empty or not set(['approach', *metrics]).issubset(local.columns):
                raise ValueError('Missing local evaluation fields')
            st.caption(tr('12 development questions | Ollama Qwen2.5-3B-Instruct, Q4_K_M. English and Arabic accuracy include the respective out-of-scope cases.'))
            metric = st.selectbox(tr('Local RAG metric'), metrics, key='pc_local_rag_metric', format_func=tr)
            chart(local, 'approach', metric)
            table(local, 'polychat_local_rag.csv', 'pc_local_rag_csv')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.warning(f'Cannot read local evaluation: {exc}')
    else:
        st.info(tr('No saved local comparative evaluation JSON found.'))
    st.info(tr('The two experiments use different question sets and Qwen variants. Their scores are not a controlled head-to-head model comparison. Source provenance does not guarantee relevance. Extractive RAG remains the default.'))
    st.subheader(tr('Travel RAG verification'))
    path = ROOT / 'results/fresh_session_verification/travel_rag_checks.csv'
    try:
        df = pd.read_csv(path)
        st.caption(tr('Archived fresh-session retrieval checks (Kaggle). Static dataset, not live service availability.'))
        table(df, 'polychat_travel_checks.csv', 'pc_travel_csv')
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.warning(f'Travel checks unavailable: {exc}')

def hardware():
    st.subheader(tr('Local inference hardware'))
    st.button(tr('Refresh hardware snapshot'), key='pc_hardware_refresh')
    try:
        import torch
        cols = st.columns(3)
        cols[0].metric('PyTorch', torch.__version__)
        cols[1].metric(tr('CUDA runtime'), torch.version.cuda or 'Unavailable')
        cols[2].metric(tr('CUDA available'), 'Yes' if torch.cuda.is_available() else 'No')
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            free, total = torch.cuda.mem_get_info(device)
            st.write(torch.cuda.get_device_name(device))
            st.progress(float(max(0, min(1, (total - free) / total))), text=f'Device memory used: {(total - free) / 1024 ** 3:.2f} / {total / 1024 ** 3:.2f} GiB')
            cols = st.columns(2)
            cols[0].metric(tr('Device free memory'), f'{free / 1024 ** 3:.2f} GiB')
            cols[1].metric(tr('This process allocated'), f'{torch.cuda.memory_allocated(device) / 1024 ** 2:.1f} MiB')
            st.caption(tr('Snapshot on page rerun. Device-wide memory includes other processes; PyTorch allocated memory measures only this process. No model is loaded for this dashboard.'))
    except Exception as exc:
        st.warning(f'Hardware snapshot unavailable: {exc}')

def render_analytics():
    st.header(tr('Model Analytics'))
    st.caption(tr('Saved experimental results | Multi3WOZ | English and Arabic'))
    section = st.radio(tr('Analytics section'), ['Model performance', 'Bilingual evaluation', 'Training', 'RAG evaluation', 'Hardware'], horizontal=True, key='pc_analytics_section', format_func=tr)
    {'Model performance': overview, 'Bilingual evaluation': bilingual, 'Training': training, 'RAG evaluation': rag, 'Hardware': hardware}[section]()
