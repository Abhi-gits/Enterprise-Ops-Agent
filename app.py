import streamlit as st
from ingestion.vector_store import KnowledgeStore
from workflows.graph import build_graph, ask

st.set_page_config(page_title='Enterprise Knowledge Ops Agent', layout='wide')
st.title('Enterprise Knowledge Ops Agent')
st.caption('LangGraph + ChromaDB + hosted LLM (ChromaDB-only fallback) | Synthetic demonstration policies')
@st.cache_resource
def load_graph():
    return build_graph(KnowledgeStore())

if 'history' not in st.session_state:
    st.session_state.history = []
question = st.text_area('Ask a cross-document policy question',
    value='Can remote employees use personal laptops to access confidential customer data, and what controls apply?')
if st.button('Analyze', type='primary'):
    with st.spinner('Planning, retrieving, analyzing and verifying...'):
        try:
            result = ask(load_graph(), question, st.session_state.history)
            st.subheader('Answer')
            st.write(result['answer'])
            st.caption(f"Status: {result['status']}")
            st.session_state.history.extend([{'role': 'user', 'content': question},
                                             {'role': 'assistant', 'content': result['answer']}])
            st.session_state.history = st.session_state.history[-6:]
            with st.expander('Source evidence', expanded=True):
                for i, source in enumerate(result.get('sources', []), 1):
                    st.markdown(f"**[S{i}] {source['source']} — page {source['page']}** | relevance signal {source['relevance']:.3f}")
                    st.write(source['text'])
            with st.expander('Agent decision summary and evaluation'):
                st.json({'plan': result.get('plan'), 'metrics': result.get('metrics'),
                         'validation': result.get('validation'), 'tasks': result.get('tasks'), 'analysis': result.get('analysis'), 'trace': result.get('trace')})
        except Exception as exc:
            st.error(str(exc))
if st.button('Clear conversation'):
    st.session_state.history = []
    st.rerun()
