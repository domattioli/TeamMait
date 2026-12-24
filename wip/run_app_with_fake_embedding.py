import sys, streamlit as st
sys.path.insert(0,'/home/user/TeamMait/.claude/worktrees/agent-af7d02a266086b39e/tests'); sys.path.insert(0,'.')
from conftest import FakeEmbedding
from chromadb.utils import embedding_functions
embedding_functions.SentenceTransformerEmbeddingFunction=FakeEmbedding
st.session_state.setdefault('username','ada'); st.session_state.setdefault('user_info',{})
exec(compile(open('Home.py').read(),'Home.py','exec'))
