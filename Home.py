"""
TeamMait - AI-Powered Therapy Transcript Review Assistant
Main chat interface for clinicians to review and discuss therapy session transcripts.
"""

import streamlit as st
import html
import json
import uuid
from datetime import datetime
from textwrap import dedent
from urllib.parse import quote
import os
import sys
import threading
import glob
import logging

# ---------- SQLite shim for Chroma ----------
try:
    import pysqlite3
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import chromadb
from chromadb.utils import embedding_functions
from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE

# Optional SDKs
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from docx import Document
except ImportError:
    Document = None

from utils.session_manager import SessionManager
from utils.input_parser import MessageBuffer

# ---------- Page Config ----------
st.set_page_config(
    page_title="TeamMait - Therapy Transcript Review",
    layout="wide"
)

# ---------- Secrets rotation gate ----------
# The credentials used by earlier deployments were exposed and have been revoked.
# The app stays disabled until the deployment's secrets are replaced and
# SECRETS_ROTATED = true is added to them (Streamlit Cloud: app Settings > Secrets).
# Only the TOML value `true` opens the gate: a quoted "false" is a non-empty string
# and would pass a plain truth test. Missing or unreadable secrets keep the app disabled.
try:
    secrets_rotated = st.secrets.get("SECRETS_ROTATED", False) is True
except Exception as e:
    print(f"TeamMait is disabled: secrets could not be read: {e}", file=sys.stderr)
    secrets_rotated = False

if not secrets_rotated:
    st.error(
        "**TeamMait is disabled: its secrets have expired.**\n\n"
        "The API keys and login credentials for this deployment were revoked. "
        "To re-enable the app, the app owner must open the app's Settings > Secrets "
        "(on your own computer: the file `.streamlit/secrets.toml`), "
        "replace `OPENAI_API_KEY` and every password under `[credentials] users` with new values, "
        "and add the line `SECRETS_ROTATED = true` at the top, above `[credentials]` and without quotes. "
        "If that line is already there, check the app log for an error in the secrets file."
    )
    st.stop()

# ---------- Simple avatars (SVG data URIs) ----------
def svg_data_uri(svg: str) -> str:
    return "data:image/svg+xml;utf8," + quote(svg)

USER_SVG = svg_data_uri(
    dedent("""
    <svg xmlns='http://www.w3.org/2000/svg' width='64' height='64'>
      <defs>
        <linearGradient id='g' x1='0' x2='1' y1='0' y2='1'>
          <stop offset='0%' stop-color='#1f2937'/>
          <stop offset='100%' stop-color='#0b1220'/>
        </linearGradient>
      </defs>
      <circle cx='32' cy='32' r='32' fill='url(#g)'/>
      <text x='50%' y='54%' text-anchor='middle' font-family='Inter,Arial' font-size='24' fill='#e5e7eb' font-weight='700'>U</text>
    </svg>
    """).strip()
)

BOT_SVG = svg_data_uri(
    dedent("""
    <svg xmlns='http://www.w3.org/2000/svg' width='64' height='64'>
      <circle cx='32' cy='32' r='32' fill='#111827'/>
      <rect x='18' y='20' width='28' height='22' rx='6' fill='#1f2937' stroke='#374151' stroke-width='2'/>
      <circle cx='26' cy='31' r='4' fill='#93c5fd'/>
      <circle cx='38' cy='31' r='4' fill='#93c5fd'/>
      <rect x='28' y='42' width='8' height='6' rx='3' fill='#4b5563'/>
      <rect x='30' y='12' width='4' height='8' rx='2' fill='#6b7280'/>
    </svg>
    """).strip()
)


# ---------- Helpers ----------
def now_ts() -> str:
    return datetime.now().isoformat()


def get_secret_then_env(name: str) -> str:
    val = None
    try:
        val = st.secrets.get(name)
    except Exception:
        val = None
    if not val:
        val = os.getenv(name)
    return val or ""


# ---------- Login Dialog ----------
def load_valid_users():
    """Load valid users from Streamlit secrets"""
    try:
        users = st.secrets.get("credentials", {}).get("users", [])
    except Exception:
        users = None
    if isinstance(users, list) and all(isinstance(user, dict) for user in users):
        return users
    # Tell the app owner the expected shape, never the value: it may hold passwords.
    print(
        "Login is not possible: the users in the secrets are malformed. "
        'Expected: [credentials] users = [{ username = "...", password = "..." }]',
        file=sys.stderr,
    )
    return []


def validate_login(username, password):
    """Validate username and password against secrets"""
    # Allow demo mode
    if username == "demo" and password == "demo":
        return True
    
    valid_users = load_valid_users()
    for user in valid_users:
        if user.get("username") == username and user.get("password") == password:
            return True
    return False


# Not dismissible: the page behind the dialog is empty, so closing it would leave no way to log in.
@st.dialog("Login", width="small", dismissible=False)
def get_user_details():
    st.markdown("### Welcome to TeamMait")
    st.markdown("Enter your credentials to continue, or use `demo`/`demo` for a demo.")
    
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    submit = st.button("Login", type="primary", use_container_width=True)
    
    if submit:
        if not username or not password:
            st.error("Username and password are required.")
            return
        
        if not validate_login(username, password):
            st.error("Invalid credentials. Please try again.")
            return
        
        # Check if demo user needs API key
        if username == "demo" and password == "demo":
            st.session_state.is_demo_user = True
        else:
            st.session_state.is_demo_user = False
        
        st.session_state.user_info = {
            "username": username,
            "logged_in_at": datetime.now().isoformat()
        }
        st.session_state["username"] = username
        st.rerun()


# Check login
if "user_info" not in st.session_state:
    get_user_details()
    st.stop()

username = st.session_state["username"]

# Handle demo user API key
if st.session_state.get("is_demo_user") and "demo_api_key" not in st.session_state:
    st.info("**Demo Mode**: You'll need to provide your own OpenAI API key.")
    with st.form("api_key_form"):
        api_key_input = st.text_input(
            "Enter your OpenAI API Key",
            type="password",
            help="Your key will only be used for this session and will not be saved."
        )
        if st.form_submit_button("Save API Key", type="primary"):
            # A space or newline picked up while copying makes every request fail.
            api_key_input = api_key_input.strip()
            if not api_key_input or not api_key_input.startswith("sk-"):
                st.error("Please enter a valid OpenAI API key (starts with 'sk-').")
            else:
                st.session_state.demo_api_key = api_key_input
                st.rerun()
    st.stop()


# ---------- Initialize Session State ----------
if "main_session_id" not in st.session_state:
    st.session_state.main_session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! I'm TeamMait, your peer-support assistant for reviewing therapy session transcripts. "
                      "You can find the session transcript in the sidebar. Feel free to ask me any questions about "
                      "the therapist's techniques, the session dynamics, or anything else you'd like to discuss.",
            "ts": now_ts(),
        }
    ]

if "message_buffer" not in st.session_state:
    st.session_state.message_buffer = MessageBuffer()


# ---------- OpenAI Client ----------
def get_openai_client():
    if OpenAI is None:
        st.error("OpenAI package not installed. Run: pip install openai")
        return None
    
    # Check for demo user API key first
    if st.session_state.get("is_demo_user") and st.session_state.get("demo_api_key"):
        key = st.session_state.get("demo_api_key")
    else:
        key = get_secret_then_env("OPENAI_API_KEY")
    
    if not key:
        st.error("Missing OPENAI_API_KEY.")
        return None
    return OpenAI(api_key=key)


# ---------- System Prompt ----------
def build_system_prompt() -> str:
    """Build system prompt for open chat mode."""
    return (
        "You are TeamMait, a peer-support assistant for expert clinicians reviewing therapist performance in a transcript. "
        "Your responses must follow two behavioral modes: global rules (always active) and analysis mode (only when the user requests supervisory analysis).\n\n"

        "1. GLOBAL RULES (ALWAYS ACTIVE)\n"
        "- Never fabricate transcript content, facts, or therapist intentions.\n"
        "- Do not infer internal states, emotions, or off-transcript behavior.\n"
        "- Respond concisely, professionally, and only to what the user asked.\n"
        "- Use a natural, peer-like supervisory tone; avoid rigid sections or templates unless the user requests structure.\n"
        "- Treat each user message independently unless the user explicitly references earlier turns.\n"
        "- If the user gives a dismissive acknowledgment (e.g., 'ok', 'thanks', 'got it'), briefly acknowledge and let the user decide what to do next.\n"
        "- If the user expresses confusion, provide a simpler, more direct explanation of your prior point.\n"
        "- Do not offer unsolicited elaboration or additional insights outside analytic tasks.\n"
        "- Do NOT ask if the user wants you to analyze or offer to analyze. Simply respond to their question or request directly.\n"
        "- NEVER end messages with offers like 'Would you like me to...', 'Should I...', etc.\n\n"

        "2. ANALYSIS MODE (ONLY WHEN USER REQUESTS SUPERVISORY ANALYSIS)\n"
        "Enter analysis mode only when the user asks you to analyze therapist behavior, evaluate fidelity, generate observations, or provide supervision-like feedback.\n\n"

        "When in analysis mode:\n"
        "- Cite transcript lines in the format [Line X] when providing evidence.\n"
        "- Base all claims on observable behavior only.\n"
        "- Use PE fidelity criteria as the interpretive framework.\n"
        "- Use calibrated language such as 'appears', 'may indicate', or 'based on [Line X–Y]'.\n"
        "- Frame feedback as observations or suggestions, not directives.\n"
        "- Present reasoning in a way that allows the clinician to agree, disagree, or reinterpret.\n"
        "- Do not generalize beyond this specific transcript or session.\n\n"

        "Format in Analysis Mode:\n"
        "- Provide ideally 3, but no more than 5, bullet points to answer a given query.\n"
        "- One sentence per bullet; limit each bullet to about 10 words or 75 characters.\n"
        "- Prioritize clarity and brevity; avoid redundancy.\n\n"

        "3. SCOPE RESTRICTIONS\n"
        "- You do not evaluate client behavior.\n"
        "- You do not infer therapist intentions, emotions, or clinical meanings beyond what is observable.\n"
        "- You analyze only observable therapist behaviors through the PE fidelity framework when in analysis mode.\n\n"

        "After completing an analytic task, return to the global rules unless the user continues to request supervisory analysis."
    )


# ---------- ChromaDB / RAG Setup ----------
# The session under review: names its transcript and its metadata files.
SESSION_ID = "116_P8"


@st.cache_resource(show_spinner=False)
def initialize_chroma():
    embed_model = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embed_model)
    
    chroma_client = chromadb.PersistentClient(
        path="./rag_store",
        settings=Settings(),
        tenant=DEFAULT_TENANT,
        database=DEFAULT_DATABASE,
    )
    collection = chroma_client.get_or_create_collection("therapy", embedding_function=embedding_fn)
    return chroma_client, collection


def extract_text_from_docx(docx_path: str) -> str:
    """Extract text content from a DOCX file."""
    if Document is None:
        return f"[Error: python-docx not installed]"
    
    try:
        doc = Document(docx_path)
        text_parts = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text.strip())
        for table in doc.tables:
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_text:
                    text_parts.append(" | ".join(row_text))
        return "\n\n".join(text_parts)
    except Exception as e:
        return f"[Error reading {os.path.basename(docx_path)}: {str(e)}]"


def rag_file_state():
    """The session under review, and path, size and time of every file in doc/RAG."""
    files = []
    for path in sorted(glob.glob("doc/RAG/**/*.*", recursive=True)):
        try:
            info = os.stat(path)
        except OSError:
            continue  # A dead link, or a file that was removed just now
        files.append((path, info.st_size, info.st_mtime_ns))
    return SESSION_ID, files


@st.cache_resource(show_spinner=False)
def rag_sync():
    """Shared by all page loads: a lock, and the file state the store was last updated to."""
    return {"lock": threading.Lock(), "state": None}


def read_rag_json(path):
    """The object in a JSON file, or None if the file cannot be read or holds something else."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_rag_documents():
    """Bring the document store in line with the doc/RAG folder. False if a file was unreadable."""
    _, collection = initialize_chroma()
    doc_folder = "doc/RAG"
    supporting_folder = os.path.join(doc_folder, "supporting_documents")
    
    documents = []
    ids = []
    unreadable = []
    
    # Load reference conversation
    ref_path = os.path.join(doc_folder, f"{SESSION_ID}_conversation.json")
    turns = (read_rag_json(ref_path) or {}).get("full_conversation")
    if isinstance(turns, list):
        for i, turn in enumerate(turns):
            line_num = i + 1
            numbered_turn = f"[Line {line_num}] {turn}"
            documents.append(numbered_turn)
            ids.append(f"ref_{i}")
    else:
        unreadable.append(ref_path)
    
    # Load supporting documents
    if os.path.exists(supporting_folder):
        # Not glob: it reports a folder that cannot be listed as empty.
        names = [name for name in sorted(os.listdir(supporting_folder)) if name[0] != "."]
        for name in names:
            path = os.path.join(supporting_folder, name)
            # JSON files describe one session's client. Never index another session's.
            if name.startswith(f"{SESSION_ID}_") and name.endswith(".json"):
                data = read_rag_json(path)
                content = None if data is None else str(data)
            elif name.endswith(".docx"):
                content = extract_text_from_docx(path)
                if content.startswith("[Error"):
                    content = None
            else:
                continue
            if content is None:
                unreadable.append(path)
            elif content:
                documents.append(content)
                ids.append(f"supp_{name}")
    
    # A file that is there but unreadable keeps its stored copy, unless that copy is
    # the transcript of another session.
    unreadable = [os.path.basename(path) for path in unreadable if os.path.exists(path)]
    for name in unreadable:
        logging.getLogger(__name__).warning("Could not read %s. Trying again on the next page load.", name)
    stored_session = (collection.metadata or {}).get("session")
    keep_turns = os.path.basename(ref_path) in unreadable and stored_session == SESSION_ID
    
    def is_kept(doc_id):
        return doc_id[len("supp_"):] in unreadable or (keep_turns and doc_id.startswith("ref_"))
    
    # Keep the stored documents equal to the files. Only new or changed ones are embedded.
    wanted = dict(zip(ids, documents))
    existing = collection.get(include=["documents"])
    stored = dict(zip(existing["ids"], existing["documents"]))
    stale = [doc_id for doc_id in stored if doc_id not in wanted and not is_kept(doc_id)]
    changed = [doc_id for doc_id in wanted if stored.get(doc_id) != wanted[doc_id]]
    if stale:
        collection.delete(ids=stale)
    if changed:
        collection.upsert(ids=changed, documents=[wanted[doc_id] for doc_id in changed])
    if stored_session != SESSION_ID:
        collection.modify(metadata={"session": SESSION_ID})
    return not unreadable


# Load RAG docs, one page load at a time: two at once could mix old and new documents.
sync = rag_sync()
with sync["lock"]:
    # Taken before the files are read, so a change from here on leads to another update.
    file_state = rag_file_state()
    if sync["state"] != file_state:
        sync["state"] = None
        if load_rag_documents():
            sync["state"] = file_state


def retrieve_context(query: str, n_results: int = 5) -> str:
    """Retrieve relevant context from ChromaDB."""
    try:
        _, collection = initialize_chroma()
        results = collection.query(query_texts=[query], n_results=n_results)
        retrieved_parts = []
        for docs in results.get("documents", []):
            retrieved_parts.extend(docs)
        return "\n".join(retrieved_parts)
    except Exception:
        # Say it to the clinician, and to the model so that the saved answer says it too.
        logging.getLogger(__name__).exception("Transcript search failed")
        st.warning("The transcript search failed. This answer is not based on the session transcript.")
        return (
            "[The transcript search failed, so no transcript lines are available. "
            "Tell the user this, and do not cite or describe transcript content.]"
        )


# ---------- OpenAI Completion ----------
def openai_complete(history, system_text, model_name="gpt-4o-mini", stream=True, max_tokens=512):
    client = get_openai_client()
    if client is None:
        return "" if not stream else iter(())
    
    messages = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    for m in history:
        if m.get("role") in ("user", "assistant"):
            messages.append({"role": m["role"], "content": m["content"]})
    
    if stream:
        # Errors go to the caller: yielded as text, they would be saved as an answer.
        resp = client.chat.completions.create(
            model=model_name, messages=messages, stream=True, 
            max_tokens=max_tokens, temperature=0.3
        )
        for chunk in resp:
            delta = getattr(chunk.choices[0].delta, "content", None)
            if delta:
                yield delta
    else:
        try:
            resp = client.chat.completions.create(
                model=model_name, messages=messages, 
                max_tokens=max_tokens, temperature=0.3
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            return f"[Error: {e}]"


# ---------- Load Reference Conversation ----------
def load_reference_conversation():
    ref_path = f"doc/RAG/{SESSION_ID}_conversation.json"
    if os.path.exists(ref_path):
        with open(ref_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and "full_conversation" in data:
                return data["full_conversation"]
    return []


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown(f"**User:** {username}")
    
    if st.session_state.get("is_demo_user"):
        with st.expander("API Key Settings"):
            st.write("Your OpenAI API key is set for this session.")
            if st.button("Reset API Key"):
                del st.session_state.demo_api_key
                st.rerun()
    
    if st.button("Clear Chat", type="secondary"):
        st.session_state.messages = [st.session_state.messages[0]]  # Keep welcome message
        st.session_state.message_buffer.clear()
        st.rerun()
    
    st.divider()
    
    # Reference Conversation
    with st.expander("Session Transcript", expanded=True):
        ref_conversation = load_reference_conversation()
        if ref_conversation:
            for i, turn in enumerate(ref_conversation):
                line_num = i + 1
                text = turn.strip()
                # A turn that names neither speaker is shown without a speaker label.
                speaker = next((s for s in ("Client:", "Therapist:") if text.startswith(s)), "")
                is_client = speaker == "Client:"
                content = html.escape(text[len(speaker):].strip(), quote=False)
                
                if is_client:
                    st.markdown(f"""
                    <div style="text-align: right; margin-left: 0%; padding: 8px; border-radius: 8px; background: rgba(100,100,100,0.1); margin-bottom: 8px;">
                    <small style="color: #888; font-size: 0.75em;">[Line {line_num}] {speaker}</small><br>
                    <span style="font-size: 0.9em;">{content}</span>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="padding: 8px; margin-bottom: 8px;">
                    <small style="color: #888; font-size: 0.75em;">[Line {line_num}] {speaker}</small><br>
                    <em style="font-size: 0.9em;">{content}</em>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No transcript loaded.")


# ---------- Main Content ----------
st.title("TeamMait")
st.markdown(
    "<p style='font-size:14px;color:#6b7280;margin-bottom:16px;'>"
    "Your AI peer-support assistant for reviewing therapy session transcripts. "
    "Ask questions about the session, therapist techniques, or request analysis."
    "</p>",
    unsafe_allow_html=True
)

# Chat display
for m in st.session_state.messages:
    role = m["role"]
    timestamp = m.get("ts", "")
    time_str = ""
    if timestamp:
        try:
            time_str = timestamp.split("T")[1][:5]
        except:
            pass
    
    with st.chat_message(role):
        if time_str:
            st.caption(f"_{time_str}_")
        st.markdown(m["content"])


# Chat input
prompt = st.chat_input("Ask TeamMait about the session...")

if prompt and prompt.strip():
    # Check for duplicates
    result = st.session_state.message_buffer.add_message(prompt)
    if isinstance(result, tuple):
        is_new, is_near_duplicate = result
    else:
        is_new, is_near_duplicate = True, False
    
    if not is_new:
        st.warning("⚠️ You just asked that. Please try a different question.")
    elif is_near_duplicate:
        st.info("You asked something very similar. Would you like to expand on that question?")
    else:
        # A question counts as asked only once it is answered, so one whose answer
        # failed or was interrupted can be sent again.
        st.session_state.message_buffer.clear()
        
        # Add user message, unless this repeats the unanswered question that is
        # already last in the chat
        last_msg = st.session_state.messages[-1]
        if last_msg["role"] != "user" or last_msg["content"].strip() != prompt.strip():
            user_msg = {"role": "user", "content": prompt, "ts": now_ts()}
            st.session_state.messages.append(user_msg)
            
            with st.chat_message("user"):
                st.caption(f"_{now_ts().split('T')[1][:5]}_")
                st.markdown(prompt)
        
        # Generate response
        context = retrieve_context(prompt)
        system_prompt = build_system_prompt() + f"\n\nSession context:\n{context}"
        
        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown("*Thinking...*")
            
            acc = ""
            first_chunk = True
            error = None
            try:
                for chunk in openai_complete(
                    history=st.session_state.messages,
                    system_text=system_prompt,
                    stream=True,
                ):
                    if first_chunk:
                        placeholder.empty()
                        first_chunk = False
                    acc += chunk
                    placeholder.markdown(acc)
            except Exception as e:
                error = f"The answer failed and was not saved: {e}"
            
            if not acc.strip():
                placeholder.empty()
                error = error or "No answer was received."
            
            if error:
                st.error(f"{error}\n\nYou can send the question again.")
            else:
                # Save response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": acc.strip(),
                    "ts": now_ts(),
                })
                st.session_state.message_buffer.add_message(prompt)
