# TeamMait

**AI-Powered Therapy Transcript Review Assistant**

TeamMait is a peer-support assistant designed to help clinicians review and analyze therapy session transcripts. It uses RAG (Retrieval-Augmented Generation) to provide evidence-based insights grounded in the actual transcript content.

## Features

- **Transcript Review**: Load and display therapy session transcripts with line numbers
- **AI-Powered Discussion**: Ask questions about therapist techniques, session dynamics, and clinical observations
- **Evidence-Based Responses**: Responses cite specific transcript lines using `[Line X]` format
- **PE Fidelity Framework**: Analysis grounded in Prolonged Exposure therapy fidelity criteria
- **Calibrated Language**: Uses appropriate epistemic markers ("appears", "may indicate")

## Quick Start

### Prerequisites

- Python 3.9 to 3.12, but not 3.9.7 (the pinned Streamlit excludes it, and the pinned NumPy has no ready-made package for 3.13)
- OpenAI API key

### Installation

```bash
# Clone the repository
git clone https://github.com/domattioli/TeamMait.git
cd TeamMait

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

The app stays disabled until its secrets contain `SECRETS_ROTATED = true`. Create a `.streamlit/secrets.toml` file:

```toml
# Set this only when every key and password below is new. The values used by
# earlier deployments were exposed and have been revoked.
# Keep this line above [credentials] and do not put quotes around true.
SECRETS_ROTATED = true

OPENAI_API_KEY = "sk-your-api-key-here"

# Optional: For multi-user deployment
[credentials]
users = [
    { username = "user1", password = "pass1" },
    { username = "user2", password = "pass2" }
]
```

For demo mode, the file needs only the `SECRETS_ROTATED = true` line. Log in with `demo`/`demo` and enter your own OpenAI API key when the app asks for it.

### Running

```bash
streamlit run Home.py
```

The app will open at `http://localhost:8501`

The first start downloads the embedding model `all-MiniLM-L6-v2` from huggingface.co, so it needs internet access and takes longer.

## Project Structure

```
TeamMait/
├── Home.py                 # Main application (chat interface)
├── requirements.txt        # Python dependencies
├── utils/
│   ├── __init__.py
│   ├── session_manager.py  # Saves sessions to disk (the app does not use it yet)
│   └── input_parser.py     # Message handling
├── doc/
│   └── RAG/
│       ├── 116_P8_conversation.json    # Sample transcript
│       └── supporting_documents/
│           └── 116_P8_metadata.json    # Client/therapist metadata
└── logs/                   # Usage log of the original study (the app does not write here)
```

## Usage

1. **Login**: Use your credentials or demo mode
2. **View Transcript**: Expand the sidebar to see the full session transcript
3. **Ask Questions**: Type questions in the chat input about:
   - Therapist techniques and interventions
   - Session dynamics and flow
   - Clinical observations
   - Fidelity to PE protocol
4. **Request Analysis**: Ask for specific evaluations, e.g.:
   - "Analyze the therapist's SUDS monitoring"
   - "What techniques did the therapist use for processing?"
   - "Were there missed opportunities for engagement?"

Chats are not saved. A chat is lost when the browser session ends, for example when you reload the page.

Both sample transcripts in `doc/RAG/` are simulated.

## Using Another Transcript

The app reviews one session. `SESSION_ID` in `Home.py` names it. To review another session:

1. Stop the app.

2. Create `doc/RAG/<session>_conversation.json` with this structure, and set `SESSION_ID` in `Home.py` to `<session>`:
```json
{
  "full_conversation": [
    "Therapist: First utterance...",
    "Client: Response..."
  ]
}
```

3. Optionally add metadata in `doc/RAG/supporting_documents/`, as `<session>_metadata.json`. Metadata of other sessions is ignored, but every `.docx` file in this folder is used for every session:
```json
{
  "client_profile": { },
  "therapist_profile": { },
  "trauma_info": { }
}
```

4. Delete the `rag_store/` folder and start the app again. If you keep the folder, the sidebar shows the new transcript but the answers still use the old one.

Git does not ignore these files. Do not commit or push a transcript that must stay private.

## Research Background

This project originated from a research study at Penn State investigating how AI can enhance clinical supervision and training in therapy settings. The original experiment included:

- Multiple review modules (open chat + guided observations)
- Structured feedback items with different presentation styles
- Session timing and analytics
- Comprehensive data export

The code of that experiment is not part of the current version. It is in the Git history before 21 January 2026.

**Original Research Team**:
- Principal Investigator: Dominik Mattioli, Ph.D.
- Institution: Penn State College of Information Sciences and Technology

## License


## Contributing

