import os, resource, sys, tempfile, logging; sys.path.insert(0, os.getcwd()); logging.disable(50)
from pathlib import Path
from utils.session_manager import SessionManager as S
d = Path(tempfile.mkdtemp()); d.chmod(0o777); S.STORAGE_DIR = d / "u"; M = {"messages": [{"content": "keep"}]}
S.save_conversations("ada", "s", M)
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
held = []; resource.setrlimit(resource.RLIMIT_NOFILE, (32, hard))
try:
    while True: held.append(open("/dev/null"))
except OSError: pass
try: r = S.load_conversations("ada", "s")
except OSError as e: r = f"RAISED {e}"[:60]
for f in held: f.close()
print("fd limit:", r, "| after:", S.load_conversations("ada", "s") == M)
f = d / "u/ada/s_conversations.json"; (d/"u/ada").chmod(0o777); f.chmod(0o600); os.seteuid(65534)
try: r = S.load_conversations("ada", "s")
except OSError as e: r = f"RAISED {type(e).__name__}"
os.seteuid(0); print("other user:", r, "| after:", S.load_conversations("ada", "s") == M, sorted(p.name for p in f.parent.iterdir()))
S.save_conversations("ada", "s", M); print("mode after save", oct(f.stat().st_mode & 0o777))
