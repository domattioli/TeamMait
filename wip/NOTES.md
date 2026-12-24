# Unfinished work: store refresh

This branch is `test/swarm-audit-batch` at 0e36c8c plus all retrieval branches,
including `fix/rag-store-sync` (94bfaa1), which a reviewer did not approve.
It is not finished. Do not merge it as it is.

Tests at commit f0d19d1: 238 passed on Python 3.11 and on Python 3.9.

`test/swarm-audit-batch` has moved on since. It holds the same fixes without the
store refresh. To continue, start from `test/swarm-audit-batch` and merge
`fix/rag-store-sync`. Expect conflicts in `README.md` and `tests/test_retrieval.py`.

## Open fault in `fix/rag-store-sync`

The previous client's transcript lines can reach the model prompt:

1. Set `SESSION_ID` to another session and load the page.
2. The update dies after the new turns are stored and before `collection.modify`
   writes the session mark. The reviewer forced this by making `modify` raise.
3. Set `SESSION_ID` back to the first session, whose transcript file is now broken.
4. Restart and ask a question. The old mark still names the first session, so the
   other session's turns are kept and sent.

Suggested fix, not tried: when the session differs, write a neutral mark such as
`{"session": ""}` before the delete and the upsert, and the real mark after them.
Writing the new mark first gives the same leak the other way round.

## Other open points

- `load_reference_conversation()` reads the transcript without protection, so a
  broken transcript file still takes the page down. `read_rag_json()` could be used.
- `utils/input_parser.py` imports `re` twice.
- The merged app was never driven in a real browser.
- The real embedding model was never run, because the sandbox blocked its download.
- Not checked for the refresh: a page stopped while the lock is held, a cleared
  cache, and a broken transcript on the very first start with the committed store.

## Scripts

They hold invented text only and were written for one sandbox: adjust the paths.

- `overlapping_edits.js`: edits a transcript twice during a slow update and opens
  pages in headless Chrome. Arguments: browser profile folder, transcript file, port.
  Needs `PY` (a Python) and `DUMP` (a script that prints the stored lines). It waits
  for a file named `embedding` that a slowed fake embedding must create.
- `run_app_with_fake_embedding.py`: runs `Home.py` under Streamlit without the model.
- `session_read_errors.py`: real descriptor limit and real permission denial against
  `utils/session_manager.py`. Needs root.
- `merge_test_modules.py`: joins two versions of a test module and stops if a shared
  function differs. Arguments: first file, second file, output file.
