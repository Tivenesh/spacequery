"""SpaceQuery phase 3: spatial question-answering agent (local LLM via Ollama + deterministic scene tools).

Public API for phase 2:  from agent import answer;  answer(scene, question) -> dict
"""


def answer(scene, question, **kw):
    from .loop import answer as _answer   # lazy: keep `import agent` light (no torch / network)
    return _answer(scene, question, **kw)
