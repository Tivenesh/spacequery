"""Deterministic rubric. No LLM judge.
yesno : 'no' if the answer starts with no/none/not found or says there is no / not in the scene / not present / isn't / cannot;
        'yes' if it starts with or contains yes; else wrong. Compared with expected yes/no.
count : the FIRST number in the answer (digits or the words zero..ten) must equal the expected count.
open  : every group of must_mention must have at least one synonym present (case-insensitive substring).
Citation precision (per question): cited objects whose max pixel fraction inside the GT mask of any allowed category
(benchmarks/agent-gt-match.json, computed independently of the agent) is >= 0.5, divided by the number of cited objects."""
import re

WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
NEG = re.compile(r"\b(no|none|not found|not in the scene|not present|isn't|is not|cannot|can't|there are no|there is no|doesn't|does not|nothing)\b", re.I)


def yesno(ans):
    a = ans.strip().lower()
    if re.match(r"^(yes)\b", a): return "yes"
    if re.match(r"^(no|none|not found)\b", a): return "no"
    if NEG.search(a): return "no"
    if re.search(r"\byes\b", a): return "yes"
    return None


def first_number(ans):
    m = re.search(r"\b(\d+|" + "|".join(WORDS) + r")\b", ans.lower())
    if not m: return None
    t = m.group(1)
    return int(t) if t.isdigit() else WORDS[t]


def grade_answer(q, ans):
    k = q["answer_kind"]
    if k == "yesno": return yesno(ans) == q["expected"]
    if k == "count": return first_number(ans) == q["expected"]
    a = ans.lower()
    return all(any(s.lower() in a for s in g) for g in q["must_mention"])


def citation_precision(q, cites, match, thresh=0.5):
    """-> (n_correct, n_cited). match: {obj_id(str): {category: frac}} for the question's scene."""
    ok = sum(1 for c in cites if any(match.get(str(c), {}).get(cat, 0) >= thresh for cat in q["cite_categories"]))
    return ok, len(cites)
