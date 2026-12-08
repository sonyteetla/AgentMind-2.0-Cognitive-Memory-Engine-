"""Conservative structured personal facts and query predicates for offline routing."""
import re

QUESTION = re.compile(r"^(?:what|who|where|when|which|why|how|do|does|did|is|are|am|can|could|would|should|tell me|show me|list)\b", re.I)
COMMAND = re.compile(r"^(?:fix it|answer my question|update memory|update my memory|help|do that|check it|update it|tell me|explain|what about it)[.!?]*$", re.I)
PREFIX = re.compile(r"^(?:(?:hey|hi|hello|actually|correction|remember that|note that|from now on)\b[,: ]*)+", re.I)
PATTERNS = [
    ("name", r"(?:my name is|i am called|i'm called|call me)\s+(.+)"),
    ("employer", r"(?:i\s+(?:(?:currently|now)\s+)?(?:work|am working|am employed)\s+(?:at|for|in|by)|my (?:current )?employer is|i (?:switched|moved) to working at)\s+(.+)"),
    ("role", r"(?:i (?:am working|work) as|my (?:current )?role is|i became|i switched to working as)\s+(?:an?\s+)?(.+)"),
    ("location", r"(?:i (?:currently |now )?live in|i moved to|i am based in)\s+(.+)"),
    ("employee_id", r"my employee (?:id|number) is\s+(.+)"),
]
LABELS = {"name":"My name is", "employer":"I work at", "role":"I work as", "location":"I live in", "employee_id":"My employee ID is"}

def is_question(text):
    return bool(QUESTION.match(text.strip()) or text.strip().endswith("?"))

def clauses(text):
    return [p.strip(" ,;.!") for p in re.split(r"(?<=[.!?;])\s+|\s+(?:and|&|but)\s+(?=(?:from now on |now )?(?:i\b|my\b|we\b))", text, flags=re.I) if p.strip(" ,;.!")]

def personal_fact(text):
    clean = PREFIX.sub("", text.strip()).strip(" .!;")
    if is_question(clean): return None
    for key, pattern in PATTERNS:
        m = re.fullmatch(pattern, clean, re.I)
        if m:
            value = m.group(1).strip(" .!,;")
            # Do not turn a negated or conditional statement into a positive fact.
            if value and not re.search(r"\b(?:not|maybe|might|if|would|could)\b", value, re.I):
                return key, value
    m = re.fullmatch(r"i (?:am|'m) ([\w'-]+(?: [\w'-]+){0,2})", clean, re.I)
    if m and all(w[0].isupper() for w in m.group(1).split()) and m.group(1).lower() not in {"happy", "sad", "tired", "fine", "ready", "busy", "okay", "sorry"}:
        return "name", m.group(1)
    return None

def predicate_for_query(query):
    q = query.lower()
    if not is_question(query) and not re.search(r"\b(?:previously|formerly)\b", q): return None
    if re.search(r"\bemployee\s+(?:id|number)\b", q): return "employee_id"
    if re.search(r"\b(?:employer|hospital|company|organization|employed|employment|work for|work at)\b", q) or re.search(r"\bwhere\b.*\bwork", q): return "employer"
    if re.search(r"\b(?:role|job title|occupation|designation|work as)\b", q): return "role"
    if re.search(r"\b(?:my name|who am i|what am i called)\b", q): return "name"
    if re.search(r"\b(?:live|reside|based)\b", q): return "location"
    return None

def fact_key(memory):
    if memory.metadata.get("predicate") and memory.metadata.get("object"):
        return memory.metadata["predicate"], memory.metadata["object"]
    return personal_fact(memory.content)

def historical(query):
    return bool(re.search(r"\b(?:previously|previous|former|formerly|used to|before)\b", query, re.I))

def normalize(value):
    return " ".join(re.findall(r"\w+", value.casefold()))

def content_tokens(text):
    stop = set("i my me you your a an the is am are was were be do does did what which who where when why how can could would should to of in at for from on and or it that this with currently current previously previous former now please tell show about user".split())
    tokens = set(re.findall(r"[a-z0-9_]+", text.lower())) - stop
    aliases = {"prefers":"prefer", "preferences":"prefer", "preferred":"prefer", "likes":"prefer"}
    return {aliases.get(t, t) for t in tokens}
