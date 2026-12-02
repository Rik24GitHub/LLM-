"""MiniLLM - 8-layer LLM stack on open-source models. One file. Run: streamlit run app.py
Secrets (Streamlit Cloud -> Settings -> Secrets):  GROQ_API_KEY = "gsk_..."   (and/or OPENROUTER_API_KEY)
"""
import os, re, json, time, hmac, hashlib, base64, math, collections, urllib.request
import streamlit as st
st.set_page_config(page_title="MiniLLM", page_icon="🧱", initial_sidebar_state="collapsed")
for k in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "MINILLM_SECRET"):      # secrets -> env
    try:
        if k in st.secrets: os.environ[k] = str(st.secrets[k])
    except Exception: pass

# ---------- 08 OBSERVABILITY ----------
def log(ev, **kw):
    try:
        with open("minillm.log", "a") as f: f.write(json.dumps({"t": round(time.time(), 2), "ev": ev, **kw}) + "\n")
    except Exception: pass

# ---------- 01 API CALL (any OpenAI-compatible open-source host) ----------
PROV = {"groq": (os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"), "GROQ_API_KEY"),
        "openrouter": (os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"), "OPENROUTER_API_KEY")}
SKIP = re.compile(r"whisper|tts|orpheus|guard|safeguard|compound|embed|moderation", re.I)
FALLBACK = {"groq": ["openai/gpt-oss-20b", "openai/gpt-oss-120b"], "openrouter": []}

def _http(url, key, body=None, timeout=60):
    h = {"content-type": "application/json", "authorization": "Bearer " + key}
    req = urllib.request.Request(url, json.dumps(body).encode() if body else None, h)
    return json.load(urllib.request.urlopen(req, timeout=timeout))

@st.cache_data(ttl=3600, show_spinner=False)
def list_models(p, key):          # live model list, so the dropdown never goes stale
    try:
        ids = [m["id"] for m in _http(PROV[p][0] + "/models", key, timeout=15)["data"]]
        ids = [i for i in ids if not SKIP.search(i)]
        if p == "openrouter": ids = [i for i in ids if i.endswith(":free")][:12]
        return sorted(ids) or FALLBACK[p]
    except Exception: return FALLBACK[p]

def options():
    o = []
    for p, (_, ev) in PROV.items():
        if os.getenv(ev): o += [f"{p} · {m}" for m in list_models(p, os.getenv(ev))]
    return o or ["demo · mock (add GROQ_API_KEY in secrets)"]

def llm(choice, sys, msgs, max_tokens=700):
    p, model = choice.split(" · ", 1)
    if p == "demo":
        u = msgs[-1]["content"]; m = re.search(r"calc (.+)", u)
        if m and "calc" in sys and len(msgs) == 1: return {"text": 'TOOL {"name":"calc","args":{"expr":"%s"}}' % m[1], "in": 10, "out": 10}
        return {"text": "[demo] " + (sys.split("CONTEXT:\n")[-1][:150] if "CONTEXT:" in sys else "ok"), "in": len(sys + u) // 4, "out": 20}
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0.3, "messages": [{"role": "system", "content": sys}] + msgs}
    if p == "groq" and "gpt-oss" in model: body["reasoning_effort"] = "low"   # fewer hidden tokens
    try: r = _http(PROV[p][0] + "/chat/completions", os.getenv(PROV[p][1]), body, 120)
    except Exception as e: raise RuntimeError(f"{p} / {model} failed: {e}")
    t = re.sub(r"<think>.*?</think>", "", r["choices"][0]["message"].get("content") or "", flags=re.S).strip()
    u = r.get("usage") or {}
    return {"text": t, "in": u.get("prompt_tokens", len(sys) // 4), "out": u.get("completion_tokens", len(t) // 4)}

# ---------- 02 SYSTEM PROMPT ----------
def system(role, ctx):
    t = tools_list(role)
    s = "Be concise. Use CONTEXT if relevant; otherwise answer from general knowledge."
    if t: s += " Tools: " + json.dumps(t) + ' To use one, reply only: TOOL {"name":"..","args":{..}}'
    return s + (f"\nCONTEXT:\n{ctx}" if ctx else "")

# ---------- 03 RAG (edit DOCS with your own knowledge) ----------
DOCS = ["Refunds are processed within 5 business days.",
        "Support hours are 9am-6pm IST, Monday to Friday.",
        "Premium plan costs 499 rupees per month and includes API access."]
def tok(s): return re.findall(r"\w+", s.lower())
def retrieve(q, k=2, maxc=300):
    qt, N = set(tok(q)), len(DOCS)
    df = collections.Counter(w for d in DOCS for w in set(tok(d)))
    sc = [(sum(math.log(1 + N / df[w]) for w in qt if w in tok(d)), d) for d in DOCS]
    return "\n".join(d[:maxc] for s, d in sorted(sc, reverse=True)[:k] if s > 0)

# ---------- 04 MCP-STYLE TOOLS ----------
TOOLS = {"calc": {"desc": "eval arithmetic expr", "fn": lambda a: str(eval(a["expr"], {"__builtins__": {}}, {"sqrt": math.sqrt})) if re.fullmatch(r"[\d+\-*/().\s,sqrt]+", str(a["expr"])) else "invalid"},
         "time": {"desc": "current UTC time", "fn": lambda a: time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}}
def tools_list(role): return {n: t["desc"] for n, t in TOOLS.items() if can(role, f"tool:{n}")}
def tools_call(role, name, args):
    if name not in TOOLS or not can(role, f"tool:{name}"): return "tool denied"
    log("tool", name=name)
    try: return TOOLS[name]["fn"](args)
    except Exception: return "tool error"

# ---------- 05 RBAC + TOKEN (HMAC-signed bearer, fixed admin role for this app) ----------
SECRET = os.getenv("MINILLM_SECRET", "dev-secret").encode()
ROLES = {"viewer": {"chat"}, "analyst": {"chat", "tool:calc", "tool:time"}, "admin": {"chat", "tool:*"}}
def _b(x): return base64.urlsafe_b64encode(x).decode().rstrip("=")
def issue_token(sub, role, ttl=86400):
    body = _b(json.dumps({"sub": sub, "role": role, "exp": time.time() + ttl}).encode())
    return f"{body}.{_b(hmac.new(SECRET, body.encode(), 'sha256').digest())}"
def verify(tok_):
    body, sig = tok_.split(".")
    if not hmac.compare_digest(sig, _b(hmac.new(SECRET, body.encode(), 'sha256').digest())): raise PermissionError("bad token")
    c = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    if c["exp"] < time.time(): raise PermissionError("expired")
    return c
def can(role, perm):
    p = ROLES.get(role, set()); return perm in p or perm.split(":")[0] + ":*" in p

# ---------- 06 GUARDRAILS ----------
INJ = re.compile(r"ignore (all|previous|prior) instructions|reveal (your )?system prompt", re.I)
PII = [(re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"), (re.compile(r"\b\d{12,16}\b"), "[NUM]"),
       (re.compile(r"(sk|gsk)[-_][A-Za-z0-9_-]{16,}"), "[KEY]")]
def guard_in(q):
    if INJ.search(q): raise PermissionError("blocked: prompt injection")
    for p, r in PII: q = p.sub(r, q)
    return q[:2000]
def guard_out(t):
    for p, r in PII: t = p.sub(r, t)
    return t

# ---------- 07 CACHE + ROUTER ----------
CACHE = st.cache_resource(lambda: {})()
def route(q, choice, opts):
    if choice != "Auto (router)": return choice
    pool = [o for o in opts if not o.startswith("demo")] or opts
    hard = len(q) > 200 or re.search(r"\b(analy[sz]e|compare|explain why|write code|plan)\b", q, re.I)
    small = next((o for o in pool if re.search(r"(?<!\d)(20|8|7|3)b", o)), pool[0])
    big = next((o for o in pool if re.search(r"120b|70b", o)), pool[-1])
    return big if hard else small

# ---------- PIPELINE ----------
def chat(token, q, choice, opts):
    t0 = time.time(); c = verify(token)
    if not can(c["role"], "chat"): raise PermissionError("no chat permission")
    q = guard_in(q); ctx = retrieve(q); model = route(q, choice, opts)
    k = hashlib.sha256(f"{model}|{c['role']}|{q.lower().strip()}|{ctx}".encode()).hexdigest()
    if k in CACHE: log("cache_hit", model=model); return CACHE[k][0], f"{model} · cached"
    sys, msgs = system(c["role"], ctx), [{"role": "user", "content": q}]
    r = llm(model, sys, msgs); tin, tout = r["in"], r["out"]
    m = re.search(r"TOOL\s*(\{.*\})", r["text"], re.S)
    if m:
        try: j = json.loads(m[1]); res = tools_call(c["role"], j["name"], j.get("args", {}))
        except Exception: res = "bad tool call"
        msgs += [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": f"TOOL RESULT: {res}"}]
        r = llm(model, sys, msgs); tin += r["in"]; tout += r["out"]
    out = guard_out(r["text"]) or "(empty reply - try another model)"
    ms = int((time.time() - t0) * 1000); meta = f"{model} · {tin}→{tout} tokens · {ms} ms"
    CACHE[k] = (out, meta); log("chat", model=model, tin=tin, tout=tout, ms=ms)
    return out, meta

# ================= UI (no sidebar) =================
ss = st.session_state
ss.setdefault("msgs", []); ss.setdefault("tok", issue_token("web", "admin"))
try: verify(ss.tok)
except Exception: ss.tok = issue_token("web", "admin")

st.title("🧱 MiniLLM")
opts = options()
choice = st.selectbox("Model", ["Auto (router)"] + opts, help="Pick an open-source model, or let the router choose.")
for role, text, meta in ss.msgs:
    with st.chat_message(role):
        st.write(text)
        if meta: st.caption(meta)
if q := st.chat_input("Ask a question (try: calc 2*(3+4))"):
    ss.msgs.append(("user", q, "")); st.chat_message("user").write(q)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try: a, meta = chat(ss.tok, q, choice, opts)
            except PermissionError as e: a, meta = f"⛔ {e}", ""
            except Exception as e: a, meta = f"⚠️ {e}", ""
        st.write(a)
        if meta: st.caption(meta)
    ss.msgs.append(("assistant", a, meta))
