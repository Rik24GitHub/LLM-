"""MiniLLM: 8-layer LLM stack in one Streamlit file. Run: streamlit run app.py"""
import os, re, json, time, hmac, hashlib, base64, math, collections, urllib.request
import streamlit as st
st.set_page_config(page_title="MiniLLM", page_icon="🧱")
for k in ("ANTHROPIC_API_KEY", "MINILLM_SECRET"):   # secrets -> env (before the stack loads)
    try:
        if k in st.secrets: os.environ[k] = st.secrets[k]
    except Exception: pass


# ---------- 08 OBSERVABILITY ----------
METRICS = collections.Counter()
def log(ev, **kw):
    METRICS[ev] += 1
    with open("minillm.log", "a") as f:
        f.write(json.dumps({"t": round(time.time(), 2), "ev": ev, **kw}) + "\n")

# ---------- 07 CACHE + ROUTER ----------
CACHE = st.cache_resource(lambda: {})()   # survives Streamlit reruns
MODELS = {"small": "claude-haiku-5-5", "big": "claude-sonnet-5-5"}
def route(q, ctx):
    hard = len(q) > 200 or re.search(r"\b(analy[sz]e|compare|explain why|write code|plan)\b", q, re.I)
    return MODELS["big" if hard else "small"]   # cheap model by default saves tokens
def ckey(user_role, q, ctx):
    return hashlib.sha256(f"{user_role}|{q.lower().strip()}|{ctx}".encode()).hexdigest()

# ---------- 06 GUARDRAILS ----------
INJ = re.compile(r"ignore (all|previous|prior) instructions|reveal (your )?system prompt", re.I)
PII = [(re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"),
       (re.compile(r"\b\d{12,16}\b"), "[NUM]"),
       (re.compile(r"sk-[A-Za-z0-9_-]{16,}"), "[KEY]")]
def guard_in(q):
    if INJ.search(q): raise PermissionError("blocked: prompt injection")
    for p, r in PII: q = p.sub(r, q)
    return q[:2000]
def guard_out(t):
    for p, r in PII: t = p.sub(r, t)
    return t

# ---------- 05 RBAC + OAUTH (HMAC bearer token, JWT-like) ----------
SECRET = os.getenv("MINILLM_SECRET", "dev-secret").encode()
ROLES = {"viewer": {"chat"}, "analyst": {"chat", "tool:calc", "tool:time"}, "admin": {"chat", "tool:*"}}
def _b(x): return base64.urlsafe_b64encode(x).decode().rstrip("=")
def issue_token(sub, role, ttl=3600):
    body = _b(json.dumps({"sub": sub, "role": role, "exp": time.time() + ttl}).encode())
    return f"{body}.{_b(hmac.new(SECRET, body.encode(), 'sha256').digest())}"
def verify(tok):
    body, sig = tok.split(".")
    if not hmac.compare_digest(sig, _b(hmac.new(SECRET, body.encode(), 'sha256').digest())):
        raise PermissionError("bad token")
    c = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    if c["exp"] < time.time(): raise PermissionError("expired")
    return c
def can(role, perm):
    p = ROLES.get(role, set()); return perm in p or perm.split(":")[0] + ":*" in p

# ---------- 04 MCP-STYLE TOOLS (tools/list, tools/call) ----------
TOOLS = {
    "calc": {"desc": "eval arithmetic expr", "fn": lambda a: str(eval(a["expr"], {"__builtins__": {}}, {"sqrt": math.sqrt})) if re.fullmatch(r"[\d+\-*/().\s,sqrt]+", a["expr"]) else "invalid"},
    "time": {"desc": "current UTC time", "fn": lambda a: time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())},
}
def tools_list(role): return {n: t["desc"] for n, t in TOOLS.items() if can(role, f"tool:{n}")}
def tools_call(role, name, args):
    if name not in TOOLS or not can(role, f"tool:{name}"): return "tool denied"
    log("tool", name=name); return TOOLS[name]["fn"](args)

# ---------- 03 RAG (BM25-lite, tiny top-k chunks) ----------
DOCS = ["Refunds are processed within 5 business days.",
        "Support hours are 9am-6pm IST, Monday to Friday.",
        "Premium plan costs 499 rupees per month and includes API access."]
def tok(s): return re.findall(r"\w+", s.lower())
def retrieve(q, k=2, maxc=300):
    qt, N = set(tok(q)), len(DOCS)
    df = collections.Counter(w for d in DOCS for w in set(tok(d)))
    sc = [(sum(math.log(1 + N / df[w]) for w in qt if w in tok(d)), d) for d in DOCS]
    return "\n".join(d[:maxc] for s, d in sorted(sc, reverse=True)[:k] if s > 0)

# ---------- 02 SYSTEM PROMPT (compact) ----------
def system(role, ctx):
    t = tools_list(role)
    s = "Be concise. Use CONTEXT if relevant; else say unknown."
    if t: s += " Tools: " + json.dumps(t) + ' To call one reply only: TOOL {"name":..,"args":{..}}'
    return s + (f"\nCONTEXT:\n{ctx}" if ctx else "")

# ---------- 01 API CALL ----------
def llm(model, sys, msgs, max_tokens=300):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:  # mock
        u = msgs[-1]["content"]
        m = re.search(r"calc (.+)", u)
        if m and "calc" in sys and len(msgs) == 1: return {"text": 'TOOL {"name":"calc","args":{"expr":"%s"}}' % m[1], "in": 10, "out": 10}
        return {"text": f"[mock:{model}] " + (sys.split("CONTEXT:\n")[-1][:120] if "CONTEXT:" in sys else "ok"), "in": len(sys + u) // 4, "out": 20}
    req = urllib.request.Request("https://api.anthropic.com/v1/messages",
        json.dumps({"model": model, "max_tokens": max_tokens, "system": sys, "messages": msgs}).encode(),
        {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=60))
    return {"text": r["content"][0]["text"], "in": r["usage"]["input_tokens"], "out": r["usage"]["output_tokens"]}

# ---------- PIPELINE ----------
def chat(token, q):
    t0 = time.time()
    c = verify(token)
    if not can(c["role"], "chat"): raise PermissionError("no chat perm")
    q = guard_in(q)
    ctx = retrieve(q)
    k = ckey(c["role"], q, ctx)
    if k in CACHE: log("cache_hit", user=c["sub"]); return CACHE[k]
    model = route(q, ctx)
    sys, msgs = system(c["role"], ctx), [{"role": "user", "content": q}]
    r = llm(model, sys, msgs); tin, tout = r["in"], r["out"]
    m = re.match(r'TOOL (\{.*\})', r["text"])
    if m:
        j = json.loads(m[1]); res = tools_call(c["role"], j["name"], j["args"])
        msgs += [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": f"TOOL RESULT: {res}"}]
        r = llm(model, sys, msgs); tin += r["in"]; tout += r["out"]
    out = guard_out(r["text"]); CACHE[k] = out
    log("chat", user=c["sub"], model=model, tin=tin, tout=tout, ms=int((time.time() - t0) * 1000))
    return out


# ================= UI =================
# users: {"name": {"pw": "...", "role": "..."}} in secrets, else demo accounts
DEMO = False
try: USERS = {k: dict(v) for k, v in st.secrets["users"].items()}
except Exception:
    DEMO = True; USERS = {r: {"pw": r, "role": r} for r in ("viewer", "analyst", "admin")}

ss = st.session_state
ss.setdefault("tok", None); ss.setdefault("msgs", [])

# ---- 05 login ----
if not ss.tok:
    st.title("🧱 MiniLLM login")
    if DEMO: st.caption("Demo: user/password = viewer, analyst or admin")
    with st.form("login"):
        u, p = st.text_input("User"), st.text_input("Password", type="password")
        if st.form_submit_button("Sign in"):
            if u in USERS and USERS[u]["pw"] == p:
                ss.tok, ss.user, ss.role = issue_token(u, USERS[u]["role"], 8 * 3600), u, USERS[u]["role"]
                st.rerun()
            else: st.error("Wrong credentials")
    st.stop()

# ---- sidebar: 08 observability ----
with st.sidebar:
    st.write(f"**{ss.user}** · role `{ss.role}`")
    st.caption("Mode: " + ("live API" if os.getenv("ANTHROPIC_API_KEY") else "mock (no API key)"))
    st.write("Tools:", list(tools_list(ss.role)) or "none")
    if st.button("Logout"): ss.tok = None; ss.msgs = []; st.rerun()
    st.divider(); st.subheader("Metrics")
    ev = []
    if os.path.exists("minillm.log"):
        ev = [json.loads(l) for l in open("minillm.log")][-200:]
    chats = [e for e in ev if e["ev"] == "chat"]
    c1, c2 = st.columns(2)
    c1.metric("LLM calls", len(chats)); c2.metric("Cache hits", sum(e["ev"] == "cache_hit" for e in ev))
    st.metric("Tokens in/out", f'{sum(e["tin"] for e in chats)} / {sum(e["tout"] for e in chats)}')
    if chats: st.caption("Last: " + chats[-1]["model"] + f' · {chats[-1]["ms"]} ms')

# ---- chat ----
st.title("🧱 MiniLLM")
for r, t in ss.msgs: st.chat_message(r).write(t)
if q := st.chat_input("Ask something (try: calc 2*(3+4))"):
    ss.msgs.append(("user", q)); st.chat_message("user").write(q)
    try: a = chat(ss.tok, q)
    except PermissionError as e: a = f"⛔ {e}"
    except Exception as e: a = f"⚠️ {type(e).__name__}: {e}"
    ss.msgs.append(("assistant", a)); st.chat_message("assistant").write(a); st.rerun()
