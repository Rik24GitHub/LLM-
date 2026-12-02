"""MiniLLM: 8-layer LLM stack in one Streamlit file. Run: streamlit run app.py"""
import os, re, json, time, hmac, hashlib, base64, math, collections, urllib.request
import streamlit as st
st.set_page_config(page_title="MiniLLM", page_icon="🧱")
for k in ("ANTHROPIC_API_KEY", "LLM_API_KEY", "MINILLM_SECRET"):   # secrets -> env (before the stack loads)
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
PROVIDERS = {  # name: (base_url, small model, big model) -- all editable in sidebar
    "Ollama (local, open-source)": ("http://localhost:11434/v1", "llama3.2:3b", "llama3.1:8b"),
    "Groq (hosted open-source)": ("https://api.groq.com/openai/v1", "llama-3.1-8b-instant", "llama-3.3-70b-versatile"),
    "OpenRouter (hosted open-source)": ("https://openrouter.ai/api/v1", "meta-llama/llama-3.1-8b-instruct", "meta-llama/llama-3.3-70b-instruct"),
    "Custom OpenAI-compatible (vLLM, LM Studio...)": ("http://localhost:8000/v1", "model-small", "model-big"),
    "Anthropic": ("", "claude-haiku-5-5", "claude-sonnet-5-5"),
}
def cfg(): return st.session_state.get("cfg") or {"prov": "Anthropic", "url": "", "small": "claude-haiku-5-5", "big": "claude-sonnet-5-5", "key": os.getenv("ANTHROPIC_API_KEY", "")}
def route(q, ctx):
    hard = len(q) > 200 or re.search(r"\b(analy[sz]e|compare|explain why|write code|plan)\b", q, re.I)
    return cfg()["big" if hard else "small"]   # cheap model by default saves tokens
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
    c = cfg(); key = c["key"]
    if c["prov"] == "Anthropic":
        if not key:  # mock
            u = msgs[-1]["content"]; m = re.search(r"calc (.+)", u)
            if m and "calc" in sys and len(msgs) == 1: return {"text": 'TOOL {"name":"calc","args":{"expr":"%s"}}' % m[1], "in": 10, "out": 10}
            return {"text": f"[mock:{model}] " + (sys.split("CONTEXT:\n")[-1][:120] if "CONTEXT:" in sys else "ok"), "in": len(sys + u) // 4, "out": 20}
        req = urllib.request.Request("https://api.anthropic.com/v1/messages",
            json.dumps({"model": model, "max_tokens": max_tokens, "system": sys, "messages": msgs}).encode(),
            {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=60))
        return {"text": r["content"][0]["text"], "in": r["usage"]["input_tokens"], "out": r["usage"]["output_tokens"]}
    # open-source models via any OpenAI-compatible server (Ollama, Groq, OpenRouter, vLLM, LM Studio)
    h = {"content-type": "application/json"}
    if key: h["authorization"] = "Bearer " + key
    req = urllib.request.Request(c["url"].rstrip("/") + "/chat/completions",
        json.dumps({"model": model, "max_tokens": max_tokens, "temperature": 0.3,
                    "messages": [{"role": "system", "content": sys}] + msgs}).encode(), h)
    try: r = json.load(urllib.request.urlopen(req, timeout=120))
    except Exception as e: raise RuntimeError(f"Can't reach {c['url']} with model '{model}': {e}. Is the server running and the model pulled?")
    u = r.get("usage") or {}
    t = r["choices"][0]["message"]["content"] or ""
    return {"text": t, "in": u.get("prompt_tokens", len(sys) // 4), "out": u.get("completion_tokens", len(t) // 4)}

# ---------- PIPELINE ----------
def chat(token, q):
    t0 = time.time()
    c = verify(token)
    if not can(c["role"], "chat"): raise PermissionError("no chat perm")
    q = guard_in(q)
    ctx = retrieve(q)
    model = route(q, ctx)
    k = ckey(c["role"], q, ctx + cfg()["prov"] + model)
    if k in CACHE: log("cache_hit", user=c["sub"]); return CACHE[k]
    sys, msgs = system(c["role"], ctx), [{"role": "user", "content": q}]
    r = llm(model, sys, msgs); tin, tout = r["in"], r["out"]
    m = re.search(r'TOOL\s*(\{.*\})', r["text"], re.S)   # tolerate chatty open-source models
    if m:
        try: j = json.loads(m[1]); res = tools_call(c["role"], j["name"], j.get("args", {}))
        except Exception: res = "bad tool call"
        msgs += [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": f"TOOL RESULT: {res}"}]
        r = llm(model, sys, msgs); tin += r["in"]; tout += r["out"]
    out = guard_out(r["text"]); CACHE[k] = out
    log("chat", user=c["sub"], model=model, tin=tin, tout=tout, ms=int((time.time() - t0) * 1000))
    return out


# ================= UI =================
# users: {"name": {"pw": "...", "role": "..."}} in secrets, else demo accounts

ss = st.session_state
ss.setdefault("msgs", [])

# ---- sidebar: 08 observability ----
with st.sidebar:
    ss.role = st.selectbox("Role (RBAC)", list(ROLES), index=list(ROLES).index("admin"))
    ss.user = "local"; ss.tok = issue_token(ss.user, ss.role, 3600)
    p = st.selectbox("LLM backend", list(PROVIDERS), index=0)
    d = PROVIDERS[p]; anth = p == "Anthropic"
    url = "" if anth else st.text_input("Base URL", d[0], key=p + "u")
    key = st.text_input("API key" + (" (blank for Ollama)" if not anth else ""), os.getenv("ANTHROPIC_API_KEY" if anth else "LLM_API_KEY", ""), type="password", key=p + "k")
    sm, bg = st.text_input("Small model", d[1], key=p + "s"), st.text_input("Big model", d[2], key=p + "b")
    ss.cfg = {"prov": p, "url": url.strip(), "small": sm.strip(), "big": bg.strip(), "key": key.strip()}
    st.caption("Mode: mock (no API key)" if anth and not key else "Mode: live · " + p)
    st.write("Tools:", list(tools_list(ss.role)) or "none")
    if st.button("Clear chat"): ss.msgs = []; st.rerun()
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
