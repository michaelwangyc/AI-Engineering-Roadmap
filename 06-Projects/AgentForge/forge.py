"""Offline support agent. Identity and permissions come from the host."""
import json
import math
import sqlite3
from collections import Counter

DOCS = {
    "d1": ("blue", "cache reset restart worker"),
    "d2": ("blue", "disk alert rotate logs"),
    "d3": ("red", "cache reset private runbook"),
    "d4": ("blue", "cache metrics inspect dashboard"),
}
ALIASES = {"flush": "reset", "storage": "disk", "purge": "reset"}
SKILLS = {"answer": ("read", 1), "ticket": ("write", 2)}
VERSION = "2025-06-18"


def retrieve(query, tenant, hybrid=True):
    docs = {k: v.split() for k, (owner, v) in DOCS.items() if owner == tenant}
    terms = query.lower().split()
    scores = Counter()
    for weight, words in [(1, terms), (int(hybrid), [ALIASES.get(t, t) for t in terms])]:
        if not weight:
            continue
        local = Counter()
        for t in set(words):
            df = sum(t in row for row in docs.values())
            for key, row in docs.items():
                if t in row:
                    local[key] += math.log((len(docs)+1)/(df+1)) + 1
        for rank, key in enumerate(sorted(local, key=lambda k: (-local[k], k)), 1):
            scores[key] += 1/(60+rank)
    return sorted(scores, key=lambda k: (-scores[k], k))


def pack(keys, budget):
    out = []
    for key in keys:
        cost = 1 + len(DOCS[key][1].split())
        if cost <= budget:
            out.append(key)
            budget -= cost
    return out


def image_label(pixels):
    # 2x2 grayscale status light, row-major uint8
    if len(pixels) != 4 or any(type(x) is not int or not 0 <= x <= 255 for x in pixels):
        raise ValueError("invalid raster")
    return "alert" if sum(pixels) >= 4*128 else "normal"


def route(confidence, budget):
    if not 0 <= confidence <= 1 or budget < 1:
        return "abstain"
    if confidence >= .85:
        return "fast"
    return "review" if budget >= 4 else "abstain"


def validate(args, tenant):
    if type(args) is not dict or set(args) != {"doc"} or type(args["doc"]) is not str:
        raise ValueError("schema")
    key = args["doc"]
    if key not in DOCS or DOCS[key][0] != tenant:
        raise PermissionError("unavailable")
    return key


class Session:
    """MCP subset. One session per authenticated stdio client."""
    def __init__(self, tenant):
        self.tenant = tenant
        self.state = "new"

    def handle(self, msg):
        method = msg.get("method")
        p = msg.get("params", {})
        rid = msg.get("id")
        def reply(result):
            return dict(jsonrpc="2.0", id=rid, result=result)
        def error(code):
            return dict(jsonrpc="2.0", id=rid, error=dict(code=code, message="Rejected"))
        if msg.get("jsonrpc") != "2.0" or type(p) is not dict:
            return error(-32600)
        if rid is None:
            if self.state == "init" and method == "notifications/initialized":
                self.state = "ready"
            return None
        if method == "initialize" and self.state == "new" and p.get("protocolVersion") == VERSION:
            self.state = "init"
            return reply(dict(protocolVersion=VERSION, capabilities={"tools": {}},
                              serverInfo=dict(name="forge", version="1")))
        if self.state != "ready":
            return error(-32600)
        if method == "tools/list":
            schema = dict(type="object", required=["doc"], additionalProperties=False,
                          properties={"doc": {"type": "string"}})
            return reply(dict(tools=[dict(name="lookup", inputSchema=schema)]))
        if method != "tools/call":
            return error(-32601)
        if p.get("name") != "lookup":
            return error(-32602)
        try:
            key = validate(p.get("arguments"), self.tenant)
        except (ValueError, PermissionError):
            return error(-32602)
        return reply(dict(content=[dict(type="text", text=DOCS[key][1])]))


class Forge:
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS tickets(owner, request, payload, PRIMARY KEY(owner,request));
        CREATE TABLE IF NOT EXISTS memory(owner, user, doc, expiry, PRIMARY KEY(owner,user));
        """)

    def recall(self, tenant, user, now):
        row = self.db.execute("SELECT doc FROM memory WHERE owner=? AND user=? AND expiry>?",
                              (tenant, user, now)).fetchone()
        if row and row[0] in DOCS and DOCS[row[0]][0] == tenant:
            return row[0]

    def run(self, query, *, tenant="blue", user="u", request="1", skill="answer",
            scopes=("read",), budget=5, steps=2, now=0, pixels=None, fault="",
            hybrid=True, cancel=lambda: False, proposal=None):
        trace = []
        def end(status, **data):
            return dict(status=status, trace=trace, **data)
        if skill not in SKILLS or not {"read", SKILLS[skill][0]} <= set(scopes):
            return end("denied")
        if cancel():
            return end("cancelled")
        if pixels is not None:
            query += " " + image_label(pixels)
        keys = retrieve(query, tenant, hybrid)
        if query == "again":
            saved = self.recall(tenant, user, now)
            keys = [saved] if saved else []
        trace.append("search")
        context = pack(keys, budget)
        if not context:
            return end("abstain")
        try:
            key = validate({"doc": context[0]} if proposal is None else proposal, tenant)
        except (ValueError, PermissionError):
            return end("denied")
        if key not in context:
            return end("denied")
        payload = json.dumps([user, query, key])
        for attempt in range(min(steps, SKILLS[skill][1])):
            if cancel():
                return end("cancelled")
            trace.append(skill)
            if fault == "down" or (fault == "before" and not attempt):
                trace.append("timeout")
                continue
            with self.db:
                if skill == "ticket":
                    self.db.execute("INSERT OR IGNORE INTO tickets VALUES(?,?,?)",
                                    (tenant, request, payload))
                    old = self.db.execute("SELECT payload FROM tickets WHERE owner=? AND request=?",
                                          (tenant, request)).fetchone()[0]
                    if old != payload:
                        return end("conflict")
                self.db.execute("INSERT OR REPLACE INTO memory VALUES(?,?,?,?)",
                                (tenant, user, key, now+60))
            if fault == "after" and not attempt:
                trace.append("timeout")
                continue
            return end("ok", citation=key, answer=DOCS[key][1])
        return end("unknown" if "timeout" in trace else "exhausted")


def assist(agent, query, confidence, credits, **options):
    """A deterministic planner with a review branch, not a trained model."""
    plan = route(confidence, credits)
    if plan == "abstain":
        return dict(status=plan, trace=["route"])
    result = agent.run(query, hybrid=plan == "review", **options)
    result["trace"].insert(0, plan)
    if result["status"] == "ok":
        session = Session(options.get("tenant", "blue"))
        if not connect(session):
            return dict(status="unverified", trace=result["trace"])
        reply = session.handle(rpc(3, "tools/call", name="lookup",
                                   arguments={"doc": result["citation"]}))
        if reply.get("id") != 3 or reply.get("result", {}).get("content") != [{"type":"text", "text":result["answer"]}]:
            return dict(status="unverified", trace=result["trace"])
        result["trace"].append("verified")
    return result


def rpc(i, method, **params):
    msg = dict(jsonrpc="2.0", method=method, params=params)
    if i is not None:
        msg["id"] = i
    return msg


def connect(session):
    reply = session.handle(rpc(1, "initialize", protocolVersion=VERSION, capabilities={},
                               clientInfo={"name": "client", "version": "1"}))
    info = reply.get("result", {})
    if (reply.get("id") != 1 or info.get("protocolVersion") != VERSION
            or "tools" not in info.get("capabilities", {})):
        return False
    session.handle(rpc(None, "notifications/initialized"))
    listing = session.handle(rpc(2, "tools/list"))
    return listing.get("id") == 2 and any(
        item.get("name") == "lookup" for item in listing.get("result", {}).get("tools", []))
