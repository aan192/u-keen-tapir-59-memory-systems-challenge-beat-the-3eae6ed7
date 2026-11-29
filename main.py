#!/usr/bin/env python3
"""memeval-style memory retrieval: rank the evidence events for one query.

Reads one case ({"events": [...], "request": {...}}) from $MAKEFUN_INPUT_DIR and
writes the ranked evidence ids to $MAKEFUN_OUTPUT_DIR/<id>.out, at most ten.
"""

import json
import math
import os
import re

# --------------------------------------------------------------- tunables

P = {
    "w_name": 6.0,        # query token matched exactly in canonical_name
    "w_alias": 5.5,       # ... in an alias
    "w_content": 2.2,     # ... in the content text
    "fuzz": 0.80,         # edit-distance-one / prefix hit, x field weight
    "share": 0.62,        # five-character shared prefix, x field weight
    "affix_ratio": 0.60,  # shorter/longer length a prefix match must reach
    "cov_exp": 0.55,      # penalty exponent for partial phrase coverage
    "head": 0.78,         # weight of a non-initial token of a name/alias
    "phrase": 2.5,        # bonus: the query spells out a whole name/alias
    "sup": 0.85,          # share of a superseded event's score its successor gets
    "reside": 5.0,        # residence pattern boost
    "kin": 1.2,           # relation (participant) expansion bonus
    "strong_min": 6.0,    # score that counts as evidence on its own
    "strong_cov": 0.99,   # phrase coverage needed for a strong name/alias hit
    "strong_fuzz": True,  # fuzzy name/alias hits may be strong by themselves
    "strong_share": False,  # shared-prefix-only hits are never strong alone
    "idf_floor": 0.35,    # weight of the lowest-information query token
}

STOP = set("""
a an the and or but if then than so as of to in on at for with from by about into over
after before while during is are was were be been being am do does did doing done have
has had having i me my mine we us our ours you your yours he him his she her it its they
them their theirs this that these those what whats which who whom whose when where why how
should could would can will shall may might must not no nor yes just also very really quite
too much many more most some any all each every both few other another such own same only
there here now again still even ever never say said tell up down out off like get got
getting think thinking know knowing wonder wondering sure thing things stuff please thanks
one two three want wants wanted need needs needed use used using make makes made
""".split())

_SPLIT = re.compile(r"[^a-z0-9]+")


def tok(text):
    if not text:
        return []
    return [t for t in _SPLIT.split(str(text).lower()) if t]


def qtokens(text):
    return [t for t in tok(text) if t not in STOP and len(t) > 1]


# --------------------------------------------------------------- fuzzy helpers


def _indel(a, b):
    """At most one insert/delete, or one adjacent transposition."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        # a lone substitution does not count (mango is not mongo)
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) != 2:
            return False
        i, j = diff
        return j == i + 1 and a[i] == b[j] and a[j] == b[i]
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = 0
    while i < la and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


def _affix(q, t):
    """One token is a prefix of the other, both long enough, mostly overlap."""
    lo, hi = (q, t) if len(q) <= len(t) else (t, q)
    if len(lo) < 4:
        return False
    return hi.startswith(lo) and len(lo) >= P["affix_ratio"] * len(hi)


def _share(q, t):
    """Five-character shared prefix (mongoose reaches mongo)."""
    return min(len(q), len(t)) >= 5 and q[:5] == t[:5]


def _kind(q, t):
    """Match kind of query token q against event token t, or None."""
    if q == t:
        return "exact"
    if len(q) >= 4 and len(t) >= 4 and _indel(q, t):
        return "fuzz"
    if _affix(q, t):
        return "fuzz"
    if _share(q, t):
        return "share"
    return None


# --------------------------------------------------------------- eligibility


def eligible(ev, req_user, req_domains):
    a = ev.get("attributes") or {}
    if ev.get("owner") != req_user:
        return False
    es = a.get("epistemic_status")
    if es is not None and es != "active":
        return False
    if a.get("superseded_by") or a.get("resolved_at"):
        return False
    if a.get("type") == "open_question" or a.get("pinned"):
        return False
    sc = a.get("scope")
    if isinstance(sc, str):
        sc = [sc]
    if sc:
        doms = set()
        for s in sc:
            s = str(s)
            if s == "user:universal":
                return False
            doms.add(s.split(":")[-1])
        if req_domains and not (doms & req_domains):
            return False
    return True


# --------------------------------------------------------------- case model


class Case:
    def __init__(self, data):
        self.events = data.get("events") or []
        req = data.get("request") or {}
        self.req = req
        self.query = req.get("query") or ""
        self.user = req.get("user")
        scope = req.get("scope") or []
        if isinstance(scope, str):
            scope = [scope]
        self.domains = {str(s).split(":")[-1] for s in scope if str(s).strip()}

        self.by_id = {}
        self.elig = {}
        self.phrases = {}      # id -> list of token phrases (name first)
        self.namelen = {}      # id -> token count of the canonical name
        self.content = {}      # id -> token set of the content
        self.df = {}
        for ev in self.events:
            eid = ev.get("id")
            if eid is None:
                continue
            self.by_id[eid] = ev
            self.elig[eid] = eligible(ev, self.user, self.domains)
            a = ev.get("attributes") or {}
            name = [t for t in tok(a.get("canonical_name"))]
            ph = [name] if name else []
            for al in (a.get("aliases") or []):
                at = tok(al)
                if at:
                    ph.append(at)
            content = tok(ev.get("content"))
            self.phrases[eid] = ph
            self.namelen[eid] = len(name)
            self.content[eid] = content
            for t in set(name) | {x for p in ph for x in p} | set(content):
                self.df[t] = self.df.get(t, 0) + 1
        self.n = max(1, len(self.by_id))
        self.maxidf = math.log((self.n + 1) / 0.5)

    def idf(self, t):
        w = math.log((self.n + 1) / (self.df.get(t, 0) + 0.5)) / self.maxidf
        return max(P["idf_floor"], w)


# --------------------------------------------------------------- scoring


def score_event(c, eid, qtok):
    """Lexical score for one event, and whether a name/alias hit is decisive."""
    total = 0.0
    strong = False
    matched = set()

    for pi, ph in enumerate(c.phrases.get(eid) or ()):
        is_name = pi == 0 and c.namelen.get(eid, 0) > 0
        w = P["w_name"] if is_name else P["w_alias"]
        hits = {}   # position -> (weight, kind, query token)
        for pos, t in enumerate(ph):
            best = None
            for q in qtok:
                k = _kind(q, t)
                if k is None:
                    continue
                mul = {"exact": 1.0, "fuzz": P["fuzz"], "share": P["share"]}[k]
                wt = w * mul * (1.0 if pos == 0 else P["head"]) * c.idf(q)
                if best is None or wt > best[0]:
                    best = (wt, k, q)
            if best:
                hits[pos] = best
        if not hits:
            continue
        cov = len(hits) / float(len(ph))
        factor = 1.0 if len(ph) == 1 else cov ** P["cov_exp"]
        for pos, (wt, k, q) in hits.items():
            total += wt * factor
            matched.add(q)
            if cov >= P["strong_cov"]:
                if k == "exact":
                    strong = True
                elif k == "fuzz" and P["strong_fuzz"]:
                    strong = True
                elif k == "share" and P["strong_share"]:
                    strong = True

    # whole-phrase bonus: the query spells out a name or an alias
    qset = set(qtok)
    for ph in c.phrases.get(eid) or ():
        if len(ph) >= 2 and all(t in qset for t in set(ph)):
            total += P["phrase"]
            strong = True

    # content field: exact/fuzzy token matches in the text itself
    body = c.content.get(eid) or ()
    bodyhits = set()
    for t in body:
        for q in qtok:
            if q in bodyhits:
                continue
            k = _kind(q, t) if q != t else "exact"
            if k is None:
                continue
            mul = {"exact": 1.0, "fuzz": P["fuzz"], "share": P["share"]}[k]
            total += P["w_content"] * mul * c.idf(q)
            bodyhits.add(q)
            matched.add(q)
            break
    return total, strong, matched


_RESIDE_Q = re.compile(r"\b(live|lives|living|city|where|reside|resides|resident)\b")
_RESIDE_C = re.compile(r"\b(moved|moving|relocat\w*|liv(?:e|es|ing)|based|resid\w*|settl\w*)\b")


def residence_boost(c, eid):
    if not _RESIDE_Q.search((c.query or "").lower()):
        return 0.0
    if _RESIDE_C.search((c.by_id[eid].get("content") or "").lower()):
        return P["reside"]
    return 0.0


# --------------------------------------------------------------- decision

META = (
    r"open question",
    r"summar",
    r"overview",
    r"unresolved",
    r"what are my .*preferences",
    r"what do you know about me",
)


def is_meta(q):
    s = (q or "").lower()
    return any(re.search(p, s) for p in META)


def solve(data):
    c = Case(data)
    qtok = qtokens(c.query)
    if not qtok or is_meta(c.query):
        return []
    elig_ids = [eid for eid in c.by_id if c.elig[eid]]
    if not elig_ids:
        return []

    scores = {}
    strong = {}
    for eid in c.by_id:
        s, st, _m = score_event(c, eid, qtok)
        scores[eid] = s
        strong[eid] = st

    # supersession transfer: a superseded event lends most of its score to its
    # active successor, which is the evidence in those cases.
    for ev in c.events:
        eid = ev.get("id")
        if eid is None or c.elig.get(eid):
            continue
        a = ev.get("attributes") or {}
        tgt = a.get("superseded_by")
        if not tgt or not c.elig.get(tgt):
            continue
        s = scores.get(eid, 0.0)
        if s > 0:
            scores[tgt] += s * P["sup"]
            if strong.get(eid):
                strong[tgt] = True

    # residence pattern: a turn about moving or living answers a "where" query
    # even with no lexical overlap at all.
    for eid in elig_ids:
        b = residence_boost(c, eid)
        if b:
            scores[eid] += b
            strong[eid] = True

    for eid in elig_ids:
        if not strong[eid] and scores[eid] >= P["strong_min"]:
            strong[eid] = True

    ranked = sorted(elig_ids, key=lambda e: (-scores[e], c.by_id[e].get("sequence", 0)))
    if not ranked or not strong[ranked[0]]:
        return []
    hit = [eid for eid in ranked if scores[eid] > 0][:10]

    # relation expansion: participants of the best hits land in the answer.
    chosen = list(hit)
    seen = set(chosen)
    anchor = set(hit[:3])
    partners = set()
    for eid in anchor:
        a = c.by_id[eid].get("attributes") or {}
        partners.update(a.get("participants") or [])
    extra = []
    for eid in elig_ids:
        if eid in seen:
            continue
        a = c.by_id[eid].get("attributes") or {}
        if eid in partners or anchor & set(a.get("participants") or []):
            extra.append((-(scores[eid] + P["kin"]), c.by_id[eid].get("sequence", 0), eid))
    extra.sort()
    for _s, _q, eid in extra:
        if len(chosen) >= 10:
            break
        chosen.append(eid)
        seen.add(eid)
    return chosen[:10]


# --------------------------------------------------------------- io


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(indir))
    except OSError:
        names = []
    for fn in names:
        if not fn.endswith(".in"):
            continue
        cid = fn[:-3]
        try:
            with open(os.path.join(indir, fn), "r", encoding="utf-8") as fh:
                out = solve(json.load(fh))
        except Exception:
            out = []
        try:
            os.makedirs(outdir, exist_ok=True)
        except OSError:
            pass
        with open(os.path.join(outdir, cid + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out))


if __name__ == "__main__":
    main()
