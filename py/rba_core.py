"""rba_body_ct.core: the rule-based algorithm (RBA) for lung, liver and kidney labels in body CT reports, one report at a time,
with an explanation of every label.

The rule functions (update_dict, search_dis, search_normal) and the word lists are loaded unchanged from the version 1 scripts
in rules/ (D'Anniballe, Tushar, Faryna et al., BMC Med Inform Decis Mak 2022). Only the per-report driver is written here, and
it follows the version 1 main loop:
  1. text: "..." -> "." and ".." -> "."; sections by the first of four patterns (Findings/FINDINGS ... Impression/IMPRESSION,
     greedy, across line breaks).
  2. scope text: findings_only = findings; impression_only = impression; findings_and_impression = both.
  3. every common disease word (needs an organ word in the same sentence), then every organ-specific word; if none was
     counted, the normal-sentence search.
  4. label: abnormal if a counted disease word fired (lung and liver: common and organ-specific words; kidney: common words
     only, exactly as the version 1 kidney script); else normal if a normal sentence was found; else unknown.
Rules "v2" (default) read the same rules without regard to capital letters: section headers in any capitalisation are
accepted when the version 1 header test fails; every sentence is lowercased; and every capital-initial alternative of a
pattern is matched as a whole word in lower case. Rules "v1" reproduce version 1 exactly.
With wrap=True (default), a report without a FINDINGS section followed by an IMPRESSION section is wrapped instead of
skipped (see wrap_report). One line is added to each rule function to record what fired; it changes no decision.
Requires nltk 3.8.1 with the punkt model (run `rba-body-ct setup` once)."""
import ast, functools, inspect, os, re, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = os.path.join(HERE, "rules")
VERSION = "rba-body-ct 2.0.0"
PUNKT_SHA256 = "5cad3758596392364e3be9803dbd7ebeda384b68937b488a01365f5551bb942c"   # tokenizers/punkt/PY3/english.pickle used for validation
SCOPES = ("findings_and_impression", "findings_only", "impression_only")
PATS = (r"(.*)Findings:(.*)Impression:(.*)", r"(.*)FINDINGS:(.*)IMPRESSION:(.*)",
        r"(.*)Findings:(.*)IMPRESSION:(.*)", r"(.*)FINDINGS:(.*)Impression:(.*)")
ORGANS = {  # script, config, organ list, specific list, abnormal counts specific words
    "lung": ("RBA_Lungs.py", "RBA_Lung_Config.py", "LUNG_ORGAN_LIST", "LUNG_DIS_LIST", True),
    "liver": ("RBA_Liver.py", "RBA_Liver_Config.py", "LIVER_ORGAN_LIST", "LIVER_DIS_LIST", True),
    "kidney": ("RBA_Kidneys.py", "RBA_Kidneys_Config.py", "KIDNEYS_ORGAN_LIST", "KIDNEYS_DIS_LIST", False),
}

_VARIANTS = {"v2": "lower2", "lower2": "lower2", "lowercase": "lower2", "v1": "original", "original": "original"}
def _v(variant):
    try:
        return _VARIANTS[variant]
    except KeyError:
        raise ValueError(f"rules must be 'v2' or 'v1', not {variant!r}")

_punkt = None
def _tokenizer():
    global _punkt
    if _punkt is None:
        try:
            import nltk
            from nltk.tokenize import sent_tokenize
            nltk.data.find("tokenizers/punkt/PY3/english.pickle")
        except LookupError:
            raise RuntimeError("The punkt sentence model is missing. Run `rba-body-ct setup` once (or python -m rba_body_ct setup).") from None
        if nltk.__version__ != "3.8.1":
            warnings.warn(f"nltk {nltk.__version__} is installed; rba-body-ct was validated with nltk 3.8.1. Sentence splits, and so labels, may differ.")
        _punkt = sent_tokenize
    return _punkt

@functools.lru_cache(maxsize=4096)
def sent_tokenize(text):
    return _tokenizer()(text)

# ---- rules v2: capital-initial pattern alternatives matched as whole words in lower case
def _split_alts(p):
    """Top-level alternatives of a pattern (same parser as _lcpat)."""
    alts, cur, depth, br, i = [], "", 0, False, 0
    while i < len(p):
        ch = p[i]
        if ch == "\\":
            cur += p[i:i + 2]; i += 2; continue
        if br: br = ch != "]"
        elif ch == "[": br = True
        elif ch == "(": depth += 1
        elif ch == ")": depth -= 1
        if ch == "|" and depth == 0 and not br: alts.append(cur); cur = ""
        else: cur += ch
        i += 1
    alts.append(cur)
    return alts

def readable(p):
    """Built-in pattern as a short list of words for people (display only)."""
    out = []
    for a in _split_alts(p):
        w = a.replace("(\\w|\\s|,)*", " … ").replace("\\s+", " ").replace("\\s*", " ").replace("\\s", " ").replace("*", "")
        w = re.sub(r"\s+", " ", w).strip().lower()
        if w and w not in out: out.append(w)
    return out

@functools.lru_cache(maxsize=None)
def _lcpat(p):
    alts, cur, depth, br, i = [], "", 0, False, 0
    while i < len(p):
        ch = p[i]
        if ch == "\\":
            cur += p[i:i + 2]; i += 2; continue
        if br:
            br = ch != "]"
        elif ch == "[":
            br = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "|" and depth == 0 and not br:
            alts.append(cur); cur = ""
        else:
            cur += ch
        i += 1
    alts.append(cur)
    out = []
    for a in alts:
        low = re.sub(r"(?<!\\)[A-Z]", lambda m: m.group(0).lower(), a)
        out.append(("\\b" + low) if a[:1].isupper() else low)
    return "|".join(out)

def _rbs(p, s):
    return re.search(_lcpat(p), s)

def _load_config(path):
    ns = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning); warnings.simplefilter("ignore", DeprecationWarning)
        exec(compile(open(path, encoding="utf-8").read(), path, "exec"), ns)
    return ns

def _functions(script, variant):
    """Source of update_dict, search_dis, search_normal from the original script, with the trace line (and the v2 changes)."""
    src = open(os.path.join(RULES, script), encoding="utf-8").read()
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning); warnings.simplefilter("ignore", DeprecationWarning)
        tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("update_dict", "search_dis", "search_normal"):
            f = ast.get_source_segment(src, node)
            if variant == "lower2":
                assert f.count("sentence_list = sent_tokenize(a)") <= 1
                f = f.replace("sentence_list = sent_tokenize(a)", "sentence_list = [' ' + _s.lower() for _s in sent_tokenize(a)]")
                f = re.sub(r"re\.search\((\w+), sent\)", r"_rbs(\1, sent)", f)
            lines = f.split("\n"); new = []
            for ln in lines:
                new.append(ln)
                ind = ln[:len(ln) - len(ln.lstrip())]
                if node.name == "search_dis" and re.match(r"\s*deny = (re\.search|_rbs)\(deny_re, sent\)\s*$", ln):
                    new[-1] = ln.replace("(deny_re, sent)", "(deny_re + _EXTRA_DENY, sent)")   # _EXTRA_DENY is "" unless the user adds deny words
                    new.append(ind + "_TRACE.append(('dis', dis_name, is_specific, sent, organ_sub, disease, deny, deny_re))")
                if node.name == "search_normal" and re.match(r"\s*length_of_sentence\s*=\s*len\(sent\.split\(\)\)\s*$", ln):
                    new.append(ind + "_TRACE.append(('normal', sent, normal_n, normal_adj, organ_n, organ_adj, other_normal, length_of_sentence, normal_n_re, normal_adj_re, other_normal_re))")
            f = "\n".join(new)
            if node.name != "update_dict":
                assert "_TRACE.append" in f, (script, node.name)
            out.append(f)
    assert len(out) == 3, (script, len(out))
    return "\n\n".join(out)

@functools.lru_cache(maxsize=None)
def _organ(organ, variant):
    script, cfg, ol, sl, spec_abn = ORGANS[organ]
    c = _load_config(os.path.join(RULES, cfg))
    ns = {"re": re, "sent_tokenize": sent_tokenize, "_rbs": _rbs, "_TRACE": [], "organ_try_list": [], "disease_list": [],
          "kid_den": [], "kidn": [], "kidney_dis": [], "_EXTRA_DENY": ""}   # module-level lists the original functions append to
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning); warnings.simplefilter("ignore", DeprecationWarning)   # '\s' in non-raw strings of the original scripts; value unchanged
        exec(compile(_functions(script, variant), script + ":" + variant, "exec"), ns)
    wants_id = {f: "sentence_dis_dict_with_id" in inspect.signature(ns[f]).parameters for f in ("search_dis", "search_normal")}
    return {"ns": ns, "organ_list": c[ol], "common": list(c["COMMON_DIS_LIST"]), "specific": list(c[sl]), "spec_abn": spec_abn, "wants_id": wants_id}

def split_sections(text, variant="v2"):
    """Returns (txt, match) as the scripts do: txt after the dot fixes (and the v2 header rewrite); match None = skipped."""
    variant = _v(variant)
    txt = re.sub(r"\.\.", ".", re.sub(r"\.\.\.", ".", text))
    if variant == "lower2" and not any(re.match(p, txt, re.DOTALL) for p in PATS):
        txt = re.sub(r"(?i)\bfindings\s*:", "FINDINGS:", txt); txt = re.sub(r"(?i)\bimpression\s*:", "IMPRESSION:", txt)
    for p in PATS:
        m = re.match(p, txt, re.DOTALL)
        if m is not None:
            return txt, m
    return txt, None

# ---- reports without the FINDINGS ... IMPRESSION pair: wrap instead of skip (headers found in any
#      capitalisation). The wrapped text is what the rules read.
_COMB = re.compile(r"FINDINGS\s*(?:/|AND|&)\s*IMPRESSION\s*:", re.I)
_F = re.compile(r"\bfindings\s*:", re.I)
_I = re.compile(r"\bimpression\s*:", re.I)
WRAP_NOTES = {
    "impression_only": "No FINDINGS section. The IMPRESSION text was read as the impression; an empty FINDINGS header was added.",
    "combined_header": "One combined FINDINGS/IMPRESSION section. Its text was read as the findings; an empty IMPRESSION header was added.",
    "findings_only": "No IMPRESSION section. The FINDINGS text was read as the findings; an empty IMPRESSION header was added.",
    "impression_first": "IMPRESSION came before FINDINGS. The two sections were put back in the usual order.",
    "no_header": "No section headers. The whole text was read as the findings; FINDINGS and IMPRESSION headers were added.",
}

def wrap_report(text):
    """(wrapped_text, mode) for a report the section patterns cannot split. Text before a single header is not read."""
    t = text
    cm, fm, im = _COMB.search(t), _F.search(t), _I.search(t)
    if cm: how, fin, imp = "combined_header", t[cm.end():], ""
    elif fm and im and im.start() < fm.start(): how, fin, imp = "impression_first", t[fm.end():], t[im.end():fm.start()]
    elif im and not fm: how, fin, imp = "impression_only", "", t[im.end():]
    elif fm and not im: how, fin, imp = "findings_only", t[fm.end():], ""
    else: how, fin, imp = "no_header", t, ""
    return f"FINDINGS:\n{fin.strip()}\n\nIMPRESSION:\n{imp.strip()}", how

def scope_text(m, scope):
    if scope == "impression_only": return m.group(3)
    if scope == "findings_and_impression": return m.group(2) + "\n" + m.group(3)
    return m.group(2)

# ---------------------------------------------------------------- user dictionary; empty = the published rules
OVERRIDE = {}   # organ -> {"organ_words": [...], "organ_words_normal": [...], "common": [...], "specific": [...], "extra_deny": [...]}
NORMAL_MAX_WORDS = {"lung": 10, "liver": 15, "kidney": 15}

def _lists(organ, variant):
    O = _organ(organ, variant); ov = OVERRIDE.get(organ, {})
    ol = O["organ_list"]
    organ_list = [ol[0], list(ov.get("organ_words_normal", ol[1])), list(ov.get("organ_words", ol[2]))]
    extra = [w.strip() for w in ov.get("extra_deny", []) if w.strip()]
    # extra deny words are plain words or phrases (escaped; any run of spaces matches \s+), matched as whole words in the lowercased sentence
    ed = ("|" + "|".join(r"\b" + r"\s+".join(re.escape(p) for p in w.lower().split()) + r"\b" for w in extra)) if extra else ""
    return organ_list, list(ov.get("common", O["common"])), list(ov.get("specific", O["specific"])), ed

def dictionary(organ, variant="v2"):
    """Current word lists (editable), plus the built-in patterns (read only) taken from the rule code itself."""
    variant = _v(variant)
    O = _organ(organ, variant); ol, common, specific, _ = _lists(organ, variant)
    ns = O["ns"]; ns["_TRACE"].clear(); ns["_EXTRA_DENY"] = ""
    for k in ("organ_try_list", "disease_list", "kid_den", "kidn", "kidney_dis"): ns[k].clear()
    kd = {"sentence_dis_dict_with_id": {}} if O["wants_id"]["search_dis"] else {}
    kn = {"sentence_dis_dict_with_id": {}} if O["wants_id"]["search_normal"] else {}
    ns["search_dis"](0, dis_name="zzzq", is_specific=1, organ_list=O["organ_list"], report=["r", None, "Zzzq."], organ_dis_dict={}, write_dict={}, sentence_dis_dict={}, **kd)
    ns["search_normal"](organ_list=O["organ_list"], report=["r", None, "Zzzq."], organ_dis_dict={}, write_dict={}, sentence_dis_dict={}, **kn)
    deny = next(x[7] for x in ns["_TRACE"] if x[0] == "dis"); nor = next(x for x in ns["_TRACE"] if x[0] == "normal")
    ns["_TRACE"].clear()
    return {"organ": organ, "organ_name": O["organ_list"][0], "organ_words": ol[2], "organ_words_normal": ol[1], "common": common,
            "specific": specific, "extra_deny": list(OVERRIDE.get(organ, {}).get("extra_deny", [])),
            "specific_counted": ORGANS[organ][4], "normal_max_words": NORMAL_MAX_WORDS[organ],
            "builtin_deny": readable(deny.replace("zzzq", "<word>").replace("Zzzq", "<word>")), "builtin_normal": readable(nor[8]),
            "builtin_normal_no_abnormality": readable(nor[9]), "builtin_normal_blockers": readable(nor[10]),
            "defaults": {"organ_words": O["organ_list"][2], "organ_words_normal": O["organ_list"][1], "common": O["common"], "specific": O["specific"], "extra_deny": []},
            "edited": bool(OVERRIDE.get(organ))}

def set_dictionary(organ, lists):
    """Replace the editable lists for one organ (dict with any of the keys of OVERRIDE). Every entry must compile as a regex."""
    clean = {}
    for k in ("organ_words", "organ_words_normal", "common", "specific", "extra_deny"):
        if k in lists:
            words = [w.strip() for w in lists[k] if isinstance(w, str) and w.strip()]
            for w in words:
                if k != "extra_deny": re.compile(w)   # raises re.error for an invalid pattern; deny words are escaped
            clean[k] = words
    O = _organ(organ, "lower2"); base = {"organ_words": O["organ_list"][2], "organ_words_normal": O["organ_list"][1], "common": O["common"], "specific": O["specific"], "extra_deny": []}
    clean = {k: v for k, v in clean.items() if list(v) != list(base[k])}
    if clean: OVERRIDE[organ] = clean
    else: OVERRIDE.pop(organ, None)
    return bool(clean)

def reset_dictionary(organ=None):
    if organ: OVERRIDE.pop(organ, None)
    else: OVERRIDE.clear()

def classify_organ(organ, stext, variant="v2", rid="r"):
    """Label one scope text for one organ. Returns label, terms (every disease word that fired) and the trace."""
    variant = _v(variant)
    O = _organ(organ, variant); ns = O["ns"]
    organ_list, common, specific, ed = _lists(organ, variant); ns["_EXTRA_DENY"] = ed
    for k in ("_TRACE", "organ_try_list", "disease_list", "kid_den", "kidn", "kidney_dis"): ns[k].clear()
    report = [rid, None, stext]
    d, wd, sd = {}, {}, {}
    kd = {"sentence_dis_dict_with_id": {}} if O["wants_id"]["search_dis"] else {}
    kn = {"sentence_dis_dict_with_id": {}} if O["wants_id"]["search_normal"] else {}
    flag = 0
    for spec, lst in ((0, common), (1, specific)):
        for dis in lst:
            r = ns["search_dis"](flag, dis_name=dis, is_specific=spec, organ_list=organ_list, report=report,
                                 organ_dis_dict=d, write_dict=wd, sentence_dis_dict=sd, **kd)
            d, wd, flag = r[0], r[1], r[2]
    if flag == 0:
        ns["search_normal"](organ_list=organ_list, report=report, organ_dis_dict=d, write_dict=wd, sentence_dis_dict=sd, **kn)
    counted = common + (specific if O["spec_abn"] else [])
    if any(rid in d.get(k, []) for k in counted): label = "abnormal"
    elif rid in d.get("normal", []): label = "normal"
    else: label = "unknown"
    terms = sorted(k for k, v in d.items() if k != "normal" and rid in v)
    return {"label": label, "terms": terms, "caught": {k: sd[k][-1] for k in terms if sd.get(k)},
            "normal_sentence": sd["normal"][-1] if label == "normal" and sd.get("normal") else None,
            "trace": list(ns["_TRACE"]), "specific": set(specific)}

# ---------------------------------------------------------------- explanation with character positions
def _sentence_spans(a):
    """Sentences of the scope text with their start positions in it."""
    out, cur = [], 0
    for s in sent_tokenize(a):
        k = a.find(s, cur)
        if k < 0: k = a.find(s)
        out.append((s, k)); cur = k + len(s) if k >= 0 else cur
    return out

def _span(m, shift):
    if m is None: return None
    s, e = m.span(); g = m.group(0)
    s += len(g) - len(g.lstrip())                      # patterns that start with \s: highlight the word, not the space
    return [max(0, s - shift), max(0, e - shift)] if e > s else None

def explain(text, variant="v2", scopes=SCOPES, organs=("lung", "liver", "kidney"), wrap=True):
    """Labels for every organ and scope, plus evidence with character positions in `txt` (the text as the RBA reads it).
    wrap=True: a report without the FINDINGS ... IMPRESSION pair is wrapped (wrap_report) instead of skipped."""
    variant = _v(variant)
    txt, m = split_sections(text, variant)
    wrapped, added = None, []
    if m is None and wrap:
        w, wrapped = wrap_report(text)
        txt, m = split_sections(w, variant)
        added = [[0, len("FINDINGS:")], [txt.find("IMPRESSION:", len("FINDINGS:")), txt.find("IMPRESSION:", len("FINDINGS:")) + len("IMPRESSION:")]]
        if wrapped == "impression_first": added = []      # both headers were in the report; only their order changed
        elif wrapped in ("findings_only", "combined_header"): added = added[1:]
        elif wrapped == "impression_only": added = added[:1]
    res = {"version": VERSION, "variant": variant, "text": txt, "skipped": m is None, "sections": None, "scopes": {},
           "custom_dictionary": sorted(OVERRIDE), "wrapped": wrapped, "wrap_note": WRAP_NOTES.get(wrapped), "added_headers": added}
    if m is None:
        return res
    res["sections"] = {"before": list(m.span(1)), "findings": list(m.span(2)), "impression": list(m.span(3))}
    for sc in scopes:
        a = scope_text(m, sc)
        def to_txt(p):                                  # position in scope text -> position in txt
            if sc == "impression_only": return m.start(3) + p
            if sc == "findings_only": return m.start(2) + p
            g2 = len(m.group(2))
            return m.start(2) + p if p <= g2 else m.start(3) + (p - g2 - 1)
        sents = _sentence_spans(a)
        tr = {}
        for k, (s, _) in enumerate(sents):
            key = (" " + s.lower()) if variant == "lower2" else s
            tr.setdefault(key, k)
        shift = 1 if variant == "lower2" else 0
        def loc(sent, mm):
            k = tr.get(sent)
            if k is None: return None, None
            s0 = sents[k][1]; sp = _span(mm, shift) if mm is not None else None
            lead = len(sents[k][0]) - len(sents[k][0].lstrip())          # highlight the sentence without leading line breaks
            sent_span = [to_txt(s0 + lead), to_txt(s0 + len(sents[k][0].rstrip()))]
            return sent_span, ([to_txt(s0 + sp[0]), to_txt(s0 + sp[1])] if sp else None)
        S = {}
        for o in organs:
            r = classify_organ(o, a, variant)
            ev, denied, no_organ, normal = [], [], [], []
            seen_d, seen_n = set(), set()
            caught_sent = {k: v for k, v in r["caught"].items()}
            for t in r["trace"]:
                if t[0] == "dis":
                    _, dis, spec, sent, org, disease, deny = t[:7]
                    if disease is None: continue
                    ss, ds = loc(sent, disease)
                    if ss is None: continue
                    if dis in caught_sent and caught_sent[dis] == sent and dis not in {e["term"] for e in ev}:
                        ev.append({"term": dis, "specific": bool(spec), "sentence": ss, "match": ds, "organ_match": loc(sent, org)[1] if org else None,
                                   "counted": (not spec) or ORGANS[o][4]})
                    elif deny is not None and (spec or org is not None) and (dis, ss[0]) not in seen_d:
                        seen_d.add((dis, ss[0])); denied.append({"term": dis, "sentence": ss, "match": ds, "deny": loc(sent, deny)[1]})
                    elif not spec and org is None and deny is None and (dis, ss[0]) not in seen_n:
                        seen_n.add((dis, ss[0])); no_organ.append({"term": dis, "sentence": ss, "match": ds})
                elif t[0] == "normal" and r["normal_sentence"] is not None and t[1] == r["normal_sentence"] and not normal:
                    _, sent, nn, na, on, oa, other, ln = t[:8]
                    ss, ms = loc(sent, nn if (nn is not None and on is not None) else na)
                    if ss: normal.append({"sentence": ss, "match": ms, "organ_match": loc(sent, on if (nn is not None and on is not None) else oa)[1]})
            note = None
            if o == "kidney" and r["label"] == "unknown" and r["terms"]:
                note = "Kidney-specific term found (" + ", ".join(r["terms"]) + "). The original kidney script does not count these terms as abnormal, so the label stays unknown."
            S[o] = {"label": r["label"], "terms": r["terms"], "evidence": ev, "normal": normal, "denied": denied[:20],
                    "no_organ_word": no_organ[:20], "note": note}
        res["scopes"][sc] = S
    return res

def labels(text, variant="v2", scopes=SCOPES, organs=("lung", "liver", "kidney"), wrap=True):
    """Labels and matched terms only (fast path). Keys <organ>_<scope> and <organ>_<scope>_terms, plus "wrapped" (mode or "")."""
    variant = _v(variant)
    txt, m = split_sections(text, variant)
    wrapped = ""
    if m is None and wrap:
        w, wrapped = wrap_report(text)
        txt, m = split_sections(w, variant)
    out = {"wrapped": wrapped}
    for sc in scopes:
        for o in organs:
            if m is None:
                out[f"{o}_{sc}"] = "skipped"; out[f"{o}_{sc}_terms"] = ""; continue
            r = classify_organ(o, scope_text(m, sc), variant)
            out[f"{o}_{sc}"] = r["label"]; out[f"{o}_{sc}_terms"] = "|".join(r["terms"])
    return out
