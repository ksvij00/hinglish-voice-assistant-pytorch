"""Turns what you said (English, Hindi or Hinglish, either script) into a command.
Pure text logic: nothing in this file touches the laptop or the internet."""
import re
from datetime import datetime, timedelta
from difflib import SequenceMatcher

CONS = dict(zip("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ",
    "k kh g gh n ch chh j jh n t th d dh n t th d dh n p f b bh m y r l v sh sh s h l".split()))
VOW = {"अ":"a","आ":"a","इ":"i","ई":"i","उ":"u","ऊ":"u","ए":"e","ऐ":"ai","ओ":"o","औ":"au","ऑ":"o","ऍ":"e","ऋ":"ri"}
MATRA = {"ा":"a","ि":"i","ी":"i","ु":"u","ू":"u","े":"e","ै":"ai","ो":"o","ौ":"au","ॉ":"o","ॅ":"e","ृ":"ri"}
NUKTA = {"क़":"क","ख़":"ख","ग़":"ग","ज़":"ज","ड़":"ड","ढ़":"ढ","फ़":"फ","य़":"य"}


def romanise(text):
    """Devanagari -> simple Roman spelling. Roman text passes through unchanged."""
    for a, b in NUKTA.items():
        text = text.replace(a, b)
    text = text.replace("\u093c", "").replace("।", " ")
    text = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    return re.sub(r"[\u0900-\u097f]+", lambda m: _word(m.group()), text)


def _word(w):
    u = []  # [kind, text]; kind: C consonant, V vowel, S inherent 'a'
    for i, c in enumerate(w):
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if c in CONS:
            u.append(["C", CONS[c]])
            if nxt not in MATRA and nxt != "्":
                u.append(["S", "a"])
        elif c in VOW:
            u.append(["V", VOW[c]])
        elif c in MATRA:
            u.append(["V", MATRA[c]])
        elif c in "ंँ":
            u.append(["N", "n"])
    if len(u) > 2 and u[-1][0] == "S":
        u.pop()
    i = 2
    while i < len(u) - 2:
        if (u[i][0] == "S" and u[i-1][0] == "C" and u[i-2][0] in "VS"
                and u[i+1][0] == "C" and u[i+2][0] in "VS"):
            u.pop(i)
        i += 1
    return "".join(t for _, t in u)


def skeleton(s):
    """Sound-alike key, so 'क्रोम' / 'krom' / 'Chrome' all become 'krm'."""
    s = romanise(s).lower()
    s = re.sub(r"[^a-z0-9]", "", s)
    s = s.replace("ph", "f").replace("ck", "k").replace("x", "ks")
    s = re.sub(r"c(?=[eiy])", "s", s)
    s = s.replace("c", "k").replace("q", "k").replace("z", "j").replace("w", "v")
    s = re.sub(r"(.)\1+", r"\1", s)
    s = s[:1] + re.sub(r"[aeiouyh]", "", s[1:])
    s = re.sub(r"^[aeiou]", "", s) or s
    return s


def similarity(a, b):
    a, b = romanise(a).lower().strip(), romanise(b).lower().strip()
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    plain = SequenceMatcher(None, a, b).ratio()
    ka, kb = skeleton(a), skeleton(b)
    sound = 0.0
    if min(len(ka), len(kb)) >= 3:
        sound = SequenceMatcher(None, ka, kb).ratio() * 0.95
    whole = 0.0
    if len(a) >= 3 and re.search(r"\b" + re.escape(a) + r"\b", b):
        whole = 0.9
    elif len(ka) >= 3 and ka in [skeleton(t) for t in re.split(r"[^a-z0-9]+", b) if t]:
        whole = 0.88
    return max(plain, sound, whole)


def best_match(query, names, floor=0.78):
    """Best name for a spoken query; shorter names win ties."""
    scored = sorted(((similarity(query, n), -len(n), n) for n in names), reverse=True)
    return scored[0][2] if scored and scored[0][0] >= floor else None


NUM = {}
for _i, _words in enumerate("""zero shunya|one ek|two do|three teen tin|four char chaar|five panch paanch|six chhe chhah chah|
seven saat sat|eight aath ath|nine nau|ten das|eleven gyarah gyara|twelve barah bara|thirteen terah|fourteen chaudah|
fifteen pandrah pandra|sixteen solah|seventeen satrah|eighteen atharah|nineteen unnis|twenty bis bees""".replace("\n", "").split("|")):
    for _w in _words.split():
        NUM[_w] = _i
NUM.update({"thirty": 30, "tis": 30, "tees": 30, "forty": 40, "chalis": 40, "chaalis": 40, "fifty": 50, "pachas": 50,
            "pachaas": 50, "sixty": 60, "sath": 60, "saath": 60, "hundred": 100, "sau": 100, "paintalis": 45})
_N = r"(\d+|" + "|".join(sorted(NUM, key=len, reverse=True)) + r")"


def number(s):
    return int(s) if s.isdigit() else NUM[s]


MIN = r"(?:minutes?|minat|minut|mins?|minton|minaton)"
HOUR = r"(?:hours?|ghante|ghanta|ghanton)"
OCLOCK = r"(?:baje|o'?clock|bje)"


def parse_when(s, now):
    """Returns (datetime or None, text with the time words removed)."""
    m = re.search(r"\b(?:in |after )?(?:half an hour|aadhe? " + HOUR + "|adhe? " + HOUR + r")\b(?: (?:baad|bad|mein|men|me))?", s)
    if m:
        return now + timedelta(minutes=30), s[:m.start()] + s[m.end():]
    m = re.search(r"\b(?:in |after )?" + _N + r" (" + MIN + "|" + HOUR + r")\b(?: (?:baad|bad|mein|men|me)\b)?", s)
    if m:
        n = number(m.group(1))
        d = timedelta(minutes=n) if re.fullmatch(MIN, m.group(2)) else timedelta(hours=n)
        return now + d, s[:m.start()] + s[m.end():]

    day = 0
    dm = re.search(r"\b(day after tomorrow|parson|parso|tomorrow|kal|today|aaj|aj)\b", s)
    if dm:
        day = {"day after tomorrow": 2, "parson": 2, "parso": 2, "tomorrow": 1, "kal": 1}.get(dm.group(1), 0)
        s = s[:dm.start()] + s[dm.end():]
    part = None
    pm = re.search(r"\b(?:in the |ko )?(subah|morning|dopahar|dopahr|afternoon|sham|shaam|evening|raat|rat|tonight|night)\b(?: ko\b)?", s)
    if pm:
        w = pm.group(1)
        part = ("am" if w in ("subah", "morning") else "noon" if w[0] == "d" or w == "afternoon"
                else "eve" if w in ("sham", "shaam", "evening") else "night")
        s = s[:pm.start()] + s[pm.end():]
    s = re.sub(r"\s+", " ", s)
    frac = r"(?:(sadhe|saadhe|sava|sawa|savva|paune) )?"
    m = (re.search(r"\b(?:at )?" + frac + _N + r"(?:[:.](\d\d))? ?(a\.?m\b\.?|p\.?m\b\.?|" + OCLOCK + r")(?: ko\b)?", s)
         or re.search(r"\bat " + frac + _N + r"(?:[:.](\d\d))?()\b", s)
         or re.search(r"\b" + frac + r"(\d{1,2}):(\d\d)()\b", s))
    if not m:
        if not (dm and day) and not part:
            return None, s
        h = {"am": 9, "noon": 14, "eve": 18, "night": 21}.get(part, 9)
        t = (now + timedelta(days=day)).replace(hour=h, minute=0, second=0, microsecond=0)
        return (t if t > now else t + timedelta(days=1)), s
    h, mi = number(m.group(2)), int(m.group(3) or 0)
    if h > 23 or mi > 59:
        return None, s
    mer = (m.group(4) or "").replace(".", "")
    s = s[:m.start()] + s[m.end():]
    exact = h > 12 or mer in ("am", "pm") or part is not None
    if mer == "pm" and h < 12:
        h += 12
    elif mer == "am" and h == 12:
        h = 0
    elif mer not in ("am", "pm"):
        if part in ("noon", "eve") and h < 12:
            h += 12
        elif part == "night":
            if h == 12:
                h, day = 0, day + 1
            elif 6 <= h < 12:
                h += 12
        elif part is None and day and 1 <= h <= 7:
            h += 12          # "kal 5 baje" is far more likely 5 pm
            exact = True
    t = (now + timedelta(days=day)).replace(hour=h, minute=mi, second=0, microsecond=0)
    f = m.group(1)
    if f:
        t += timedelta(minutes={"sad": 30, "saa": 30, "sav": 15, "saw": 15, "pau": -15}[f[:3]])
    if t <= now and not day:
        t += timedelta(hours=12) if (not exact and t + timedelta(hours=12) > now) else timedelta(days=1)
    return t, s


OPEN = r"(?:khol|kholo|kholiye|kholna|open|opan|launch|start|chala|chalao|chalu|strat|start)"
AUX = r"(?:kar|karo|kariye|karna|karen|kar do|kar dijiye|do|dena|dijiye|de|dijie|please|pliz|plij|na|zara|jara)"
CLOSE = r"(?:band|bandh|close|kloj|quit)"
FIND = r"(?:dhundo|dhundho|dhoondo|dhoondho|dhundh|dhund|dhoond|find|search|sarch|khojo|khoj|dikhao|show)"
FILEW = r"(?:files?|fail|fails|documents?|dokyument|folder|foldar|pdf|pidief)"


def clean(text):
    s = romanise(text).lower()
    s = re.sub(r"[,!?;\"“”]|\.(?!\w)", " ", s)
    s = re.sub(r"^\s*(?:(?:hey|he|hi|hello|ok|are|arre)\s+)?(?:jarvis|jarvish|jarwis|jarvi)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _target(s, verb):
    s = re.sub(r"\b" + verb + r"\b(?: " + AUX + r"\b)*", " ", s)
    s = re.sub(r"\b(?:please|pliz|plij|zara|jara|mera|meri|mere|my|the|ko|app|aip|wala|wali|vala|vali|mujhe|can you|could you|kya tum|named|called|naam|nam|ki|ka|ke)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def understand(text, now=None):
    """Returns (intent, details). Anything not recognised as a command is 'chat'."""
    now = now or datetime.now()
    s = clean(text)
    has = lambda p: re.search(r"\b(?:" + p + r")\b", s) is not None
    if not s or re.fullmatch(r"(kuchh? na?hin?|nothing|never ?mind|cancel|kainsal|rehne do|rahne do|chhodo|chodo|stop|chup)", s):
        return "nothing", {}

    if has(r"yad dila\w*|yaad dila\w*|yad kara\w*|yaad kara\w*|remind(?: me)?|rimaind|reminders?|rimaindars?|rimaindar|alarm|alarm laga\w*"):
        if has(r"reminders?|rimaindars?|alarms?|alarm") and has(r"delete|dilit|clear|hata|hatao|hata do|cancel|kainsal"):
            return "reminders_clear", {}
        when, rest = parse_when(s, now)
        if when is None and has(r"kya|kaun|kaunse|konse|batao|bata|list|show|dikhao|what|which|kitne|mere|my"):
            if has(r"reminders?|rimaindars?|rimaindar|alarms?"):
                return "reminders_list", {}
        rest = re.sub(r"\b(yaa?d (?:dila|kara)\w*|remind me|remind|rimaind|(?:set )?(?:a |an )?(?:reminder|rimaindar|alarm)|laga\w*|set|mujhe|please|pliz|kar do|karo|kar|do|dena|dijiye)\b", " ", rest)
        rest = re.sub(r"\s+", " ", rest).strip()
        rest = re.sub(r"^(?:(?:to|that|ki|ke liye|for|about|ko)\s+)+|(?:\s+(?:ka|ke liye|ke bare mein|ki|ko|at|for|ke))+$", "", rest).strip()
        rest = "" if rest in ("to", "ka", "ki", "ke liye", "for", "ko") else rest
        return "reminder_add", {"when": when, "what": rest}

    if has(r"good morning|gud morning|gud morning|suprabhat|briefing|brifing|aaj ka (?:din|plan|schedule|shedyul)|aj ka (?:din|plan|schedule|shedyul)"):
        return "briefing", {}
    if re.search(r"\b(?:kya (?:time|taim|samay|vakt|waqt)|(?:time|taim|samay|vakt|waqt) (?:kya|ho|hua|batao|bata)|what time is it|what(?:'s| is) the time$|kitne baje h|kitne baj[ea]? (?:rahe|gaye)|tell me the time$)", s):
        return "time", {}
    if re.search(r"\b(?:aa?j (?:kya |ki |kaun ?si |kaun ?sa )+(?:date|det|tarikh|tareekh|din)|what(?:'s| is) (?:the |today'?s )?(?:date|day)(?: today)?$|(?:date|tarikh|tareekh) (?:kya|batao|bata))", s):
        return "date", {}
    if has(r"battery|baitari|baitri|betri|charge kitna|charging kitni"):
        return "battery", {}

    if has(r"volume|volyum|valyum|volum|awaaz|awaz|avaj|aavaaz|avaaz"):
        m = re.search(r"\b" + _N + r"\b(?! (?:volume|kar do$))", re.sub(r"\b(?:kar|badha|ghata|kam) do\b", " ", s))
        if has(r"mute|myut|band"):
            return "mute", {}
        up = has(r"badha\w*|badh|up|increase|tez|tej|jyada|zyada|raise|loud|louder|full|ful")
        down = has(r"kam|ghata\w*|down|daun|decrease|dhire|dheere|dhima|low|lower|reduce")
        if has(r"full|ful|max|maximum"):
            return "volume_set", {"level": 100}
        if m and not (up or down) or (m and has(r"tak|to|par|pe")):
            return "volume_set", {"level": min(100, number(m.group(1)))}
        if up or down:
            return "volume_step", {"by": 10 if up else -10}
    if re.fullmatch(r"(?:please )?(?:un)?(?:mute|myut)(?: " + AUX + r")*", s):
        return "mute", {}
    if has(r"screen ?shot|skrinshot|skrin shot"):
        return "screenshot", {}
    gadget = r"(?:laptop|laiptop|laptap|computer|kampyutar|system|sistam|pc|pisi|screen|skrin|windows)"
    if has(gadget) or len(s.split()) <= 3:
        if has(r"shut ?down|shatdaun|shat daun|turn off|switch off") or (has(gadget) and has(r"band") and not has(r"screen|skrin")):
            return "shutdown", {}
        if has(r"restart|ristart|reboot"):
            return "restart", {}
        if has(r"lock|lok"):
            return "lock", {}
        if has(r"sleep|slip|sula do"):
            return "sleep", {}

    yt = r"(?:youtube|yutyub|yutub|you tube)"
    if has(yt):
        q = re.sub(r"\b(?:" + yt + r"|par|pe|on|mein|men|play|ple|laga|lagao|" + FIND + "|" + OPEN + r")\b", " ", s)
        q = _target(q, AUX)
        if not has(CLOSE):
            return ("youtube", {"query": q}) if q else ("open", {"name": "youtube"})
    if has(r"google|gugal|gugl|internet|intarnet|web") and has(FIND + r"|google karo|gugal karo|google"):
        q = re.sub(r"\b(?:google|gugal|gugl|internet|intarnet|web|par|pe|on|for|mein|men|" + FIND + "|" + OPEN + r")\b", " ", s)
        q = _target(q, AUX)
        if q and not has("chrome|krom|" + CLOSE) and (has(FIND) or has(r"(?:google|gugal) (?:karo|kar do)") or s.startswith("google ")):
            return "web", {"query": q}

    if has(FILEW) and (has(FIND) or has(OPEN) or has(r"kahan|where|chahiye")):
        kind = "folder" if has(r"folder|foldar") else "pdf" if has(r"pdf|pidief") else ""
        strip = r"(?:folder|foldar)" if kind == "folder" else FILEW
        q = re.sub(r"\b(?:" + strip + r"|kahan|hai|where|is|chahiye|for|and|aur|" + OPEN + r")\b", " ", s)
        q = _target(_target(q, FIND), AUX)
        return "file", {"query": q, "kind": kind}
    if re.match(r"(?:please )?(?:find|dhundo|dhundho|dhoondo|khojo)\b", s) or re.search(r"\b(?:dhundo|dhundho|dhoondo|dhoondho|dhundh do|khojo)$", s):
        return "file", {"query": _target(s, FIND), "kind": ""}

    end = r"(?: " + AUX + r")*$"
    if len(s.split()) <= 7:
        if re.match(r"(?:please )?(?:close|quit) \S", s) or re.search(r"\S " + CLOSE + end, s):
            return "close", {"name": _target(s, CLOSE)}
        if re.match(r"(?:please |can you |could you )?(?:open|launch|start) \S", s) or re.search(r"\S " + OPEN + end, s):
            t = _target(s, OPEN)
            if t:
                return "open", {"name": t}
    return "chat", {"text": text.strip()}


def is_yes(text):
    s = clean(text)
    if re.search(r"\b(?:na?hin?|na|no|mat|cancel|ruko|don'?t)\b", s):
        return False
    return re.search(r"\b(?:haa?n|ha|yes|yas|yeah|ji|ok|okay|oke|kar do|confirm|bilkul|sure)\b", s) is not None


def which_choice(text, n):
    s = clean(text)
    for i, p in enumerate([r"pah?e?hl[aei]|pahal[aei]|first|one|ek|1", r"du?oo?sr[aei]|dusr[aei]|second|two|do|2", r"tee?i?sr[aei]|third|three|teen|tin|3"]):
        if i < n and re.search(r"\b(?:" + p + r")\b", s):
            return i
    return None


def rank_files(query, paths):
    """paths: list of (full path, modified time). Best first; only real matches are returned."""
    words = [w for w in re.split(r"[^a-z0-9]+", romanise(query).lower()) if len(w) > 1 or w.isdigit()]
    if not words:
        return []
    keys = [(w, skeleton(w)) for w in words]
    out = []
    for p, mtime in paths:
        name = romanise(re.split(r"[\\/]", p)[-1]).lower()
        toks = [t for t in re.split(r"[^a-z0-9]+", name) if t]
        tk = {skeleton(t) for t in toks if len(t) > 1}
        hit = 0.0
        for w, k in keys:
            if w in toks:
                hit += 1
            elif len(w) >= 4 and w in name:
                hit += 0.9
            elif len(k) >= 3 and k in tk:
                hit += 0.85
            elif len(k) == 2 and k in tk:
                hit += 0.6
        score = hit / len(keys)
        if score >= 0.6:
            out.append((round(score, 2), mtime, p))
    out.sort(reverse=True)
    return out
