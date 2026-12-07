#!/usr/bin/env python3
"""
TikTok-Autopilot v2
Skript (Gemini) -> echte Stock-Videoclips (Pexels) -> Stimme mit Emotionen (edge-tts)
-> Schnitt, Zooms, Shake, Flash, Farbstimmung, Wort-Untertitel (ffmpeg)
-> Musik + Soundeffekte (selbst erzeugt, lizenzfrei) -> 9:16-Video.

Befehle:
  python tiktok_bot.py make    # ein Video erzeugen (ohne Upload)
  python tiktok_bot.py once    # erzeugen + zu TikTok hochladen
  python tiktok_bot.py run     # Dauerbetrieb
  python tiktok_bot.py auth    # TikTok-Login verbinden
"""
import argparse, asyncio, json, math, os, random, re, shutil, subprocess, sys, time
import urllib.parse, wave
import datetime as dt
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()
W, H = 1080, 1920
FPS = int(os.getenv("FPS", "30"))
SR = 44100
MIN_SECONDS = 61.5
OUT = Path("output"); OUT.mkdir(exist_ok=True)
HISTORY = Path("history.json")
TOKENS = Path("tokens.json")

SCRIPT_PROVIDER = os.getenv("SCRIPT_PROVIDER", "gemini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
VOICE = os.getenv("TTS_VOICE", "de-DE-FlorianMultilingualNeural")
VIDEOS_PER_DAY = int(os.getenv("VIDEOS_PER_DAY", "10"))
START_HOUR = int(os.getenv("START_HOUR", "7"))
END_HOUR = int(os.getenv("END_HOUR", "23"))
PRIVACY = os.getenv("TIKTOK_PRIVACY", "SELF_ONLY")
VISUALS = os.getenv("VISUALS", "cartoon")        # cartoon = KI-Bilder im Cartoon-Look | stock = Pexels-Videos
CARTOON_STYLE = os.getenv("CARTOON_STYLE",
    "realistic 3D cartoon style, Pixar-like animated movie still, expressive faces, "
    "big eyes, vibrant colors, cinematic lighting, highly detailed, vertical 9:16")

# Stimmung der Stimme: (Tempo %, Tonhöhe Hz, Lautstärke %)
EMOTIONS = {"normal": (10, 0, 0), "excited": (22, 6, 0), "scary": (-6, -7, 0),
            "sad": (-8, -5, 0), "deadpan": (2, -3, 0), "shouting": (26, 10, 0),
            "calm": (0, 0, 0), "whisper": (-4, -2, -40), "embarrassed": (8, 5, 0),
            "panic": (22, 8, 0), "warm": (-4, 0, 0), "sarcastic": (-3, -3, 0)}
MOODS = ["spooky", "funny", "dramatic", "romantic", "chill", "hype", "christmas"]
SFX_NAMES = ["none", "boom", "whoosh", "ding", "scratch", "pop", "riser"]
GRADE = {"spooky": "eq=saturation=0.75:contrast=1.15:brightness=-0.04,",
         "funny": "eq=saturation=1.25:contrast=1.08,",
         "dramatic": "eq=saturation=0.9:contrast=1.2,",
         "romantic": "eq=saturation=1.1:brightness=0.02,",
         "chill": "", "hype": "eq=saturation=1.35:contrast=1.12,",
         "christmas": "eq=saturation=1.15:contrast=1.06:brightness=0.01,"}

CATEGORIES = [
    "Absurde Storytime, die immer unlogischer wird (dummer Humor)",
    "Fake-Doku im ernsten Ton über etwas völlig Sinnloses",
    "Cringe-Moment, der noch viel schlimmer eskaliert",
    "Mini-Grusel-Story mit dummem Twist am Ende",
    "Liebesdrama mit Plot-Twist, übertrieben dramatisch erzählt",
    "Rache-Story, die total nach hinten losgeht",
    "Angst-Gedanken um 3 Uhr nachts, aber lustig",
    "POV: eine alltägliche Situation eskaliert komplett",
    "Das unnötigste Wissen, ernst präsentiert",
    "Ranking der sinnlosesten Dinge, mit Running Gag",
    "Dramatische Geschichte über ein lächerliches Problem",
    "Mini-Thriller mit Auflösung, die niemand erwartet",
]


def run(cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError("Befehl fehlgeschlagen: " + " ".join(map(str, cmd[:5])) +
                           "\n" + r.stderr[-1500:])
    return r


def duration(path):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "csv=p=0", path]).stdout.strip())


# ------------------------------------------------------------------ Skript
def load_history():
    return json.loads(HISTORY.read_text()) if HISTORY.exists() else []


def call_llm(prompt):
    if SCRIPT_PROVIDER == "claude":
        from anthropic import Anthropic
        msg = Anthropic().messages.create(model=CLAUDE_MODEL, max_tokens=7000,
                                          messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text
    models = [GEMINI_MODEL] + [m for m in os.getenv(
        "GEMINI_FALLBACKS", "gemini-flash-lite-latest,gemini-2.5-flash").split(",") if m]
    last = None
    for attempt in range(8):
        model = models[attempt % len(models)]
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                json={"contents": [{"parts": [{"text": prompt}]}],
                      "generationConfig": {"temperature": 1.05,
                                           "responseMimeType": "application/json"}},
                timeout=180)
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code} ({model})"
                print(f"Gemini: {last}, warte und versuche es erneut ...")
                time.sleep(15 * (attempt + 1))
                continue
            r.raise_for_status()
            parts = r.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts)
        except requests.exceptions.RequestException as e:
            last = str(e)
            time.sleep(10)
    raise RuntimeError(f"Gemini nicht erreichbar: {last}")


def clean_script(d):
    scenes = []
    for s in d["scenes"]:
        n = str(s.get("narration", "")).strip()
        if not n:
            continue
        search = str(s.get("search", "")).strip() or "city night"
        scenes.append({
            "narration": n,
            "emotion": s.get("emotion") if s.get("emotion") in EMOTIONS else "normal",
            "search": search,
            "image_prompt": str(s.get("image_prompt", "")).strip() or search,
            "sfx": s.get("sfx") if s.get("sfx") in SFX_NAMES else "none"})
    d["scenes"] = scenes
    d["character"] = str(d.get("character", "")).strip()
    d["mood"] = d.get("mood") if d.get("mood") in MOODS else "funny"
    d["hashtags"] = [h if h.startswith("#") else "#" + h for h in d.get("hashtags", [])][:6]
    d.setdefault("title", "Video")
    d.setdefault("caption", d["title"])
    return d


def generate_script():
    category = random.choice(CATEGORIES)
    prompt = f"""Du bist Autor und Editor für virale deutsche TikToks (Gen Z, 16-30 Jahre).
Format-Idee: {category}
Schon benutzte Titel (nicht wiederholen): {load_history()[-40:]}

STIL: TikTok-Humor. Absurd, trocken, übertrieben, bewusst cringe, unerwartete Vergleiche,
Running Gag, Fake-Ernsthaftigkeit, Selbstironie, direkte Ansprache ("Bro", "Alter", "lowkey",
"no cap" dosiert, nicht in jedem Satz). Pointen immer am Satzende. Eskalation: jede Szene
ist noch einen Tick dümmer oder dramatischer als die davor.
STRUKTUR:
- Szene 1 = Hook in unter 3 Sekunden (Schock, Frage oder krasse Behauptung). Kein "Hallo".
- 14 bis 16 Szenen, jede 1 bis 2 kurze Sätze (zusammen 190-220 Wörter, damit es über 70 s dauert).
- Alle 10-15 Sekunden neuer Cliffhanger/Twist. Letzter Satz schließt den Kreis zum Hook.
REGELN: klar fiktiv oder harmlos. Keine echten Personen, keine Hetze, keine Marken,
keine Falschinformationen zu Medizin/Politik, nichts Sexuelles.

Für jede Szene:
- "narration": gesprochener Text (Deutsch, ausgeschrieben, Zahlen als Wörter).
- "emotion": eine von normal, excited, scary, sad, deadpan, shouting.
- "image_prompt": ENGLISCHE Bildbeschreibung der Szene (Ort, Handlung, Gesichtsausdruck der
  Hauptfigur, Kameraeinstellung). Übertrieben, lustig, dramatisch. Kein Text im Bild, keine
  echten Personen, keine Marken. Jede Szene sieht anders aus (Nahaufnahme, Totale, Low Angle).
- "search": 1-3 englische Wörter (nur als Reserve).
- "sfx": none, boom (Schock/Pointe), whoosh (Wechsel), ding (kleiner Gag), scratch
  (Plot-Twist), pop, riser (Spannungsaufbau vor großer Wendung). Nutze sfx bei etwa der
  Hälfte der Szenen, die erste Szene bekommt boom oder whoosh.
Außerdem: "character": EINE englische Beschreibung der Hauptfigur (Aussehen, Kleidung, Farben),
die in jedem Bild gleich aussieht, z.B. "a skinny guy with messy black hair, round glasses and a
yellow hoodie". "mood" (eine von spooky, funny, dramatic, romantic, chill, hype) für die
Hintergrundmusik, "title", "caption" (kurzer Text mit Hook), "hashtags" (5 Stück).

Antworte NUR mit JSON:
{{"title": "...", "caption": "...", "hashtags": ["#fyp"], "mood": "funny", "character": "...",
 "scenes": [{{"narration": "...", "emotion": "excited", "search": "scared woman",
 "image_prompt": "...", "sfx": "boom"}}]}}"""
    data = None
    for _ in range(3):
        text = call_llm(prompt)
        try:
            text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
            data = clean_script(json.loads(re.search(r"\{.*\}", text, re.S).group(0)))
        except Exception as e:
            print("Skript nicht lesbar, neuer Versuch:", e)
            continue
        words = sum(len(s["narration"].split()) for s in data["scenes"])
        if len(data["scenes"]) >= 10 and words >= 160:
            return data
        print(f"Skript zu kurz ({len(data['scenes'])} Szenen, {words} Wörter), neuer Versuch ...")
    if data and data["scenes"]:
        return data
    raise RuntimeError("Kein brauchbares Skript erhalten")


# ------------------------------------------------------------------ Stimme
async def _tts(text, mp3, voice, rate, pitch, volume):
    import edge_tts
    comm = edge_tts.Communicate(text, voice, rate=rate, volume=volume, pitch=pitch,
                                boundary="WordBoundary")
    words = []
    with open(mp3, "wb") as f:
        async for ch in comm.stream():
            if ch["type"] == "audio":
                f.write(ch["data"])
            elif ch["type"] == "WordBoundary":
                s = ch["offset"] / 1e7
                words.append((ch["text"], s, s + ch["duration"] / 1e7))
    return words


def tts(text, mp3, emotion, voice=None, base=(0, 0)):
    re_, pi_, vo_ = EMOTIONS[emotion]
    rate, pitch, vol = f"{base[0] + re_:+d}%", f"{base[1] + pi_:+d}Hz", f"{vo_:+d}%"
    for attempt in range(5):
        v = (voice or VOICE) if attempt < 3 else VOICE      # Reserve: Standardstimme
        try:
            words = asyncio.run(_tts(text, mp3, v, rate, pitch, vol))
            if words and Path(mp3).stat().st_size > 1000:
                return words
        except Exception as e:
            print(f"Stimme-Fehler ({v}: {e}), Versuch {attempt + 1}/5")
        time.sleep(3 * (attempt + 1))
    raise RuntimeError("Sprachausgabe fehlgeschlagen")


# ------------------------------------------------------------------ Bildmaterial
def pexels_pick(query, used, work, cache):
    """Holt ein echtes Stock-Video (Pexels). Gibt (Pfad, Dauer) oder None zurück."""
    key = os.getenv("PEXELS_API_KEY")
    if not key:
        return None
    if query not in cache:
        vids = []
        for orient in ("portrait", None):
            params = {"query": query, "per_page": 15, "size": "small"}
            if orient:
                params["orientation"] = orient
            try:
                r = requests.get("https://api.pexels.com/v1/videos/search",
                                 headers={"Authorization": key}, params=params, timeout=30)
            except Exception as e:
                print("Pexels-Fehler:", e); break
            time.sleep(0.4)
            if r.status_code != 200:
                print(f"Pexels HTTP {r.status_code} bei '{query}'"); break
            vids = [v for v in r.json().get("videos", []) if v.get("duration", 0) >= 2]
            if vids:
                break
        cache[query] = vids
    fresh = [v for v in cache[query] if v["id"] not in used]
    if not fresh:
        return None
    v = random.choice(fresh[:8])
    files = [f for f in v.get("video_files", []) if f.get("file_type") == "video/mp4" and f.get("width")]
    if not files:
        return None
    ok = [f for f in files if f["width"] >= 720]
    f = min(ok, key=lambda x: x["width"]) if ok else max(files, key=lambda x: x["width"])
    path = work / f"pexels_{v['id']}.mp4"
    try:
        if not path.exists():
            with requests.get(f["link"], stream=True, timeout=120) as d:
                d.raise_for_status()
                with open(path, "wb") as fh:
                    for chunk in d.iter_content(1 << 20):
                        fh.write(chunk)
    except Exception as e:
        print("Pexels-Download fehlgeschlagen:", e)
        return None
    used.add(v["id"])
    return path, float(v["duration"])


def make_image_pollinations(prompt, style, path):
    text = f"{style}. {prompt}. no text, no letters, no watermark"[:1400]
    for attempt in range(5):
        model = "flux" if attempt < 3 else "turbo"
        url = ("https://image.pollinations.ai/prompt/" + urllib.parse.quote(text) +
               f"?width=864&height=1536&nologo=true&model={model}&seed={random.randint(1, 10**6)}")
        try:
            r = requests.get(url, timeout=150)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                path.write_bytes(r.content)
                time.sleep(2)
                return True
            print(f"Pollinations HTTP {r.status_code}, Versuch {attempt + 1}/5")
        except Exception as e:
            print(f"Bild-Fehler ({e}), Versuch {attempt + 1}/5")
        time.sleep(6 * (attempt + 1))
    return False


# ------------------------------------------------------------------ Audio (selbst erzeugt)
def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def synth_music(mood, dur):
    rng = np.random.default_rng(random.randint(0, 10**6))
    bpm = {"spooky": 80, "funny": 116, "dramatic": 92, "romantic": 76, "chill": 90,
           "hype": 126, "christmas": 96}[mood]
    minor = mood in ("spooky", "dramatic")
    prog = [0, 8, 3, 10] if minor else ([0, 5, 7, 5] if mood == "christmas" else [0, 7, 9, 5])
    tri = [0, 3, 7] if minor else [0, 4, 7]
    base = 45 if minor else 48
    beat = 60.0 / bpm
    n = int(dur * SR)
    out = np.zeros(n)

    def add(arr, t):
        i = int(t * SR)
        if 0 <= i < n:
            j = min(n, i + len(arr))
            out[i:j] += arr[:j - i]

    def tone(freq, length, attack=0.01, decay=3.0, kind="sine", vol=1.0):
        t = np.arange(int(length * SR)) / SR
        ph = 2 * np.pi * freq * t
        w = (2 / np.pi * np.arcsin(np.sin(ph))) if kind == "tri" else np.sin(ph)
        return w * np.minimum(1, t / attack) * np.exp(-decay * t) * vol

    def kick(vol):
        t = np.arange(int(0.3 * SR)) / SR
        return np.sin(2 * np.pi * np.cumsum(45 + 90 * np.exp(-t * 25)) / SR) * np.exp(-t * 10) * vol

    def hat(vol):
        m = int(0.05 * SR)
        x = np.diff(rng.standard_normal(m), prepend=0)
        return x * np.exp(-np.arange(m) / SR * 80) * vol

    def snare(vol):
        m = int(0.18 * SR); t = np.arange(m) / SR
        return (rng.standard_normal(m) * 0.6 + np.sin(2 * np.pi * 190 * t) * 0.4) * np.exp(-t * 22) * vol

    bars = int(dur / (4 * beat)) + 1
    for b in range(bars):
        t0 = b * 4 * beat
        root = base + prog[b % 4]
        for k in tri:
            add(tone(hz(root + 12 + k), 4 * beat + 0.5, 0.4, 0.35, "tri", 0.10), t0)
        step = 0.5 if mood in ("funny", "hype") else 1.0
        tt = 0.0
        while tt < 4:
            add(tone(hz(root), beat * step * 0.95, 0.005, 4, "tri", 0.35), t0 + tt * beat)
            tt += step
        if mood == "spooky":
            add(kick(0.5), t0)
            for _ in range(2):
                add(tone(hz(root + 24 + int(rng.choice(tri))), 1.5, 0.01, 2.5, "sine", 0.10),
                    t0 + float(rng.uniform(0, 3.5)) * beat)
        elif mood == "dramatic":
            add(kick(0.8), t0); add(kick(0.7), t0 + 2 * beat); add(snare(0.35), t0 + 3 * beat)
        elif mood in ("funny", "hype"):
            for q in range(4):
                if mood == "hype" or q % 2 == 0:
                    add(kick(0.7), t0 + q * beat)
                if q % 2 == 1:
                    add(snare(0.45), t0 + q * beat)
            for e in range(8):
                add(hat(0.35), t0 + e * beat / 2)
        elif mood == "christmas":
            for q in range(8):                       # Glöckchen-Arpeggio
                add(tone(hz(root + 36 + tri[q % 3]), 0.7, 0.005, 5, "sine", 0.16), t0 + q * beat / 2)
            for q in range(4):
                add(hat(0.28), t0 + q * beat + beat / 2)   # Schlittenglocken
            add(kick(0.3), t0); add(kick(0.25), t0 + 2 * beat)
        else:
            add(kick(0.4), t0); add(kick(0.35), t0 + 2 * beat)
            for q in range(4):
                add(hat(0.25), t0 + q * beat)
    out *= 0.7 / max(1e-9, np.max(np.abs(out)))
    f_in, f_out = int(1.0 * SR), int(1.5 * SR)
    out[:f_in] *= np.linspace(0, 1, f_in)
    out[-f_out:] *= np.linspace(1, 0, f_out)
    return out


def synth_sfx(name):
    rng = np.random.default_rng(7)
    if name == "boom":
        t = np.arange(int(1.2 * SR)) / SR
        s = np.sin(2 * np.pi * np.cumsum(40 + 120 * np.exp(-t * 6)) / SR) * np.exp(-t * 3.5)
        s += rng.standard_normal(len(t)) * np.exp(-t * 30) * 0.5
    elif name == "whoosh":
        t = np.arange(int(0.7 * SR)) / SR
        x = rng.standard_normal(len(t)) * np.sin(np.pi * t / 0.7) ** 2
        k = 12
        s = np.convolve(x, np.ones(k) / k, mode="same") * 2
    elif name == "ding":
        t = np.arange(int(0.9 * SR)) / SR
        s = (np.sin(2 * np.pi * 1318 * t) + 0.4 * np.sin(2 * np.pi * 2637 * t) +
             0.2 * np.sin(2 * np.pi * 3951 * t)) * np.exp(-t * 5)
    elif name == "scratch":
        t = np.arange(int(0.45 * SR)) / SR
        f = 900 * np.exp(-t * 4) + 100
        ph = np.cumsum(f) / SR
        s = (2 * (ph % 1) - 1) * np.exp(-t * 3) + rng.standard_normal(len(t)) * 0.25 * np.exp(-t * 5)
    elif name == "pop":
        t = np.arange(int(0.15 * SR)) / SR
        s = np.sin(2 * np.pi * 500 * t) * np.exp(-t * 35)
    elif name == "riser":
        t = np.arange(int(1.4 * SR)) / SR
        u = t / 1.4
        s = rng.standard_normal(len(t)) * u ** 2 * 0.4 + \
            np.sin(2 * np.pi * np.cumsum(200 + 1800 * u ** 2) / SR) * u ** 1.5
    else:
        return np.zeros(1)
    return s * (0.9 / max(1e-9, np.max(np.abs(s))))


def load_audio(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le",
                        "-ac", "1", "-ar", str(SR), "-"], capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.float32).astype(np.float64)


def build_audio(scenes, total, mood, out_wav):
    n = int((total + 1.0) * SR)
    voice, sfx = np.zeros(n), np.zeros(n)
    for sc in scenes:
        v = load_audio(sc["mp3"])
        if len(v):
            v = v / max(1e-9, np.max(np.abs(v))) * 0.8
        s = int(sc["start"] * SR)
        m = min(len(v), n - s)
        voice[s:s + m] += v[:m]
        name = sc["sfx"]
        if name != "none":
            fx = synth_sfx(name)
            if name == "riser":
                t0 = sc["end"] - 1.4
            elif name == "whoosh":
                t0 = sc["start"] - 0.2
            else:
                t0 = sc["start"]
            i = max(0, int(t0 * SR))
            m = min(len(fx), n - i)
            sfx[i:i + m] += fx[:m]
    music = synth_music(mood, total + 1.0)
    w = int(0.3 * SR)
    cs = np.cumsum(np.insert(np.abs(voice), 0, 0))
    avg = (cs[w:] - cs[:-w]) / w
    avg = np.concatenate([np.zeros(w // 2), avg, np.zeros(n)])[:n]
    duck = 1 - 0.6 * np.clip(avg / 0.08, 0, 1)
    mix = voice * 1.0 + music * 0.22 * duck + sfx * 0.45
    mix /= max(1.0, np.max(np.abs(mix)) / 0.95)
    pcm = (mix * 32767).astype("<i2")
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


# ------------------------------------------------------------------ Untertitel
def ass_time(t):
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def build_ass(words, path, labels=None):
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,DejaVu Sans,84,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,9,2,5,50,50,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    def esc(w):
        return re.sub(r"[{}\\\n]", "", w.upper())

    chunks, cur = [], []
    for w in words:
        cand = cur + [w]
        if cur and (len(cand) > 3 or sum(len(x[0]) for x in cand) + len(cand) > 16):
            chunks.append(cur); cur = [w]
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    flat = [w[1] for w in words]
    lines, k = [], 0
    for ch in chunks:
        for j, w in enumerate(ch):
            end = flat[k + 1] if k + 1 < len(flat) else w[2] + 0.25
            end = min(end, w[1] + 1.0)
            parts = [("{\\c&H00E1FF&}" + esc(x[0]) + "{\\c&HFFFFFF&}") if i == j else esc(x[0])
                     for i, x in enumerate(ch)]
            text = ("{\\an5\\pos(540,1230)\\fscx82\\fscy82\\t(0,90,\\fscx100\\fscy100)}" +
                    " ".join(parts))
            lines.append(f"Dialogue: 0,{ass_time(w[1])},{ass_time(max(end, w[1] + 0.08))},Main,,0,0,0,,{text}")
            k += 1
    for name, color, st, en in (labels or []):
        bgr = color[4:6] + color[2:4] + color[0:2]
        lines.append(f"Dialogue: 1,{ass_time(st)},{ass_time(en)},Main,,0,0,0,,"
                     f"{{\\an5\\pos(540,1110)\\fs54\\c&H{bgr}&}}{name.upper()}")
    Path(path).write_text(head + "\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ Fertige Geschichten
CAST = {
    "Erzähler": {"voice": "de-DE-SeraphinaMultilingualNeural", "base": (4, 0), "color": None},
    "Ben": {"voice": "de-DE-FlorianMultilingualNeural", "base": (0, 2), "color": "FF8C00"},
    "Mama": {"voice": "de-DE-KatjaNeural", "base": (0, 0), "color": "FF6FA8"},
    "Papa": {"voice": "de-DE-ConradNeural", "base": (-2, -2), "color": "4DA6FF"},
    "Oma": {"voice": "de-AT-IngridNeural", "base": (-14, 0), "color": "C77DFF"},
    "Torsten": {"voice": "de-DE-KillianNeural", "base": (-2, -6), "color": "7CFC00"},
    "Lena": {"voice": "de-DE-AmalaNeural", "base": (4, 3), "color": "00E5FF"},
}
ALL = ["Ben", "Mama", "Papa", "Oma", "Torsten", "Lena"]

STORIES = {
  "familienchat": {
    "title": "Der Familienchat",
    "caption": "Heiligabend. Falscher Chat. Die ganze Familie liest mit 😭🎄",
    "hashtags": ["#weihnachten", "#heiligabend", "#familie", "#storytime", "#fyp"],
    "mood": "christmas",
    "setting": ("cozy German family Christmas Eve dinner, wooden dining table with candles and a "
                "raclette grill, decorated Christmas tree in the background, warm golden light"),
    "cast_desc": {
        "Ben": "Ben, an 18-year-old boy with messy brown hair wearing a red Christmas sweater with a reindeer",
        "Mama": "Mama, a 45-year-old woman with shoulder-length blonde hair and a green sweater",
        "Papa": "Papa, a 50-year-old man with a short gray beard and glasses in a plaid shirt",
        "Oma": "Oma, an 80-year-old grandmother with white curly hair, small round glasses and a purple cardigan",
        "Torsten": "Uncle Torsten, a chubby bald 55-year-old man with a big mustache and a reindeer antler headband",
        "Lena": "Lena, a 15-year-old girl with a black ponytail and a white sweater"},
    # (Sprecher, Text, Emotion, Soundeffekt, Pause danach, Bild-Handlung (leer = Bild wiederverwenden), Figuren im Bild)
    "scenes": [
      ("Erzähler", "Heiligabend. Die ganze Familie sitzt am Tisch. Und Ben tippt heimlich eine Nachricht unterm Tisch.",
       "sarcastic", "whoosh", None, "wide shot of the whole family sitting around the dinner table, in the foreground a boy secretly typing on his phone under the table", ALL),
      ("Ben", "Mia, ich vermisse dich so sehr. Ich würde jetzt lieber neben dir auf dem Sofa liegen als hier.",
       "whisper", "none", 0.3, "close up of Ben grinning and whispering into his phone under the table, the glowing screen lighting his face", ["Ben"]),
      ("Erzähler", "Was Ben nicht merkt: Er hat den falschen Chat offen. Den Familienchat.",
       "deadpan", "scratch", 0.5, "extreme close up of a smartphone with a green group chat, blurry chat bubbles and a thumb about to press send, dramatic lighting", []),
      ("Mama", "Ben, Handy weg. Es ist Heiligabend.", "calm", "none", None,
       "Mama looking sternly at Ben across the dinner table, Ben nervously smiling", ["Mama", "Ben"]),
      ("Ben", "Ja, ja, nur kurz.", "embarrassed", "whoosh", None, "", []),
      ("Erzähler", "Und bei Oma auf dem Tisch piept das Handy.", "calm", "ding", None,
       "an old smartphone lying on the table next to a plate, glowing, Oma leaning in curiously", ["Oma"]),
      ("Oma", "Ach, der Familienchat! Hat Ben geschrieben?", "warm", "none", None, "", []),
      ("Ben", "Nein! Oma, nicht!", "panic", "pop", None,
       "Ben frozen in panic with wide eyes and open mouth, hands raised", ["Ben"]),
      ("Oma", "Mia, ich vermisse dich so sehr. Ich würde jetzt lieber neben dir auf dem Sofa liegen als hier.",
       "warm", "none", 1.0, "Oma holding the phone close to her face reading dramatically like a poem, the whole family staring in shock", ["Oma", "Mama", "Papa", "Torsten", "Lena"]),
      ("Erzähler", "Stille. Onkel Torsten verschluckt sich an seinem Glühwein.", "deadpan", "scratch", None,
       "Uncle Torsten spitting out his mulled wine in shock, wine splashing, everyone frozen", ["Torsten"]),
      ("Papa", "Als hier. Aha.", "sarcastic", "none", 0.7,
       "Papa raising one eyebrow with arms crossed, a deadpan look", ["Papa"]),
      ("Ben", "Das war... ich meinte... das Sofa hier!", "panic", "none", None,
       "Ben sweating and grinning nervously, pointing at the couch behind him", ["Ben"]),
      ("Lena", "Er hat noch mehr geschrieben. Er hat sich vorhin in der Gruppe ausgebreitet.", "excited", "ding", None,
       "Lena smirking and holding up her phone triumphantly", ["Lena"]),
      ("Ben", "Lena, nein!", "panic", "none", None, "", []),
      ("Lena", "Mia, dein Weihnachtsgeschenk ist unterwegs. Es ist ein Herz mit Gravur. Sag nix.", "sarcastic", "none", None, "", []),
      ("Mama", "Ein Herz mit Gravur?", "warm", "none", None,
       "Mama with teary happy eyes and hands on her heart", ["Mama"]),
      ("Torsten", "Ich dachte, ihr seid erst seit September zusammen!", "excited", "pop", None,
       "Uncle Torsten laughing loudly and pointing at Ben", ["Torsten", "Ben"]),
      ("Ben", "Bitte hört auf.", "embarrassed", "none", None,
       "Ben burying his face in his hands, ears bright red", ["Ben"]),
      ("Oma", "Ach, Junge, das ist doch schön. Dein Opa hat mir damals nur eine Kartoffelkiste geschenkt.", "warm", "pop", None,
       "Oma smiling warmly while a funny flashback bubble shows a wooden crate of potatoes with a ribbon", ["Oma"]),
      ("Erzähler", "Alle lachen. Ben lugt zwischen den Fingern hervor. Da brummt sein Handy.", "calm", "ding", None,
       "the whole family laughing warmly around the table while Ben peeks through his fingers", ALL),
      ("Ben", "Mia schreibt: Ich hab gerade deine Nachricht im Familienchat gesehen.", "embarrassed", "none", 0.9,
       "Ben looking at his phone with horror, his face lit by the screen", ["Ben"]),
      ("Ben", "Und noch eine Nachricht: Meine Mama sitzt auch drin.", "deadpan", "scratch", 0.8, "", []),
      ("Erzähler", "Ben sackt langsam unter den Tisch. Alle prosten ihm zu.", "calm", "boom", None,
       "Ben slowly sliding under the dining table while the whole family raises glasses to toast him, funny", ALL),
      ("Papa", "Frohe Weihnachten, mein Sohn.", "warm", "none", None,
       "Papa raising a glass with a big grin in warm candlelight", ["Papa"]),
      ("Erzähler", "Der Familienchat heißt seitdem: Ben liebt Mia.", "warm", "ding", None,
       "a smartphone showing a cozy Christmas group chat with a red heart, snow falling outside the window", []),
    ],
  },
}


def story_script(name):
    st = STORIES[name]
    scenes = []
    for who, text, emo, sfx, gap, img, chars in st["scenes"]:
        c = CAST[who]
        sc = {"who": who, "narration": text, "emotion": emo, "sfx": sfx, "search": "family christmas",
              "image_prompt": img, "chars": chars, "voice": c["voice"], "base": c["base"],
              "color": c["color"]}
        if gap is not None:
            sc["gap"] = gap
        scenes.append(sc)
    return {"title": st["title"], "caption": st["caption"], "hashtags": st["hashtags"],
            "mood": st["mood"], "setting": st["setting"], "cast_desc": st["cast_desc"],
            "character": "", "scenes": scenes}


# ------------------------------------------------------------------ Schnitt (ffmpeg)
def render_shot(kind, src, frames, out, mood, start=0.0, mode="in", flash=False, pan=(0.5, 0.5)):
    """Ein Kameraausschnitt: füllt 9:16, Zoom rein/raus, bei 'punch' Shake + Flash."""
    D = frames / FPS
    if mode == "close":
        zoom = f"(1.45+0.15*t/{D:.3f})"
    elif mode == "punch":
        zoom = f"(1.06+0.10*max(0,1-t/0.5))"
    elif mode == "out":
        zoom = f"(1+0.10*(1-t/{D:.3f}))"
    else:
        zoom = f"(1+0.10*t/{D:.3f})"
    if mode == "punch":
        crop = (f"crop={W}:{H}:x='(iw-ow)/2+22*sin(55*t)*exp(-t*5)':"
                f"y='(ih-oh)/2+22*cos(47*t)*exp(-t*5)'")
    elif mode == "close":
        crop = f"crop={W}:{H}:x='(iw-ow)*{pan[0]:.2f}':y='(ih-oh)*{pan[1]:.2f}'"
    else:
        crop = f"crop={W}:{H}"
    vf = (f"setpts=PTS-STARTPTS,scale={W}:{H}:force_original_aspect_ratio=increase,"
          f"crop={W}:{H},setsar=1,fps={FPS},"
          f"scale=w='trunc({W}*{zoom}/2)*2':h='trunc({H}*{zoom}/2)*2':eval=frame,{crop},"
          f"{GRADE.get(mood, '')}")
    if flash:
        vf += "fade=t=in:st=0:d=0.14:color=white,"
    vf += "format=yuv420p"
    if kind == "video":
        inp = ["-ss", f"{start:.2f}", "-stream_loop", "-1", "-i", src]
    elif kind == "image":
        inp = ["-loop", "1", "-framerate", str(FPS), "-i", src]
    else:
        inp = ["-f", "lavfi", "-i", f"color=c={src}:s={W}x{H}:r={FPS}"]
    run(["ffmpeg", "-y", "-v", "error", *inp, "-vf", vf, "-frames:v", str(frames), "-an",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
         "-r", str(FPS), out])


def scene_prompt(script, sc):
    cd = script.get("cast_desc", {})
    parts = [sc["image_prompt"]] + [cd[c] for c in sc.get("chars", []) if c in cd]
    parts += [script.get("character", ""), script.get("setting", "")]
    return ". ".join(p for p in parts if p)


def build_video(script, work: Path):
    scenes, mood = script["scenes"], script["mood"]
    all_words, labels = [], []
    # 1) Stimme pro Szene + Dauer in ganzen Bildern
    for i, sc in enumerate(scenes):
        sc["mp3"] = work / f"s{i}.mp3"
        sc["words"] = tts(sc["narration"], sc["mp3"], sc["emotion"], sc.get("voice"), sc.get("base", (0, 0)))
        gap = sc.get("gap", 0.38 if sc["emotion"] == "deadpan" else 0.16)
        sc["frames"] = max(int(round((duration(sc["mp3"]) + gap) * FPS)), int(1.6 * FPS))
    total_frames = sum(s["frames"] for s in scenes)
    if total_frames / FPS < MIN_SECONDS:
        scenes[-1]["frames"] += int(math.ceil(MIN_SECONDS * FPS)) - total_frames
    t = 0.0
    for sc in scenes:
        sc["start"] = t
        t += sc["frames"] / FPS
        sc["end"] = t
        all_words += [(w, s + sc["start"], e + sc["start"]) for w, s, e in sc["words"]]
        if sc.get("color") and sc["words"]:
            labels.append((sc["who"], sc["color"], sc["start"] + sc["words"][0][1],
                           sc["start"] + sc["words"][-1][2] + 0.15))
    total = t
    print(f"Länge: {total:.1f} s, {len(scenes)} Szenen")

    # 2) Bildmaterial je Szene (Cartoon-KI-Bild oder Stock-Video; Reserve: Farbfläche)
    used, cache, shots = set(), {}, []
    style = CARTOON_STYLE
    last_img = None
    for i, sc in enumerate(scenes):
        D = sc["frames"] / FPS
        n = max(1, min(3, int(D // 2.6)))
        base = sc["frames"] // n
        reuse = (not sc.get("image_prompt")) and bool(last_img)
        img_path = last_img if reuse else None
        for k in range(n):
            fr = base if k < n - 1 else sc["frames"] - base * (n - 1)
            punch = (k == 0 and sc["sfx"] in ("boom", "scratch"))
            if punch:
                mode = "punch"
            elif k > 0 or reuse:
                mode = "close"
            else:
                mode = "in" if i % 2 == 0 else "out"
            pan = (random.choice([0.15, 0.5, 0.85]), random.choice([0.2, 0.4, 0.6]))
            out = work / f"shot_{i}_{k}.mp4"
            spec = None
            if VISUALS == "stock":
                pick = pexels_pick(sc["search"], used, work, cache)
                if pick:
                    path, vdur = pick
                    start = random.uniform(0, max(0, vdur - fr / FPS - 0.2)) if vdur > fr / FPS + 0.5 else 0
                    spec = ("video", path, start)
            if spec is None:
                if img_path is None:
                    p = work / f"img_{i}.jpg"
                    prompt = scene_prompt(script, sc)
                    print(f"Bild {i + 1}/{len(scenes)} ...")
                    img_path = p if make_image_pollinations(prompt, style, p) else False
                spec = ("image", img_path, 0) if img_path else \
                       ("color", random.choice(["0x1b1b3a", "0x2d1b3a", "0x1b3a2d", "0x3a1b1b"]), 0)
            try:
                render_shot(spec[0], spec[1], fr, out, mood, spec[2], mode, flash=punch, pan=pan)
            except RuntimeError as e:
                print("Clip defekt, nehme Farbfläche:", str(e)[:200])
                render_shot("color", "0x1b1b3a", fr, out, mood, 0, mode, flash=punch, pan=pan)
            shots.append(out)
        last_img = img_path or last_img
        print(f"Szene {i + 1}/{len(scenes)} fertig ({n} Schnitt(e))")

    # 3) Zusammenfügen, Ton mischen, Untertitel einbrennen
    (work / "list.txt").write_text("".join(f"file '{p.name}'\n" for p in shots))
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "list.txt",
         "-c", "copy", "video_raw.mp4"], cwd=work)
    build_audio(scenes, total, mood, work / "mix.wav")
    build_ass(all_words, work / "subs.ass", labels)
    out = OUT / (re.sub(r"\W+", "_", script["title"])[:50] + f"_{int(time.time())}.mp4")
    run(["ffmpeg", "-y", "-v", "error", "-i", "video_raw.mp4", "-i", "mix.wav",
         "-vf", "ass=subs.ass", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-shortest",
         "-movflags", "+faststart", str(out.resolve())], cwd=work)
    print(f"Fertig: {out} ({duration(out):.0f} s)")
    return out

# ------------------------------------------------------------------ TikTok
API = "https://open.tiktokapis.com"

def tiktok_auth():
    ck, redir = os.environ["TIKTOK_CLIENT_KEY"], os.environ["TIKTOK_REDIRECT_URI"]
    url = ("https://www.tiktok.com/v2/auth/authorize/?" + urllib.parse.urlencode({
        "client_key": ck, "scope": "video.publish,video.upload",
        "response_type": "code", "redirect_uri": redir, "state": "bot"}))
    print("1) Öffne diese URL im Browser und erlaube den Zugriff:\n", url)
    code = input("2) Füge die komplette Weiterleitungs-URL ein: ").strip()
    code = urllib.parse.parse_qs(urllib.parse.urlparse(code).query)["code"][0]
    r = requests.post(f"{API}/v2/oauth/token/", data={
        "client_key": ck, "client_secret": os.environ["TIKTOK_CLIENT_SECRET"],
        "code": code, "grant_type": "authorization_code", "redirect_uri": redir})
    save_tokens(r.json())

def save_tokens(d):
    if "access_token" not in d:
        sys.exit(f"Token-Fehler: {d}")
    d["expires_at"] = time.time() + int(d.get("expires_in", 86000)) - 300
    TOKENS.write_text(json.dumps(d))
    print("TikTok verbunden.")

def access_token():
    t = json.loads(TOKENS.read_text())
    if time.time() > t["expires_at"]:
        r = requests.post(f"{API}/v2/oauth/token/", data={
            "client_key": os.environ["TIKTOK_CLIENT_KEY"],
            "client_secret": os.environ["TIKTOK_CLIENT_SECRET"],
            "grant_type": "refresh_token", "refresh_token": t["refresh_token"]})
        save_tokens(r.json())
        t = json.loads(TOKENS.read_text())
    return t["access_token"]

def upload(video: Path, caption: str):
    size = video.stat().st_size
    if size > 64 * 1024 * 1024:
        raise RuntimeError("Video >64 MB: bitrate in build_video senken")
    r = requests.post(f"{API}/v2/post/publish/video/init/",
        headers={"Authorization": f"Bearer {access_token()}",
                 "Content-Type": "application/json; charset=UTF-8"},
        json={"post_info": {"title": caption[:2200], "privacy_level": PRIVACY,
                            "disable_duet": False, "disable_comment": False,
                            "disable_stitch": False, "is_aigc": True},
              "source_info": {"source": "FILE_UPLOAD", "video_size": size,
                              "chunk_size": size, "total_chunk_count": 1}})
    j = r.json()
    if j.get("error", {}).get("code") != "ok":
        raise RuntimeError(f"TikTok init: {j}")
    up = requests.put(j["data"]["upload_url"], data=video.read_bytes(), headers={
        "Content-Type": "video/mp4", "Content-Length": str(size),
        "Content-Range": f"bytes 0-{size - 1}/{size}"})
    up.raise_for_status()
    print("Upload gesendet, publish_id:", j["data"]["publish_id"])

# ------------------------------------------------------------------ Ablauf
def produce(do_upload):
    story = os.getenv("STORY", "").strip().lower()
    script = story_script(story) if story in STORIES else generate_script()
    print("Titel:", script["title"], "| Stimmung:", script["mood"])
    work = OUT / f"work_{int(time.time())}_{random.randint(100, 999)}"
    work.mkdir(parents=True)
    video = build_video(script, work)
    h = load_history(); h.append(script["title"]); HISTORY.write_text(json.dumps(h[-200:]))
    caption = script["caption"] + " " + " ".join(script["hashtags"])
    if VISUALS == "stock":
        caption += " | Clips: Pexels"
    video.with_suffix(".txt").write_text(f"{script['title']}\n\n{caption}\n", encoding="utf-8")
    if not os.getenv("KEEP_WORK"):
        shutil.rmtree(work, ignore_errors=True)
    if do_upload:
        upload(video, caption)


def run_forever():
    interval = (END_HOUR - START_HOUR) * 3600 / VIDEOS_PER_DAY
    while True:
        now = dt.datetime.now()
        if not (START_HOUR <= now.hour < END_HOUR):
            nxt = now.replace(hour=START_HOUR, minute=0, second=0, microsecond=0)
            if now.hour >= END_HOUR:
                nxt += dt.timedelta(days=1)
            time.sleep((nxt - now).total_seconds()); continue
        t = time.time()
        try:
            produce(True)
        except Exception as e:
            print("FEHLER:", e); time.sleep(300); continue
        time.sleep(max(60, interval - (time.time() - t)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["auth", "make", "once", "run"])
    a = ap.parse_args()
    {"auth": tiktok_auth, "make": lambda: produce(False),
     "once": lambda: produce(True), "run": run_forever}[a.cmd]()
