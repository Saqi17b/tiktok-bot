#!/usr/bin/env python3
"""
TikTok-Autopilot: Skript (Claude) -> Bilder (KI) -> Stimme (edge-tts)
-> Untertitel mit Wort-Highlight -> Effekte -> 9:16-Video (>= 61 s) -> TikTok-Upload.

Befehle:
  python tiktok_bot.py auth    # einmalig: TikTok-Login verbinden
  python tiktok_bot.py make    # ein Video erzeugen, NICHT hochladen (zum Testen)
  python tiktok_bot.py once    # ein Video erzeugen + hochladen
  python tiktok_bot.py run     # Dauerbetrieb, ca. VIDEOS_PER_DAY pro Tag
"""
import argparse, asyncio, base64, json, math, os, random, re, sys, time, urllib.parse
import datetime as dt
from pathlib import Path

import numpy as np
import requests
import edge_tts
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont
from moviepy import (ImageClip, AudioFileClip, CompositeVideoClip,
                     CompositeAudioClip, vfx, afx)

load_dotenv()
W, H = 1080, 1920
FPS = int(os.getenv("FPS", "24"))
MIN_SECONDS = 61.5
OUT = Path("output"); OUT.mkdir(exist_ok=True)
HISTORY = Path("history.json")
TOKENS = Path("tokens.json")


SCRIPT_PROVIDER = os.getenv("SCRIPT_PROVIDER", "gemini")
IMAGE_PROVIDER = os.getenv("IMAGE_PROVIDER", "pollinations")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gpt-image-1")
IMAGE_QUALITY = os.getenv("IMAGE_QUALITY", "medium")   # low | medium | high
VOICE = os.getenv("TTS_VOICE", "de-DE-SeraphinaMultilingualNeural")
VOICE_RATE = os.getenv("TTS_RATE", "+8%")
MUSIC_FILE = os.getenv("MUSIC_FILE", "")               # optional: eigene MP3
VIDEOS_PER_DAY = int(os.getenv("VIDEOS_PER_DAY", "10"))
START_HOUR = int(os.getenv("START_HOUR", "7"))
END_HOUR = int(os.getenv("END_HOUR", "23"))
PRIVACY = os.getenv("TIKTOK_PRIVACY", "SELF_ONLY")     # nach App-Freigabe: PUBLIC_TO_EVERYONE

CATEGORIES = [
    "Liebesdrama / Beziehungs-Chaos", "Hass, Rache und Eifersucht (fiktive Geschichte)",
    "Angst und Paranoia", "Grusel / Creepy Story (fiktiv)",
    "Das unnötigste Wissen der Welt", "Cringe-Moment-Geschichte",
    "Absurde Comedy", "Plot-Twist-Drama", "Dinge, die dir niemand sagt",
    "Mitternachts-Gedanken", "Wahnsinnig peinliche Situationen", "Mini-Thriller",
]

# ------------------------------------------------------------------ Skript
def load_history():
    return json.loads(HISTORY.read_text()) if HISTORY.exists() else []

def call_llm(prompt):
    if SCRIPT_PROVIDER == "claude":
        from anthropic import Anthropic
        msg = Anthropic().messages.create(model=CLAUDE_MODEL, max_tokens=6000,
                                          messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text
    models = [GEMINI_MODEL] + [m for m in os.getenv(
        "GEMINI_FALLBACKS", "gemini-flash-lite-latest,gemini-2.5-flash").split(",") if m]
    last = None
    for attempt in range(8):                      # 503/429 = Google überlastet -> warten, neu versuchen
        model = models[attempt % len(models)]
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                json={"contents": [{"parts": [{"text": prompt}]}],
                      "generationConfig": {"temperature": 1.0,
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

def generate_script():
    history = load_history()[-40:]
    category = random.choice(CATEGORIES)
    prompt = f"""Du schreibst virale TikTok-Skripte auf Deutsch für Gen Z (16-30).
Kategorie: {category}
Bereits genutzte Titel (nicht wiederholen): {history}

Regeln:
- Sprechtext insgesamt 185-215 Wörter (damit das Video über 60 Sekunden lang wird).
- Die ersten 2 Sekunden = brutaler Hook (Frage, Schock, krasse Behauptung). Kein "Hallo".
- Alle 10-15 Sekunden neuer Mini-Cliffhanger oder Wendung, damit man nicht wegswipen will.
- Letzter Satz schließt den Kreis zum Hook, damit das Video beim Loopen Sinn ergibt.
- Umgangssprache, kurze Sätze, Humor/Drama/Grusel je nach Kategorie.
- Sei originell, vermeide die offensichtlichsten Standard-Themen (Zufallszahl: {random.randint(1, 99999)}).
- Geschichten sind klar fiktiv oder allgemein. Keine echten Personen, keine Hetze gegen
  Gruppen, keine Falschinformationen zu Medizin/Politik.
- 12 Szenen, jede Szene 2-3 Sätze Sprechtext.
- image_prompt: ENGLISCH, visuell konkret, kein Text im Bild, keine echten Personen.
- "style": ein englischer Stil-Satz, der für ALLE Bilder gilt (einheitlicher Look).

Antworte NUR mit JSON in diesem Format:
{{"title": "...", "caption": "kurzer Text mit Hook", "hashtags": ["#fyp", "..."],
 "style": "...", "scenes": [{{"narration": "...", "image_prompt": "..."}}]}}"""
    for _ in range(3):
        text = call_llm(prompt)
        data = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        words = sum(len(s["narration"].split()) for s in data["scenes"])
        if words >= 170:
            return data
        print(f"Skript zu kurz ({words} Wörter), neuer Versuch ...")
    return data

# ------------------------------------------------------------------ Bilder
def make_image_pollinations(prompt, style, path):
    import urllib.parse
    text = f"{prompt}. Style: {style}. cinematic, vertical, no text, no watermark"[:700]
    url = ("https://image.pollinations.ai/prompt/" + urllib.parse.quote(text) +
           f"?width=720&height=1280&nologo=true&model=flux&seed={random.randint(1, 10**6)}")
    for attempt in range(6):
        try:
            r = requests.get(url, timeout=180)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                path.write_bytes(r.content)
                time.sleep(2)
                return
            print(f"Pollinations HTTP {r.status_code}, Versuch {attempt + 1}/6")
        except Exception as e:
            print(f"Bild-Fehler ({e}), Versuch {attempt + 1}/6")
        time.sleep(8 * (attempt + 1))
    raise RuntimeError("Bild konnte nicht erzeugt werden")

def make_image(prompt, style, path):
    if IMAGE_PROVIDER == "pollinations":
        return make_image_pollinations(prompt, style, path)
    key = os.environ["OPENAI_API_KEY"]
    for attempt in range(3):
        try:
            r = requests.post(
                "https://api.openai.com/v1/images/generations",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": IMAGE_MODEL, "size": "1024x1536", "n": 1,
                      "quality": IMAGE_QUALITY,
                      "prompt": f"{prompt}. Style: {style}. Vertical composition, "
                                f"cinematic, no text, no letters, no watermark."},
                timeout=240)
            r.raise_for_status()
            path.write_bytes(base64.b64decode(r.json()["data"][0]["b64_json"]))
            return
        except Exception as e:
            print(f"Bild-Fehler ({e}), Versuch {attempt + 1}/3")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("Bild konnte nicht erzeugt werden")

# ------------------------------------------------------------------ Stimme
async def tts(text, mp3):
    comm = edge_tts.Communicate(text, VOICE, rate=VOICE_RATE, boundary="WordBoundary")
    words = []
    with open(mp3, "wb") as f:
        async for ch in comm.stream():
            if ch["type"] == "audio":
                f.write(ch["data"])
            elif ch["type"] == "WordBoundary":
                s = ch["offset"] / 1e7
                words.append((ch["text"], s, s + ch["duration"] / 1e7))
    return words

# ------------------------------------------------------------------ Visuals
def find_font(size):
    for p in [os.getenv("FONT_PATH", ""), "C:/Windows/Fonts/impact.ttf",
              "C:/Windows/Fonts/arialbd.ttf",
              "/System/Library/Fonts/Supplemental/Impact.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if p and Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)

def scene_clip(img_path, dur, idx):
    """Bild füllt 9:16, dazu Ken-Burns-Zoom (abwechselnd rein/raus)."""
    im = Image.open(img_path).convert("RGB")
    s = max(W / im.width, H / im.height)
    im = im.resize((math.ceil(im.width * s), math.ceil(im.height * s)), Image.LANCZOS)
    l, t = (im.width - W) // 2, (im.height - H) // 2
    im = im.crop((l, t, l + W, t + H))
    z = 0.12
    f = (lambda t: 1 + z * t / dur) if idx % 2 == 0 else (lambda t: 1 + z - z * t / dur)
    c = ImageClip(np.array(im)).with_duration(dur).resized(f).with_position("center")
    return CompositeVideoClip([c], size=(W, H)).with_duration(dur)

FONT_SUB = None
def sub_image(words, active):
    global FONT_SUB
    FONT_SUB = FONT_SUB or find_font(90)
    img = Image.new("RGBA", (W, 240), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    words = [w.upper() for w in words]
    space = d.textlength(" ", font=FONT_SUB)
    widths = [d.textlength(w, font=FONT_SUB) for w in words]
    x = (W - (sum(widths) + space * (len(words) - 1))) / 2
    for i, w in enumerate(words):
        col = (255, 225, 0, 255) if i == active else (255, 255, 255, 255)
        d.text((x, 70), w, font=FONT_SUB, fill=col, stroke_width=9, stroke_fill=(0, 0, 0, 255))
        x += widths[i] + space
    return np.array(img)

def subtitle_clips(all_words):
    """Je 1-3 Wörter, das gesprochene Wort leuchtet gelb und 'poppt'."""
    font = find_font(90)
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    chunks, cur = [], []
    for w in all_words:
        cand = cur + [w]
        width = sum(d.textlength(x[0].upper(), font=font) for x in cand) + 30 * len(cand)
        if cur and (len(cand) > 3 or width > 940):
            chunks.append(cur); cur = [w]
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    starts = [w[1] for w in all_words]
    clips, k = [], 0
    for ch in chunks:
        texts = [w[0] for w in ch]
        for j, w in enumerate(ch):
            end = starts[k + 1] if k + 1 < len(starts) else w[2] + 0.3
            end = min(end, w[1] + 1.2)
            c = (ImageClip(sub_image(texts, j))
                 .with_duration(max(0.08, end - w[1]))
                 .resized(lambda t: 1 + 0.18 * max(0, 1 - t / 0.1))
                 .with_start(w[1]).with_position(("center", 1130)))
            clips.append(c)
            k += 1
    return clips

# ------------------------------------------------------------------ Video
def build_video(script, work: Path):
    scenes = script["scenes"]
    durs, all_words, imgs = [], [], []
    t0 = 0.0
    for i, sc in enumerate(scenes):
        mp3 = work / f"s{i}.mp3"
        words = asyncio.run(tts(sc["narration"], mp3))
        dur = AudioFileClip(str(mp3)).duration + 0.25
        all_words += [(w, s + t0, e + t0) for w, s, e in words]
        durs.append(dur); t0 += dur
        png = work / f"s{i}.png"
        if not png.exists():
            print(f"Bild {i + 1}/{len(scenes)} ...")
            make_image(sc["image_prompt"], script["style"], png)
        imgs.append(png)
    if sum(durs) < MIN_SECONDS:                     # garantiert > 1 Minute
        durs[-1] += MIN_SECONDS - sum(durs)
    total = sum(durs)

    visuals, audios, start = [], [], 0.0
    for i, (png, dur) in enumerate(zip(imgs, durs)):
        c = scene_clip(png, dur + 0.25, i)
        if i > 0:
            c = c.with_effects([vfx.CrossFadeIn(0.25)])
        visuals.append(c.with_start(start))
        audios.append(AudioFileClip(str(work / f"s{i}.mp3")).with_start(start))
        start += dur
    if MUSIC_FILE and Path(MUSIC_FILE).exists():
        m = AudioFileClip(MUSIC_FILE).with_effects(
            [afx.AudioLoop(duration=total), afx.MultiplyVolume(0.10)])
        audios.append(m)

    final = (CompositeVideoClip(visuals + subtitle_clips(all_words), size=(W, H))
             .with_duration(total).with_audio(CompositeAudioClip(audios)))
    out = OUT / (re.sub(r"\W+", "_", script["title"])[:50] + f"_{int(time.time())}.mp4")
    final.write_videofile(str(out), fps=FPS, codec="libx264", audio_codec="aac",
                          bitrate="4500k", preset="veryfast", threads=4)
    print(f"Fertig: {out} ({total:.0f} s)")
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
    script = generate_script()
    print("Titel:", script["title"])
    work = OUT / f"work_{int(time.time())}"; work.mkdir()
    video = build_video(script, work)
    h = load_history(); h.append(script["title"]); HISTORY.write_text(json.dumps(h[-200:]))
    caption = script["caption"] + " " + " ".join(script["hashtags"])
    video.with_suffix(".txt").write_text(f"{script['title']}\n\n{caption}\n", encoding="utf-8")
    if do_upload:
        upload(video, script["caption"] + " " + " ".join(script["hashtags"]))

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
