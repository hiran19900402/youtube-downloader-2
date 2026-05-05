"""
YouTube Downloader API - Backend
=====================================
FastAPI-based REST API using yt-dlp for video/audio extraction.
Designed to be decoupled from any frontend and reusable in WordPress or other integrations.

Author: YouTube Downloader Tool
Version: 1.0.0
"""

import os
import re
import time
import uuid
import hashlib
import logging
import asyncio
from pathlib import Path
from typing import Optional
from collections import defaultdict

import yt_dlp
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, validator

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────
DOWNLOAD_DIR = Path("downloads")
DOWNLOAD_DIR.mkdir(exist_ok=True)

CACHE_TTL = 300          # seconds to cache format analysis results
MAX_FILE_AGE = 3600      # seconds before temp files are cleaned up
RATE_LIMIT_WINDOW = 60   # seconds
RATE_LIMIT_MAX = 15      # max requests per window per IP

# ─── In-memory stores ─────────────────────────────────────────────────────────
analysis_cache: dict[str, dict] = {}       # url_hash -> {timestamp, data}
rate_limit_store: dict[str, list] = defaultdict(list)  # ip -> [timestamps]

# ─── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="YouTube Downloader API",
    description="REST API for fetching YouTube video formats and downloading media. "
                "Designed to be embedded in WordPress or any other frontend.",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Restrict in production
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ─── Models ───────────────────────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    url: str

    @validator("url")
    def validate_youtube_url(cls, v):
        v = v.strip()
        patterns = [
            r"^https?://(www\.)?youtube\.com/watch\?v=[\w-]{11}",
            r"^https?://youtu\.be/[\w-]{11}",
            r"^https?://(www\.)?youtube\.com/shorts/[\w-]{11}",
            r"^https?://(www\.)?youtube\.com/embed/[\w-]{11}",
        ]
        if not any(re.match(p, v) for p in patterns):
            raise ValueError("Invalid YouTube URL")
        return v

# ─── Helpers ──────────────────────────────────────────────────────────────────
def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    return forwarded.split(",")[0].strip() if forwarded else request.client.host

def check_rate_limit(ip: str) -> bool:
    now = time.time()
    timestamps = [t for t in rate_limit_store[ip] if now - t < RATE_LIMIT_WINDOW]
    rate_limit_store[ip] = timestamps
    if len(timestamps) >= RATE_LIMIT_MAX:
        return False
    rate_limit_store[ip].append(now)
    return True

def url_hash(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()

def format_bytes(size: Optional[int]) -> Optional[str]:
    if not size:
        return None
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"

def sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "_", name)[:100]

async def cleanup_file(path: Path, delay: int = MAX_FILE_AGE):
    await asyncio.sleep(delay)
    try:
        path.unlink(missing_ok=True)
        logger.info(f"Cleaned up: {path}")
    except Exception as e:
        logger.warning(f"Cleanup failed for {path}: {e}")

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    """Health check endpoint."""
    return {"status": "ok", "service": "YouTube Downloader API", "version": "1.0.0"}

@app.get("/api/health", tags=["Health"])
def health():
    return {"status": "healthy"}


@app.post("/api/analyze", tags=["Core"])
async def analyze(body: AnalyzeRequest, request: Request):
    """
    Analyze a YouTube URL and return available download formats.

    Returns video metadata (title, thumbnail, duration) and a list of
    video/audio formats with quality labels and estimated file sizes.
    """
    ip = get_client_ip(request)
    if not check_rate_limit(ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please wait before retrying.")

    url = body.url
    cache_key = url_hash(url)

    # Serve from cache if fresh
    if cache_key in analysis_cache:
        cached = analysis_cache[cache_key]
        if time.time() - cached["timestamp"] < CACHE_TTL:
            logger.info(f"Cache hit for {url}")
            return cached["data"]

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as e:
        msg = str(e)
        if "Private video" in msg:
            raise HTTPException(status_code=403, detail="This video is private.")
        if "removed" in msg.lower() or "unavailable" in msg.lower():
            raise HTTPException(status_code=404, detail="Video unavailable or removed.")
        raise HTTPException(status_code=400, detail=f"Could not fetch video: {msg[:200]}")
    except Exception as e:
        logger.error(f"Unexpected error analyzing {url}: {e}")
        raise HTTPException(status_code=500, detail="Internal error while analyzing video.")

    formats = info.get("formats", [])

    # Build video format list (deduplicated by resolution)
    seen_heights = set()
    video_formats = []
    for f in reversed(formats):  # highest quality first
        height = f.get("height")
        vcodec = f.get("vcodec", "none")
        acodec = f.get("acodec", "none")
        ext = f.get("ext", "mp4")

        if not height or vcodec == "none":
            continue
        if height in seen_heights:
            continue

        seen_heights.add(height)
        filesize = f.get("filesize") or f.get("filesize_approx")
        video_formats.append({
            "format_id": f["format_id"],
            "quality": f"{height}p",
            "height": height,
            "ext": ext,
            "vcodec": vcodec,
            "acodec": acodec,
            "filesize": filesize,
            "filesize_human": format_bytes(filesize),
            "type": "video+audio" if acodec != "none" else "video-only",
            "fps": f.get("fps"),
            "tbr": f.get("tbr"),
        })

    # Best audio-only format
    audio_formats = []
    for f in formats:
        if f.get("vcodec") == "none" and f.get("acodec") != "none":
            filesize = f.get("filesize") or f.get("filesize_approx")
            audio_formats.append({
                "format_id": f["format_id"],
                "quality": "Audio Only",
                "ext": f.get("ext", "m4a"),
                "acodec": f.get("acodec"),
                "abr": f.get("abr"),
                "filesize": filesize,
                "filesize_human": format_bytes(filesize),
                "type": "audio-only",
            })

    # Pick best audio
    best_audio = sorted(audio_formats, key=lambda x: x.get("abr") or 0, reverse=True)[:1]

    result = {
        "title": info.get("title", "Unknown"),
        "thumbnail": info.get("thumbnail"),
        "duration": info.get("duration"),
        "duration_string": info.get("duration_string"),
        "uploader": info.get("uploader"),
        "view_count": info.get("view_count"),
        "upload_date": info.get("upload_date"),
        "formats": sorted(video_formats, key=lambda x: x["height"], reverse=True),
        "audio_formats": best_audio,
    }

    analysis_cache[cache_key] = {"timestamp": time.time(), "data": result}
    return result


@app.get("/api/download", tags=["Core"])
async def download(
    url: str,
    format_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
    audio_only: bool = False,
):
    """
    Download a video or audio stream from YouTube.

    Pass `audio_only=true` to download as MP3.
    Pass `format_id` from the /analyze response.
    Returns a file download response.
    """
    ip = get_client_ip(request)
    if not check_rate_limit(ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded.")

    # Validate URL again
    try:
        AnalyzeRequest(url=url)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL.")

    job_id = uuid.uuid4().hex
    output_template = str(DOWNLOAD_DIR / f"{job_id}.%(ext)s")

    if audio_only:
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": output_template,
            "quiet": True,
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }],
        }
        expected_ext = "mp3"
    else:
        # If format is video-only, merge with best audio
        ydl_opts = {
            "format": f"{format_id}+bestaudio/best[height<=1080]/best",
            "outtmpl": output_template,
            "quiet": True,
            "merge_output_format": "mp4",
        }
        expected_ext = "mp4"

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            title = info.get("title", "video")
    except yt_dlp.utils.DownloadError as e:
        raise HTTPException(status_code=400, detail=f"Download failed: {str(e)[:200]}")
    except Exception as e:
        logger.error(f"Download error: {e}")
        raise HTTPException(status_code=500, detail="Download failed due to server error.")

    # Find the downloaded file
    candidates = list(DOWNLOAD_DIR.glob(f"{job_id}.*"))
    if not candidates:
        raise HTTPException(status_code=500, detail="Download file not found after processing.")

    filepath = candidates[0]
    safe_title = sanitize_filename(title)
    download_name = f"{safe_title}.{filepath.suffix.lstrip('.')}"

    background_tasks.add_task(cleanup_file, filepath)

    return FileResponse(
        path=str(filepath),
        filename=download_name,
        media_type="application/octet-stream",
    )


# ─── WordPress Integration Notes (see /api/docs for full guide) ──────────────
@app.get("/api/wordpress-guide", tags=["Integration"], include_in_schema=True)
def wordpress_guide():
    """
    Returns integration guidance for embedding this API in a WordPress plugin.
    """
    return {
        "overview": "This API is stateless and CORS-enabled, making it trivial to embed in WordPress.",
        "shortcode_example": "[yt_downloader api_url='https://your-api-domain.com']",
        "steps": [
            "1. Deploy this FastAPI backend (see README for Render/Railway/VPS options).",
            "2. Create a WordPress plugin with a shortcode that renders the frontend HTML.",
            "3. In the plugin, enqueue the frontend JS and pass the API base URL via wp_localize_script.",
            "4. The JS calls POST /api/analyze and GET /api/download — no WordPress-specific code needed.",
            "5. Optionally add a WordPress settings page to configure the API URL and rate limits.",
        ],
        "plugin_structure": {
            "yt-downloader/yt-downloader.php": "Main plugin file with shortcode registration",
            "yt-downloader/assets/app.js": "The decoupled frontend JS (works standalone too)",
            "yt-downloader/assets/style.css": "Styles",
        },
        "wp_localize_script_example": (
            "wp_localize_script('yt-downloader-js', 'YTDConfig', "
            "['api_url' => get_option('ytd_api_url', 'http://localhost:8000')]);"
        ),
    }
