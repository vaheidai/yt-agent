"""The agent's hands: three plain Python functions, plus their descriptions for the model.

The model never sees this code. It only sees TOOL_SCHEMAS at the bottom of this file.
"""
import os
import re
import statistics

import requests

API = "https://www.googleapis.com/youtube/v3"

# Full video data stays here, in Python. The model only ever gets small summaries.
CHANNEL_VIDEOS: dict[str, dict] = {}


def _get(endpoint: str, **params) -> dict:
    params["key"] = os.environ["YOUTUBE_API_KEY"]
    r = requests.get(f"{API}/{endpoint}", params=params, timeout=20)
    if r.status_code != 200:
        raise RuntimeError(f"YouTube API {endpoint} failed ({r.status_code}): {r.text[:200]}")
    return r.json()


def _seconds(iso_duration: str) -> int:
    """'PT12M19S' -> 739. Used to skip Shorts, which would skew a channel's median."""
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso_duration or "")
    if not m:
        return 0
    d, h, mi, s = (int(x or 0) for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + s


# Videos the search itself found, per channel. These are the on-topic videos we most want scored,
# even when they are older than the channel's latest uploads.
SEARCH_HITS: dict[str, set[str]] = {}


def _video_stats(ids: list[str]) -> list[dict]:
    """views + title for up to 50 video ids, skipping Shorts (they would skew a channel's median)."""
    if not ids:
        return []
    data = _get("videos", part="snippet,statistics,contentDetails", id=",".join(ids[:50]))
    return [{"title": v["snippet"]["title"], "views": int(v["statistics"].get("viewCount", 0)),
             "url": f"https://www.youtube.com/watch?v={v['id']}"}
            for v in data.get("items", []) if _seconds(v["contentDetails"].get("duration")) > 60]


# ---------------------------------------------------------------- tool 1
def search_youtube(topic: str, max_results: int = 20) -> dict:
    """Find videos about a topic and the channels that posted them."""
    data = _get("search", part="snippet", type="video", q=topic,
                maxResults=min(max_results, 50), order="relevance")
    channels = {}
    for item in data.get("items", []):
        s = item["snippet"]
        SEARCH_HITS.setdefault(s["channelId"], set()).add(item["id"]["videoId"])
        channels.setdefault(s["channelId"], {"channel_id": s["channelId"],
                                             "channel": s["channelTitle"],
                                             "example_video": s["title"]})
    return {"topic": topic, "channels": list(channels.values())}


# ---------------------------------------------------------------- tool 2
def get_channel_videos(channel_id: str, max_videos: int = 50) -> dict:
    """Pull a channel's recent uploads (its normal) plus the on-topic videos search found on it."""
    ch = _get("channels", part="snippet,contentDetails", id=channel_id)
    if not ch.get("items"):
        raise ValueError(f"No channel found with id '{channel_id}'. Use a channel_id from search_youtube.")
    info = ch["items"][0]
    uploads = info["contentDetails"]["relatedPlaylists"]["uploads"]

    items = _get("playlistItems", part="contentDetails", playlistId=uploads,
                 maxResults=min(max_videos, 50)).get("items", [])
    videos = _video_stats([i["contentDetails"]["videoId"] for i in items])
    seen = {v["url"] for v in videos}
    hits = [v for v in _video_stats(sorted(SEARCH_HITS.get(channel_id, set()))) if v["url"] not in seen]

    CHANNEL_VIDEOS[channel_id] = {"channel": info["snippet"]["title"], "videos": videos, "hits": hits}
    # Keep the result small: the model needs to know it worked, not every video.
    return {"channel_id": channel_id, "channel": info["snippet"]["title"],
            "videos_fetched": len(videos) + len(hits), "next": "call score_outliers when you have enough channels"}


# ---------------------------------------------------------------- tool 3
STOPWORDS = {"the", "and", "for", "with", "how", "you", "your", "what", "about", "video", "videos"}

# The exact topic the user typed. Set by the agent, NOT chosen by the model,
# so the model can't widen "n8n" into "n8n automation agent" and let unrelated videos in.
USER_TOPIC = {"value": ""}


def set_topic(topic: str) -> None:
    USER_TOPIC["value"] = topic


def _keywords(topic: str) -> list[str]:
    """'Claude Code' -> ['claude', 'code']. Words under 3 letters ('AI') are too generic to filter on."""
    words = [w for w in re.findall(r"[a-z0-9]+", topic.lower()) if len(w) >= 3 and w not in STOPWORDS]
    return [w[:-1] if len(w) > 4 and w.endswith("s") else w for w in words]  # 'agents' also matches 'agent'


def _on_topic(title: str, words: list[str]) -> bool:
    """Every topic word must appear in the title as a word (so 'n8n' matches 'n8n tutorial', not 'n8ntastic')."""
    t = title.lower()
    return all(re.search(rf"\b{re.escape(w)}", t) for w in words)


def score_outliers(channel_ids: list[str], min_score: float = 3.0, top_n: int = 10) -> dict:
    """Score fetched videos against their own channel's median views. Python does the math.

    The median uses ALL of a channel's videos (that is its normal), but only videos whose
    title contains the user's exact topic are returned.
    """
    missing = [c for c in channel_ids if c not in CHANNEL_VIDEOS]
    if missing:
        raise ValueError(f"These channels were not fetched yet: {missing}. Call get_channel_videos first.")
    words = _keywords(USER_TOPIC["value"])

    scored = []
    for cid in channel_ids:
        ch = CHANNEL_VIDEOS[cid]
        views = [v["views"] for v in ch["videos"]]  # the channel's normal = its recent uploads
        if len(views) < 4:  # a median of 1-3 videos means nothing
            continue
        median = statistics.median(views) or 1
        for v in ch["videos"] + ch.get("hits", []):
            if words and not _on_topic(v["title"], words):
                continue
            scored.append({"title": v["title"], "channel": ch["channel"], "views": v["views"],
                           "channel_median": int(median), "score": round(v["views"] / median, 1), "url": v["url"]})

    scored.sort(key=lambda r: r["score"], reverse=True)
    results = [r for r in scored if r["score"] >= min_score]
    # Nothing cleared the bar? Show the closest on-topic videos instead of an empty screen, and say so.
    below = not results and bool(scored)
    if below:
        results = scored[:5]
    return {"outliers": results[:top_n], "below_threshold": below, "min_score": min_score,
            "on_topic_videos": len(scored), "channels_scored": len(channel_ids), "topic": USER_TOPIC["value"],
            "note": "The app already shows these outliers to the user as cards. In your final reply, do not list "
                    "the videos or their numbers again. Write only a one-sentence summary, **Patterns** (2-3 bullets) "
                    "and **Video idea** (one title)."}


TOOLS = {"search_youtube": search_youtube,
         "get_channel_videos": get_channel_videos,
         "score_outliers": score_outliers}

# ---------------------------------------------------------------- what the model sees
# The description is a prompt: say what the tool does AND when to use it.
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "search_youtube",
        "description": "Search YouTube for a topic and return channels that post about it. "
                       "Use this first to find channels to analyze.",
        "parameters": {"type": "object", "properties": {
            "topic": {"type": "string", "description": "What to search for, e.g. 'local AI agents'"},
            "max_results": {"type": "integer", "description": "How many videos to search (default 20)"}},
            "required": ["topic"]}}},
    {"type": "function", "function": {
        "name": "get_channel_videos",
        "description": "Fetch a channel's recent long-form videos and view counts so they can be scored. "
                       "Use this on each promising channel_id returned by search_youtube.",
        "parameters": {"type": "object", "properties": {
            "channel_id": {"type": "string", "description": "A channel_id from search_youtube (starts with UC)"},
            "max_videos": {"type": "integer", "description": "How many recent uploads to fetch (default 50)"}},
            "required": ["channel_id"]}}},
    {"type": "function", "function": {
        "name": "score_outliers",
        "description": "Score fetched videos by views divided by their own channel's median views, and return "
                       "the biggest outliers whose titles match the user's topic. Use this once, after get_channel_videos, instead of doing any math yourself.",
        "parameters": {"type": "object", "properties": {
            "channel_ids": {"type": "array", "items": {"type": "string"},
                            "description": "The channel_ids you fetched with get_channel_videos"},
            "min_score": {"type": "number", "description": "Only return videos at least this many times the median (default 3)"},
            "top_n": {"type": "integer", "description": "How many outliers to return (default 10)"}},
            "required": ["channel_ids"]}}},
]
