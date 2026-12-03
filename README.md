# Local AI Agent: YouTube outlier finder

A local model + 3 tools + 1 loop. No framework.

| File | What it is |
|---|---|
| `tools.py` | The hands: `search_youtube`, `get_channel_videos`, `score_outliers`, plus the tool descriptions the model reads |
| `agent.py` | The brain + the loop (step limit, errors fed back to the model) |
| `app.py` + `static/index.html` | The chat window that shows every step live |

## Run it

1. In LM Studio, load a model with tool-calling support and click **Start Server** (port 1234).
2. Set up the project:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env    # then paste your YouTube API key into .env
   ```
3. Run it:
   ```bash
   python app.py                       # chat window at http://localhost:5000
   python agent.py "local ai agents"   # or straight in the terminal
   ```

## Get a free YouTube API key

console.cloud.google.com → APIs & Services → Library → enable **YouTube Data API v3** → Credentials → Create API key.
Restrict the key to YouTube Data API v3. The free tier allows about 100 searches a day; one run uses a few searches
plus cheap calls for channel videos.

## Change the model or step limit

Edit `MODEL` and `MAX_STEPS` in `.env`. The `MODEL` value must match the model id LM Studio shows.
