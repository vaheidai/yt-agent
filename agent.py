"""The brain + the loop. No framework: just the OpenAI client pointed at LM Studio.

Run from the terminal:   python agent.py "local ai agents"
Or open the chat window: python app.py
"""
import inspect
import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOL_SCHEMAS, TOOLS, set_topic

load_dotenv()

MODEL = os.getenv("MODEL", "google/gemma-4-12b")
MAX_STEPS = int(os.getenv("MAX_STEPS", "10"))

# LM Studio speaks the OpenAI API, so we just point the normal client at localhost.
client = OpenAI(base_url=os.getenv("LMSTUDIO_URL", "http://localhost:1234/v1"), api_key="lm-studio")

SYSTEM_PROMPT = """You are a YouTube research agent. Find videos that did far better than their own channel usually does.
Work in this order:
1. Call search_youtube with the user's exact topic first. You may try one related phrasing after that.
2. Call get_channel_videos for up to 5 of the most relevant channels.
3. Call score_outliers once, with the channel_ids you fetched.
4. Finish with a short Markdown summary. The app already shows the outlier list with thumbnails and links, so do NOT repeat it as a table or list. Write exactly:
   - one or two sentences on what you found, naming the top one or two videos that fit the topic
   - **Patterns**: 2-3 bullets on what those titles have in common
   - **Video idea**: one title you would make next, based on those patterns
Ignore outliers that have nothing to do with the topic. Never calculate scores yourself. Only use numbers that come from score_outliers."""


def run_tool(name: str, raw_args: str) -> str:
    """Run one tool call. On any mistake, return the error as text so the model can fix its own call."""
    if name not in TOOLS:
        return f"Error: there is no tool called '{name}'. Valid tools: {', '.join(TOOLS)}."
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError as e:
        return f"Error: your arguments were not valid JSON ({e}). Send a JSON object."
    params = list(inspect.signature(TOOLS[name]).parameters)
    unknown = [a for a in args if a not in params]
    if unknown:
        return f"Error: {name} has no argument(s) {unknown}. The valid ones are {params}."
    try:
        return json.dumps(TOOLS[name](**args))
    except Exception as e:  # noqa: BLE001 - every failure goes back to the model
        return f"Error while running {name}: {e}"


def run_agent(topic: str):
    """The loop. Yields events (dicts) so the terminal and the chat window can show each step."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Find outlier videos about: {topic}"}]
    yield {"type": "user", "content": topic}
    set_topic(topic)  # results are filtered to the exact words the user typed
    scored = nudged = False

    for step in range(1, MAX_STEPS + 1):
        yield {"type": "step", "step": step, "max": MAX_STEPS}
        reply = client.chat.completions.create(model=MODEL, messages=messages,
                                               tools=TOOL_SCHEMAS, tool_choice="auto")
        msg = reply.choices[0].message

        # Option two: plain text and no tool call means the model is done...
        if not msg.tool_calls:
            # ...unless it skipped the scoring step. Then any numbers it gives are made up, so send it back once.
            if not scored and not nudged:
                nudged = True
                messages.append({"role": "assistant", "content": msg.content or ""})
                messages.append({"role": "user", "content": "You have not called score_outliers yet, so you have no "
                                 "real scores. Fetch the channels and call score_outliers before answering."})
                yield {"type": "assistant", "content": "Tried to answer without scoring. Sent it back to call score_outliers."}
                continue
            yield {"type": "final", "content": msg.content or "", "scored": scored}
            return

        # Option one: it wants tools. Record its request, run each tool, add the results, go again.
        if msg.content:
            yield {"type": "assistant", "content": msg.content}
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                        for c in msg.tool_calls]})
        for call in msg.tool_calls:
            yield {"type": "tool_call", "name": call.function.name, "args": call.function.arguments}
            result = run_tool(call.function.name, call.function.arguments)
            scored = scored or (call.function.name == "score_outliers" and not result.startswith("Error"))
            yield {"type": "tool_result", "name": call.function.name, "result": result,
                   "error": result.startswith("Error")}
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    # The way out: never let a confused model loop forever.
    yield {"type": "final", "content": f"Stopped after {MAX_STEPS} steps without a final answer."}


if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) or input("Topic: ")
    for event in run_agent(topic):
        kind = event["type"]
        if kind == "step":
            print(f"\n--- step {event['step']}/{event['max']} ---")
        elif kind == "tool_call":
            print(f"-> {event['name']}({event['args']})")
        elif kind == "tool_result":
            print(f"<- {event['result'][:300]}")
        elif kind in ("assistant", "final"):
            print(f"\n{event['content']}")
