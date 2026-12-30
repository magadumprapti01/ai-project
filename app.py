import json
import os
from flask import Flask, Response, render_template, request, stream_with_context
from groq import Groq

app = Flask(__name__)

SYSTEM_PROMPT = {
    "role": "system",
    "content": "You are Prapti's GPT, a helpful, friendly, and concise AI assistant.",
}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    messages = data.get("messages")

    if not messages and data.get("message"):
        messages = [{"role": "user", "content": str(data["message"])}]

    if not messages or not isinstance(messages, list):
        return {"error": "Please provide a valid message."}, 400

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return {"error": "GROQ_API_KEY environment variable is not set."}, 500

    client = Groq(api_key=api_key)
    conversation = [SYSTEM_PROMPT] + messages[-20:]

    def generate():
        try:
            stream = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=conversation,
                temperature=0.7,
                max_completion_tokens=2048,
                stream=True,
            )

            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta:
                    content = chunk.choices[0].delta.content
                    if content:
                        yield f"data:{json.dumps(content)}\n\n"

        except Exception as exc:
            yield f"data:{json.dumps({'error': str(exc)})}\n\n"
        finally:
            yield "data:[DONE]\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)