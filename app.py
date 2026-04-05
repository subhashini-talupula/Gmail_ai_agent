from datetime import datetime
from pathlib import Path
import json
import os
import pickle
from urllib import error as url_error
from urllib import request as url_request
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# Load model
BASE_DIR = Path(__file__).resolve().parent


def load_local_env_file(env_path):
    allowed_keys = {
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "LLM_PROVIDER",
        "OPENAI_INPUT_COST_PER_1M",
        "OPENAI_OUTPUT_COST_PER_1M",
        "GROQ_INPUT_COST_PER_1M",
        "GROQ_OUTPUT_COST_PER_1M",
        "GEMINI_INPUT_COST_PER_1M",
        "GEMINI_OUTPUT_COST_PER_1M",
    }

    if not env_path.exists():
        return

    try:
        with open(env_path, "r", encoding="utf-8") as file:
            for raw_line in file:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue

                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip("\"").strip("'")

                if key in allowed_keys and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        return


load_local_env_file(BASE_DIR / ".env")

model = pickle.load(open(BASE_DIR / "model.pkl", "rb"))
vectorizer = pickle.load(open(BASE_DIR / "vectorizer.pkl", "rb"))
MODEL_PATH = BASE_DIR / "model.pkl"
STATS_PATH = BASE_DIR / "analytics.json"
VALID_LABELS = ["urgent", "work", "personal", "spam"]
VALID_PROVIDERS = ["openai", "groq", "gemini"]


def read_float_env(name, default):
    raw = os.getenv(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip() or "llama-3.1-8b-instant"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash").strip() or "gemini-1.5-flash"
DEFAULT_PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower() or "openai"

PRICE_PER_1M = {
    "openai": {
        "input": read_float_env("OPENAI_INPUT_COST_PER_1M", 0.15),
        "output": read_float_env("OPENAI_OUTPUT_COST_PER_1M", 0.60),
    },
    "groq": {
        "input": read_float_env("GROQ_INPUT_COST_PER_1M", 0.00),
        "output": read_float_env("GROQ_OUTPUT_COST_PER_1M", 0.00),
    },
    "gemini": {
        "input": read_float_env("GEMINI_INPUT_COST_PER_1M", 0.00),
        "output": read_float_env("GEMINI_OUTPUT_COST_PER_1M", 0.00),
    },
}


def provider_has_key(provider):
    if provider == "openai":
        return bool(OPENAI_API_KEY)
    if provider == "groq":
        return bool(GROQ_API_KEY)
    if provider == "gemini":
        return bool(GEMINI_API_KEY)
    return False


def provider_model_name(provider):
    if provider == "openai":
        return OPENAI_MODEL
    if provider == "groq":
        return GROQ_MODEL
    if provider == "gemini":
        return GEMINI_MODEL
    return ""


def load_stats():
    default_stats = {
        "total_predictions": 0,
        "label_counts": {label: 0 for label in VALID_LABELS},
        "feedback_total": 0,
        "feedback_correct": 0,
        "feedback_wrong": 0,
        "accuracy_history": [],
        "llm_usage": {
            "total_calls": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "provider_breakdown": {
                "openai": {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
                "groq": {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
                "gemini": {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            },
            "recent_calls": [],
        },
        "last_updated": None,
    }

    if not STATS_PATH.exists():
        return default_stats

    try:
        with open(STATS_PATH, "r", encoding="utf-8") as file:
            saved = json.load(file)
    except (json.JSONDecodeError, OSError):
        return default_stats

    default_stats.update(saved)
    for label in VALID_LABELS:
        default_stats["label_counts"].setdefault(label, 0)
    default_stats.setdefault("accuracy_history", [])
    default_stats.setdefault("llm_usage", default_stats["llm_usage"])
    usage = default_stats["llm_usage"]
    usage.setdefault("total_calls", 0)
    usage.setdefault("total_prompt_tokens", 0)
    usage.setdefault("total_completion_tokens", 0)
    usage.setdefault("total_tokens", 0)
    usage.setdefault("estimated_cost_usd", 0.0)
    usage.setdefault("provider_breakdown", {})
    usage.setdefault("recent_calls", [])

    for provider in VALID_PROVIDERS:
        usage["provider_breakdown"].setdefault(
            provider,
            {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
            },
        )

    return default_stats


def save_stats(stats):
    stats["last_updated"] = datetime.now().isoformat(timespec="seconds")
    with open(STATS_PATH, "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)


def update_prediction_stats(label):
    stats = load_stats()
    stats["total_predictions"] += 1
    if label in stats["label_counts"]:
        stats["label_counts"][label] += 1
    save_stats(stats)


def update_feedback_stats(is_correct):
    stats = load_stats()
    stats["feedback_total"] += 1
    if is_correct:
        stats["feedback_correct"] += 1
    else:
        stats["feedback_wrong"] += 1

    accuracy = 0.0
    if stats["feedback_total"] > 0:
        accuracy = round((stats["feedback_correct"] / stats["feedback_total"]) * 100, 2)

    stats["accuracy_history"].append(
        {
            "t": datetime.now().strftime("%H:%M:%S"),
            "accuracy": accuracy,
        }
    )
    stats["accuracy_history"] = stats["accuracy_history"][-40:]
    save_stats(stats)


def log_llm_usage(provider, model_name, usage_data, status_message):
    stats = load_stats()
    usage = stats["llm_usage"]

    prompt_tokens = int(usage_data.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage_data.get("completion_tokens", 0) or 0)
    total_tokens = int(usage_data.get("total_tokens", prompt_tokens + completion_tokens) or 0)

    input_cost = (prompt_tokens / 1_000_000) * PRICE_PER_1M[provider]["input"]
    output_cost = (completion_tokens / 1_000_000) * PRICE_PER_1M[provider]["output"]
    estimated_cost = round(input_cost + output_cost, 8)

    usage["total_calls"] += 1
    usage["total_prompt_tokens"] += prompt_tokens
    usage["total_completion_tokens"] += completion_tokens
    usage["total_tokens"] += total_tokens
    usage["estimated_cost_usd"] = round(usage["estimated_cost_usd"] + estimated_cost, 8)

    provider_data = usage["provider_breakdown"][provider]
    provider_data["calls"] += 1
    provider_data["prompt_tokens"] += prompt_tokens
    provider_data["completion_tokens"] += completion_tokens
    provider_data["total_tokens"] += total_tokens
    provider_data["estimated_cost_usd"] = round(provider_data["estimated_cost_usd"] + estimated_cost, 8)

    usage["recent_calls"].append(
        {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "provider": provider,
            "model": model_name,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": estimated_cost,
            "status": status_message,
        }
    )
    usage["recent_calls"] = usage["recent_calls"][-20:]
    save_stats(stats)

def generate_reply(label, email_text):
    text = email_text.lower()
    opener = "Thanks for your email"

    if "hi" in text or "hello" in text:
        opener = "Hi there"
    if "team" in text:
        opener = "Hello team"

    if label == "urgent":
        if "meeting" in text:
            return f"{opener}. I understand this is urgent, and I can join the meeting. I will confirm the exact time shortly."
        if "deadline" in text:
            return f"{opener}. I have noted the urgent deadline and will prioritize this immediately. I will share an update soon."
        return f"{opener}. I understand this is urgent and I will handle it first. I will get back to you shortly."

    if label == "work":
        if "schedule" in text or "meeting" in text:
            return f"{opener}. Happy to coordinate this. Let us schedule a meeting; please share your available slots."
        return f"{opener}. I appreciate the update. I will review the details and get back to you with next steps."

    if label == "personal":
        return f"{opener}. Great to hear from you. I will get back to you soon."

    if label == "spam":
        return "This message appears promotional or suspicious. For safety, I will not engage with it."

    replies = {
        "urgent": "Thanks for the message. I will prioritize this.",
        "work": "Noted. I will check and get back to you.",
        "personal": "Sounds good. Let us connect soon.",
        "spam": "This looks like spam. Ignoring it.",
    }
    return replies.get(label, "Okay.")


def build_prompt(label, email_text):
    return (
        "You are an email assistant. Generate one short, professional reply (max 2 sentences). "
        f"Detected email category: {label}. "
        "Be polite, clear, and action-oriented. "
        f"Email content: {email_text}"
    )


def call_openai_compatible(api_url, api_key, model_name, prompt):
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You write concise, human-sounding email replies."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.5,
        "max_tokens": 120,
    }

    req = url_request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    with url_request.urlopen(req, timeout=25) as response:
        body = response.read().decode("utf-8")
        data = json.loads(body)
        reply = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        usage_data = {
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "total_tokens": int(usage.get("total_tokens", 0) or 0),
        }
        return reply, usage_data


def call_gemini(api_key, model_name, prompt):
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.5,
            "maxOutputTokens": 160,
        },
    }
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    req = url_request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with url_request.urlopen(req, timeout=25) as response:
        body = response.read().decode("utf-8")
        data = json.loads(body)
        reply = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        usage = data.get("usageMetadata", {})
        usage_data = {
            "prompt_tokens": int(usage.get("promptTokenCount", 0) or 0),
            "completion_tokens": int(usage.get("candidatesTokenCount", 0) or 0),
            "total_tokens": int(usage.get("totalTokenCount", 0) or 0),
        }
        return reply, usage_data


def call_provider(provider, label, email_text):
    if provider not in VALID_PROVIDERS:
        return None, None, "Invalid provider selected."

    if not provider_has_key(provider):
        env_name = {
            "openai": "OPENAI_API_KEY",
            "groq": "GROQ_API_KEY",
            "gemini": "GEMINI_API_KEY",
        }[provider]
        return None, None, f"{provider.upper()} key missing. Set {env_name} in .env."

    prompt = build_prompt(label, email_text)
    model_name = provider_model_name(provider)

    try:
        if provider == "openai":
            reply, usage_data = call_openai_compatible(
                "https://api.openai.com/v1/chat/completions",
                OPENAI_API_KEY,
                model_name,
                prompt,
            )
        elif provider == "groq":
            reply, usage_data = call_openai_compatible(
                "https://api.groq.com/openai/v1/chat/completions",
                GROQ_API_KEY,
                model_name,
                prompt,
            )
        else:
            reply, usage_data = call_gemini(GEMINI_API_KEY, model_name, prompt)

        log_llm_usage(provider, model_name, usage_data, "ok")
        return reply, f"Live LLM reply ({provider}:{model_name})", None
    except (url_error.URLError, url_error.HTTPError, KeyError, IndexError, json.JSONDecodeError):
        log_llm_usage(provider, model_name, {}, "error")
        return None, None, f"{provider.upper()} request failed. Falling back to local reply."


def get_reply(reply_mode, provider, label, email_text):
    if reply_mode == "llm":
        llm_reply, llm_source, llm_error = call_provider(provider, label, email_text)
        if llm_reply:
            return llm_reply, "llm", llm_source, provider
        local_reply = generate_reply(label, email_text)
        return local_reply, "local", llm_error or "Fallback to local reply", provider

    return generate_reply(label, email_text), "local", "Local smart template reply", provider


def online_learn(email_text, label):
    if label not in VALID_LABELS:
        return

    features = vectorizer.transform([email_text])
    model.partial_fit(features, [label], classes=VALID_LABELS)
    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model, file)

@app.route("/", methods=["GET", "POST"])
def home():
    email_text = ""
    prediction = ""
    reply = ""
    reply_mode = "local"
    reply_source = ""
    provider = DEFAULT_PROVIDER if DEFAULT_PROVIDER in VALID_PROVIDERS else "openai"

    if request.method == "POST":
        email_text = request.form.get("email", "").strip()
        reply_mode = request.form.get("reply_mode", "local").strip().lower()
        provider = request.form.get("provider", provider).strip().lower()
        if reply_mode not in {"local", "llm"}:
            reply_mode = "local"
        if provider not in VALID_PROVIDERS:
            provider = DEFAULT_PROVIDER if DEFAULT_PROVIDER in VALID_PROVIDERS else "openai"

        if email_text:
            data = vectorizer.transform([email_text])
            prediction = model.predict(data)[0]
            update_prediction_stats(prediction)

            reply, reply_mode, reply_source, provider = get_reply(
                reply_mode,
                provider,
                prediction,
                email_text,
            )

    return render_template(
        "index.html",
        email_text=email_text,
        prediction=prediction,
        reply=reply,
        reply_mode=reply_mode,
        reply_source=reply_source,
        provider=provider,
        valid_providers=VALID_PROVIDERS,
        valid_labels=VALID_LABELS,
        provider_keys={name: provider_has_key(name) for name in VALID_PROVIDERS},
    )


@app.route("/feedback", methods=["POST"])
def feedback():
    email_text = request.form.get("email", "").strip()
    predicted_label = request.form.get("predicted_label", "").strip().lower()
    feedback_type = request.form.get("feedback", "").strip().lower()
    correct_label = request.form.get("correct_label", "").strip().lower()

    if not email_text or predicted_label not in VALID_LABELS:
        return jsonify({"ok": False, "message": "Missing email or prediction."}), 400

    if feedback_type == "up":
        online_learn(email_text, predicted_label)
        update_feedback_stats(True)
        return jsonify({"ok": True, "message": "Thanks. Model reinforced with this example."})

    if feedback_type == "down":
        target_label = correct_label if correct_label in VALID_LABELS else "work"
        online_learn(email_text, target_label)
        update_feedback_stats(False)
        return jsonify(
            {
                "ok": True,
                "message": f"Updated. Model retrained with label '{target_label}'.",
            }
        )

    return jsonify({"ok": False, "message": "Invalid feedback type."}), 400


@app.route("/analytics")
def analytics():
    stats = load_stats()
    total_feedback = stats["feedback_total"]
    if total_feedback > 0:
        accuracy = round((stats["feedback_correct"] / total_feedback) * 100, 2)
    else:
        accuracy = 0.0

    chart_rows = []
    total_predictions = max(stats["total_predictions"], 1)
    for label, count in stats["label_counts"].items():
        percent = round((count / total_predictions) * 100, 2)
        chart_rows.append({"label": label, "count": count, "percent": percent})

    return render_template(
        "analytics.html",
        stats=stats,
        accuracy=accuracy,
        chart_rows=chart_rows,
        accuracy_history=stats.get("accuracy_history", []),
        llm_usage=stats.get("llm_usage", {}),
    )

if __name__ == "__main__":
    app.run(debug=True)