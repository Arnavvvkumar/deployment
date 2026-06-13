import requests


COMPLETION_URL = "http://127.0.0.1:8080/completion"
CHAT_URL = "http://127.0.0.1:8080/v1/chat/completions"


def _extract_chat_content(data):
    choices = data.get("choices") or []
    if not choices:
        return ""

    message = choices[0].get("message") or {}
    content = message.get("content", "")

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "".join(parts)

    return str(content)


def run_llama(
    model_path,
    prompt,
    max_tokens=16,
    temperature=0.0,
    top_p=1.0,
    use_chat=False,
    disable_thinking=False,
    stop=None,
):
    """Call the already-running llama-server.

    model_path is accepted for compatibility with the eval scripts, but ignored
    because llama-server has already loaded the model.
    """
    _ = model_path
    if use_chat:
        url = CHAT_URL
        payload = {
            "model": "local-model",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": False,
            "reasoning_format": "none",
        }
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if stop is not None:
            payload["stop"] = stop
    else:
        url = COMPLETION_URL
        payload = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop": stop if stop is not None else ["\n\n", "Context:", "Question:"],
        }

    try:
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"Could not connect to llama-server at {url}. "
            "Start llama-server before running the evaluation scripts."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            f"llama-server request timed out after 120 seconds at {url}."
        ) from exc
    except requests.exceptions.HTTPError as exc:
        body = response.text.strip()[:500]
        raise RuntimeError(
            f"llama-server returned HTTP {response.status_code}: {body}"
        ) from exc

    try:
        data = response.json()
    except ValueError as exc:
        body = response.text.strip()[:500]
        raise RuntimeError(f"llama-server returned non-JSON response: {body}") from exc

    if use_chat:
        return _extract_chat_content(data).strip()

    return data.get("content", "").strip()
