import os
if os.environ.get("B8_ADAPTER") in {"bailian", "glm", "vllm"}:
    import datetime
    import email.utils
    import json
    import random
    import time
    import requests
    _post = requests.post
    _logged = False
    def _native_thinking(url, *args, **kwargs):
        global _logged
        body = kwargs.get("json")
        target = str(url).endswith("/chat/completions") and isinstance(body, dict) and body.get("model") == os.environ.get("B8_MODEL")
        if target:
            body = dict(body)
            adapter = os.environ["B8_ADAPTER"]
            if adapter == "bailian":
                body["enable_thinking"] = True
                body.pop("reasoning_effort", None)
            elif adapter == "glm":
                body["thinking"] = {"type": "enabled"}
                if os.environ.get("B8_GLM_EFFORT") == "high": body["reasoning_effort"] = "high"
            kwargs["json"] = body
            if not _logged:
                fields = {k: body.get(k) for k in ["model","max_tokens","temperature","top_p","top_k","repetition_penalty","enable_thinking","chat_template_kwargs","thinking","reasoning_effort"]}
                print("B8_TRANSPORT " + json.dumps(fields), flush=True)
                _logged = True
        attempt = 0
        while True:
            response = _post(url, *args, **kwargs)
            if not target or response.status_code != 429:
                return response
            attempt += 1
            retry_after = response.headers.get("Retry-After")
            delay = None
            if retry_after:
                try: delay = float(retry_after)
                except ValueError:
                    try: delay = (email.utils.parsedate_to_datetime(retry_after) - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
                    except (ValueError, TypeError): pass
            if delay is None:
                delay = random.uniform(0.8, 1.2) * min(60, 2 ** min(attempt, 6))
            delay = max(1, delay)
            print("B8_HTTP_429_RETRY " + json.dumps({"model": os.environ.get("B8_MODEL"), "attempt": attempt, "wait_seconds": round(delay, 2), "retry_after": retry_after, "body": response.text[:1600]}, ensure_ascii=False), flush=True)
            response.close()
            time.sleep(delay)
    requests.post = _native_thinking
