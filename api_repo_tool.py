import requests
import json
from gen_ai_hub.orchestration.models.tools import FunctionTool

def api_repo_func(query: str) -> str:
    """
    Generic REST API caller.
    Input must be JSON string with keys: url, method, headers, body.
    Example:
    {"url": "https://api.github.com/repos/langchain-ai/langchain", "method": "GET"}
    """
    try:
        req = json.loads(query)
        url = req.get("url")
        method = req.get("method", "GET").upper()
        headers = req.get("headers", {})
        body = req.get("body", {})

        if not url:
            return "Error: 'url' is required."

        if method == "GET":
            resp = requests.get(url, headers=headers, params=body)
        else:
            resp = requests.request(method, url, headers=headers, json=body)

        if resp.status_code != 200:
            return f"API error {resp.status_code}: {resp.text}"

        return resp.text[:1000]  # limit response size
    except Exception as e:
        return f"Error calling API: {e}"


