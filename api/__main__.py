import os, threading, webbrowser
import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    if not os.environ.get("NO_BROWSER"):
        threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    uvicorn.run("api.main:app", host="127.0.0.1", port=port, log_level="warning")
