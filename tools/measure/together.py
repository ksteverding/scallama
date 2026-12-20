# together.py PORT N [TOKENS] : N chat requests at once against an OpenAI-compatible server
# on this machine, and the tokens a second they make in total. TEMPERATURE (default 0) sets
# the sampling temperature of every request.
import json, os, sys, threading, time, urllib.request
port, n = sys.argv[1], int(sys.argv[2])
tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 200
made = [0] * n
def ask(i):
    body = json.dumps({"model": "m", "max_tokens": tokens, "temperature": float(os.environ.get("TEMPERATURE", "0")), "messages": [
        {"role": "user", "content": f"Write a long essay about topic number {i}: rivers, engines, forests, stars."}]}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    made[i] = json.load(urllib.request.urlopen(request, timeout=1800))["usage"]["completion_tokens"]
began = time.time()
threads = [threading.Thread(target=ask, args=(i,)) for i in range(n)]
[t.start() for t in threads]; [t.join() for t in threads]
print(f"{n} together: {sum(made) / (time.time() - began):.1f} tokens/s total")
