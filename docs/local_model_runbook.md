# Running a local model (llama.cpp server) for ServiceMate

The model comparison of Task 5 needs one local model next to the hosted one. ServiceMate talks to every
model through the OpenAI-compatible chat protocol, so a local server only needs a base URL and a model name.
This runbook uses the llama.cpp server, which reads the GGUF files of `configs/models.yaml`.

What is verified and what is not is listed at the end. The lab (Prayogshala) limits are not known (assumption
A7: internet, GPU and permissions are checked on day 1), so every step has a fallback.

## 1. Pick a model

| Id in `configs/models.yaml` | Files | Download | Licence | When to use |
|---|---|---|---|---|
| `llama-3.2-3b-instruct` | 1 | 2.0 GB | Llama 3.2 community | first try, usable on a CPU |
| `qwen2.5-3b-instruct` | 1 | 1.9 GB | Qwen research | second small model |
| `qwen2.5-7b-instruct` | 2 (one folder) | 4.7 GB | Apache 2.0 | the 7B to 8B model of the comparison |
| `llama-3.1-8b-instruct` | 1 | 4.9 GB | Llama 3.1 community | the 7B to 8B model of the comparison |

All are Q4_K_M (4-bit weights). Free RAM should be at least the download size plus about 1 GB. A model with
a small context is enough: the whole prompt plus reply stays within 3,000 tokens, so `-c 4096` is plenty.

## 2. Get the model files

```bash
python -m servicemate models list
python -m servicemate models download llama-3.2-3b-instruct --dest models
```

The download resumes after a break (run the same command again), is written to `<file>.part` and renamed only
after the size and the sha256 of the catalog match. If the lab has no internet access, download on another
machine, copy the folder `models/` into the lab and check it there:

```bash
python -m servicemate models verify llama-3.2-3b-instruct --dest models   # exit code 0 = all files OK
```

Behind a proxy set `HTTPS_PROXY` first; the downloader uses the standard library and honours it.

## 3. Get llama-server

Pick one way.

1. A prebuilt release from the llama.cpp releases page (https://github.com/ggml-org/llama.cpp/releases), the
   archive for your operating system. Unpack it and use the `llama-server` binary in it.
2. Build it (needs git, cmake and a C++ compiler):

   ```bash
   git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
   cmake -B build
   cmake --build build --config Release -t llama-server
   ```

   The binary is `build/bin/llama-server`.
3. Ollama instead of llama.cpp: install it, `ollama pull <tag>`, and use `http://127.0.0.1:11434/v1` as base
   URL with the tag as model name. The model file is then not the one of the catalog, so write the tag in the
   run manifest.

## 4. Start the server

```bash
llama-server -m models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --alias llama-3.2-3b-instruct \
  --host 127.0.0.1 --port 8080 -c 4096 -np 1 -t "$(nproc)"
```

- `-m` the model file. For a split model (`qwen2.5-7b-instruct`) give the first part; both parts must be in
  the same folder. If your build does not load the second part, merge them once with
  `llama-gguf-split --merge <first part> <merged>.gguf`.
- `--alias` the name the server reports. Use the id of the catalog, then the manifest shows the same name.
- `--port 8080` is passed on purpose: the default port differs between llama.cpp versions.
- `-np 1` one slot, so that the whole context belongs to the one conversation.
- `-t` the number of CPU threads. With a GPU build add `-ngl 99` to offload all layers.

Wait until the model is loaded:

```bash
curl http://127.0.0.1:8080/health          # {"status":"ok"} when ready, HTTP 503 while loading
curl http://127.0.0.1:8080/v1/models       # lists the model
```

Keep the server in its own terminal (or start it with `nohup ... > logs/llama-server.log 2>&1 &`). Do not
bind it to `0.0.0.0` without `--api-key`: the server has no login of its own.

## 5. Point ServiceMate at it

In `.env` (not in git):

```
SERVICEMATE_LOCAL_BASE_URL=http://127.0.0.1:8080/v1
SERVICEMATE_LOCAL_MODEL=llama-3.2-3b-instruct
```

In `configs/settings.yaml`:

```yaml
llm:
  provider: local
  timeout_s: 300       # a CPU needs minutes for a long answer
  max_retries: 0
  json_mode: false     # try true: the llama.cpp server accepts response_format json_object
```

Check the connection, the token counts and the JSON steps, then talk to the assistant with the real tools:

```bash
python -m servicemate smoke
python -m servicemate chat --customer C-101 --session-date 2026-12-07 --db data/grooming.db
```

`smoke` prints a table of checks: the connection, the prompt and completion tokens, the 3,000-token cap and
whether the model answers in the JSON step format. A small model that fails the JSON check will not do well
in the agent loop: lower the temperature (already 0 for tool steps), try `json_mode: true`, or move to the 7B
or 8B model.

## 6. What to record for the report and the run manifest

| Item | Where to read it |
|---|---|
| model id and file name | `configs/models.yaml` |
| file sha256 | `python -m servicemate models verify <id>` passes, so it equals the catalog value |
| llama.cpp build | `llama-server --version` |
| quantisation, context, threads, slots | the command line of step 4 (Q4_K_M, `-c 4096`, `-t`, `-np 1`) |
| speed | `timings.predicted_per_second` in the server reply, or the latency columns of the evaluation |
| machine | CPU model, cores and RAM of the lab machine (`lscpu`, `free -h`), and whether a GPU was used |

The cost of a local model is an assumed hourly compute price divided by the measured calls per hour; state
the assumption (roadmap, Appendix C).

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `connection refused` | the server is not running or uses another port: check step 4 and the base URL |
| `/health` answers 503 | the model is still loading, wait |
| the client times out | raise `llm.timeout_s`, use a smaller model, check the threads with `top` |
| out of memory, process killed | a smaller model, `-c 3072`, close other programs |
| the reply is not JSON | `json_mode: true`, a 7B or 8B model, or the repair step of the agent (M4) |
| `smoke` says the 3,000-token cap is exceeded | the prompt is too long: look at the segment sizes in the log |
| a split model does not load | pass the first part, keep both parts in one folder, or merge them (step 4) |

## Verified and not verified

Verified from the llama.cpp server documentation (read on 2026-12-05): the options `-m`, `--alias`, `--host`,
`--port`, `-c`, `-np`, `-t`, `-ngl`, the `/health` and `/v1/models` endpoints, the OpenAI-compatible
`/v1/chat/completions` with `response_format`, the `usage` and `timings` fields, the source build commands, and
the default port of the current version (9931, not 8080). The downloader is tested against a local server
that supports `Range` requests, and the catalog sizes and checksums were compared with the Hugging Face
file listings.

Not verified (no model was run for this repository): the speed on the lab machine, whether the lab allows
downloads or a server process, the exact archive names of the prebuilt releases, the Ollama commands, and
whether your llama.cpp build loads a split GGUF from its first part.
