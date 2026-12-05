# Financial Report AI — local scoring of Chinese annual reports

A private, offline research tool: drop Chinese `.txt` annual reports in a folder, and a local AI model (via [Ollama](https://ollama.com)) scores them. Nothing leaves your computer (except the one-time model download).

## 1. Install (one time)

Install **Docker Desktop** (Windows/Mac) from <https://www.docker.com/products/docker-desktop> and start it. Install **Git** if you don't have it.

## 2. Start

```bash
git clone https://github.com/aztecx/financial-reporting-ai.git financial-reporting-ai
cd financial-reporting-ai
docker compose up -d
```

Open **<http://localhost:8501>**.

**First launch:** the default model (`qwen3.5:4b`) downloads automatically (a few GB, several minutes). The app's sidebar shows a "still downloading" message until it's ready. Watch progress with `docker compose logs -f ollama`. The model is stored in a Docker volume, so it is **never downloaded again**, even after updates.

### Windows
Use PowerShell or Docker Desktop with the WSL2 backend (default). Put your files in `data\input_reports` using File Explorer.

### Mac
Works as above (CPU only inside Docker). For **Apple GPU (Metal) speed**: install Ollama from ollama.com, run `ollama pull qwen3.5:4b`, then edit `.env`:
```
OLLAMA_BASE_URL=http://host.docker.internal:11434
```
and run `docker compose up -d app` (starts only the app, not the Docker Ollama).

### University GPU workstation (NVIDIA)
Needs NVIDIA drivers and the NVIDIA Container Toolkit (ask IT if unsure). Then:
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```
Then try bigger models from the app sidebar (e.g. `qwen2.5:14b`).

## 3. Using the app

| Folder | Purpose |
|---|---|
| `data/input_reports/` | Put your `.txt` reports here (sub-folders OK; UTF-8/GBK/GB18030/GB2312 all work) |
| `data/output_results/` | Scores appear here as `.csv` (+ `.db` SQLite backup) |
| `data/rubrics/` | Saved prompt presets (`.json`) |

- **Single Report Lab** – upload one file, edit the prompt, test scoring, save a *Rubric Preset*.
- **Batch Processing** – choose preset + output filename, click *Start / Resume Batch*. Each report is saved immediately; if the PC restarts, click it again and finished files are skipped. Failed files are listed in `<name>_errors.log` and retried next time.
- **Results Explorer** – sort, filter, and read reasoning/risk flags.
- **Sidebar** – switch/download models, set temperature (0.0), seed (42), context window (16384) for reproducible results, and choose the report pre-processor (*Smart Financial Section Extractor* keeps the key sections so long filings fit in memory).

> Reproducibility tip: record the model name, seed, temperature, num_ctx and pre-processor mode in your paper (the model name is saved in every CSV row).

## 4. Change the default model

Edit `DEFAULT_MODEL` in `.env`, then `docker compose up -d`. Or just use the sidebar download box — no restart needed.

## 5. Everyday commands

```bash
docker compose up -d --build   # update after pulling new code
docker compose logs -f         # see logs
docker compose down            # stop (models and results are kept)
```

## Troubleshooting
- *Page says Ollama is starting/downloading*: wait and refresh.
- *Slow or out-of-memory*: use a smaller model, Smart extractor, lower context window.
- *Port 8501 busy*: change the left side of `"8501:8501"` in `docker-compose.yml`.
