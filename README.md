# ISCO-08 Classification App

Streamlit application for assisted ISCO-08 occupation classification using European Social Survey fields and local Ollama embeddings.

## Docker Compose

From the repository root, use Docker Compose v2 to start the app and Ollama.

```bash
docker compose up --build -d
```

Compose downloads the 4.7 GB `qwen3-embedding:8b` model before starting Streamlit on the first run. Ollama runs on the CPU. If Docker runs inside a VM, allocate enough memory there for the model and the app. The first classification can take longer while Ollama loads the model into memory. [Ollama model details](https://ollama.com/library/qwen3-embedding:8b)

Open [http://localhost:8501](http://localhost:8501) once `docker compose ps` lists the app as healthy. The app listens on the host's loopback interface. To use a different host port, run `APP_PORT=8502 docker compose up --build -d`.

```bash
docker compose ps -a
docker compose logs --tail=50 ollama-init ollama app
```

Stop the stack with `docker compose down`. The `app-data` volume keeps the questionnaire and coding databases and saved working sessions. The `ollama-models` volume keeps the downloaded model. Both volumes survive container recreation and shutdown. Adding `--volumes` to `down` deletes them.

## Local Run

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Pull the local embedding model:

```bash
ollama pull qwen3-embedding:8b
```

Run the app:

```bash
python3 -m streamlit run app.py
```

The app requires a running Ollama service and the `qwen3-embedding:8b` model.

## Users

The app includes a simple local Streamlit login gate with users `User1` through `User10`.

## Deployment Files

Main Streamlit file:

```text
app.py
```

The app bundles required ISCO embedding files under `isco_embeddings/` and logo assets under `assets/`.

## GitHub Pages

GitHub Pages can only serve static files. It cannot run this Streamlit/Ollama application.

The project information page is intended for:

`https://analytics-umcs.github.io/isco-classification/`

To run the actual app publicly, deploy it to a Python-capable host with Ollama access, such as a VM, internal server, or Streamlit-compatible platform. A hosted environment without Ollama can render the interface, but model-backed classification will fail until Ollama is provided.
