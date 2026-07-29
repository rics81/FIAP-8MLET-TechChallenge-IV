"""
modal_app.py

Deploys api/predict_data_api.py (a FastAPI app) as a public web endpoint on
Modal.

Local dev:
    modal serve modal_app.py
    # prints a temporary *.modal.run URL, hot-reloads on save

Production deploy:
    modal deploy modal_app.py
    # prints a stable *.modal.run URL

Before either command works you need:

  1. A Modal account + the CLI authenticated:
         pip install modal
         modal setup

  2. A Modal Secret holding whatever env vars data_pipeline/supabase_client.py
     reads to build its client (check .env.example in the repo for the exact
     names — commonly SUPABASE_URL and SUPABASE_KEY). Create it once with:
         modal secret create supabase-secret SUPABASE_URL=... SUPABASE_KEY=...
     and reference that same name ("supabase-secret") below.

  3. The trained artifacts committed (or otherwise present) at:
         model/joint_autoencoder_lstm.keras
         model/scaler.joblib
     relative to the repo root — same layout run_model.py already writes to.
"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

app = modal.App("tech-challenge-fase4-stock-forecast")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "fastapi[standard]",
        "tensorflow-cpu==2.17.0",
        "scikit-learn",
        "pandas",
        "numpy",
        "joblib",
        "supabase",  # whatever client data_pipeline/supabase_client.py wraps
    )
    # trained model + scaler: baked into the image at build time
    .add_local_dir(ROOT / "model", remote_path="/root/model", copy=True)
    # code: your local packages, mounted in at container startup (must be last)
    .add_local_python_source("ml", "data_pipeline", "api")
)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("supabase-secret")],
    min_containers=0,  # set to 1 to avoid cold starts, costs more
)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def fastapi_app():
    from api.predict_data_api import app as web_app

    return web_app


if __name__ == "__main__":
    app.serve()