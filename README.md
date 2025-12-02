Local Setup

1.Activate virtual environment
  .venv\Scripts\activate

2.Move into project directory
  cd Assignment-5

3.Install dependencies from pyproject.toml
  uv sync


4.Fine-tune the GPT-2 model on SQuAD
  uv run python src/finetune_gpt2.py

5.Run the FastAPI server
  uv run uvicorn api.main:app --reload --port 8000

6.Open interactive API docs
👉 http://127.0.0.1:8000/docs

Endpoints
GET → /health

Health check and model-loaded status.

POST → /generate

Generate text using the fine-tuned GPT-2 model.
Request example:

{
  "prompt": "Why is the sky blue?",
  "max_new_tokens": 80
}

Returns the full generated answer.

OR 


Docker Deployment
Build the image
docker build -t assignment5 .

Run the container
docker run -p 8000:8000 assignment5

Open API docs

👉 http://127.0.0.1:8000/docs