import numpy as np
import openai

MODEL = "text-embedding-3-small"
BATCH_SIZE = 100


def embed_comments(comments: list[dict]) -> np.ndarray:
    """Generate embeddings for a list of comment dicts using OpenAI API.

    Sends comments in batches of BATCH_SIZE. Returns numpy array of shape (n, dim).
    Requires OPENAI_API_KEY environment variable to be set.
    """
    client = openai.OpenAI()
    texts = [c["comment"] for c in comments]
    all_embeddings = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = client.embeddings.create(model=MODEL, input=batch)
        all_embeddings.extend([item.embedding for item in response.data])

    return np.array(all_embeddings)
