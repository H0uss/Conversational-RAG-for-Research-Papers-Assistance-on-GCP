# serving/Dockerfile
FROM --platform=linux/amd64 python:3.13-slim
WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all source code
COPY chunker/    ./chunker/
COPY embedder/   ./embedder/
COPY vector_search/ ./vector_search/
COPY rag/        ./rag/
COPY serving/    ./serving/

# Bake FAISS index into the image, # Change this to stored faiss in gcp for better MLOps pipeline
COPY vector_search/faiss.index        ./vector_search/faiss.index
COPY vector_search/faiss_metadata.pkl ./vector_search/faiss_metadata.pkl

# Cloud Run requires port 8080
EXPOSE 8080
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8080"]