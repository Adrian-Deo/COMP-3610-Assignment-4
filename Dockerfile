# 1. Start from a lightweight Python base image
FROM python:3.11-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy dependency file first (for layer caching)
COPY requirements.txt .

# 4. Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy application code and model artifacts
COPY app.py .
COPY model_artifacts.pkl .

# 6. Copy required data file used during preprocessing
COPY data/raw/taxi_zone_lookup.csv ./data/raw/taxi_zone_lookup.csv

# 7. Tell Docker which port the app listens on
EXPOSE 8000

# 8. Start the FastAPI server with uvicorn
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
