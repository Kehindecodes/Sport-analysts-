# Stage 1: Build Frontend
FROM node:18-alpine as frontend-build
WORKDIR /app/web
COPY web/package*.json ./
RUN npm install
COPY web/ .
RUN npm run build

# Stage 2: Backend & Final Image
FROM python:3.9-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy Backend Code
COPY src/ src/
# Data and models are in src/ directory - inference.py expects them there
# (base_dir = os.path.dirname(os.path.dirname(__file__)) resolves to /app/src)
# Note: src already contains models/ and data/ subdirectories from the COPY above

# Copy Frontend Build from Stage 1
COPY --from=frontend-build /app/web/dist /app/static

# Expose port
EXPOSE 8000

# Environment variables
ENV PYTHONPATH=/app

# Run application
CMD sh -c "uvicorn src.app.api:app --host 0.0.0.0 --port ${PORT:-8000}"
