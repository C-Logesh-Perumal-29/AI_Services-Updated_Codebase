# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    gcc \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file
COPY requirements.txt .

# Remove Windows-specific packages that will fail to install on Linux
# Then install the remaining requirements
RUN sed -i '/pywin32/d' requirements.txt && \
    sed -i '/docx2pdf/d' requirements.txt && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Create necessary directories
RUN mkdir -p app/data/Workspaces/uploads \
    app/data/Workspaces/inputJsonFiles \
    app/data/Workspaces/failureCases \
    logs

# Expose the port the app runs on
# This will be overridden by the FASTAPI_PORT env var at runtime
EXPOSE 8000

# Command to run the application
CMD ["python", "main.py"]
