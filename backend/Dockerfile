# Use Python 3.12 as the base image
FROM python:3.12-slim

# Set the working directory inside Docker
WORKDIR /app

# Copy backend requirements into Docker
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend application code into Docker
COPY . ./backend

# Document the FastAPI application port
EXPOSE 8000

# Start the FastAPI application
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]