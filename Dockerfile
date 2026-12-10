# Use a lightweight base image with Python 3.9
FROM python:3.9-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies for OpenCV, MediaPipe, and PyTTSx3 (espeak)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgtk-3-dev \
    libasound2-dev \
    espeak \
    portaudio19-dev \
    python3-pyaudio \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements and install python packages
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . /app/

# Expose Streamlit dashboard port
EXPOSE 8501

# Default environment configurations
ENV DISPLAY=:0

# Command to run the Streamlit dashboard by default
# For headless execution, run: docker run -p 8501:8501 edgeguard python main.py
CMD ["streamlit", "run", "dashboard/live_dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]
