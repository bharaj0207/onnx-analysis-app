FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

# Avoid tzdata interactive prompts
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies & Python 3.10
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-dev \
    git \
    wget \
    curl \
    liblapacke \
    liblapacke-dev \
    libjpeg8-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set python3 as default
RUN ln -sf /usr/bin/python3.10 /usr/bin/python3 && \
    ln -sf /usr/bin/python3.10 /usr/bin/python

WORKDIR /app

# Install heavy GPU packages. Using torch index in case aimet needs it.
RUN pip3 install --no-cache-dir --upgrade pip setuptools wheel && \
    pip3 install --no-cache-dir "numpy<2" "cupy-cuda12x==13.0.0" onnxruntime-gpu aimet-onnx torch torchvision --extra-index-url https://download.pytorch.org/whl/cu124

# Copy app requirements and install them, filtering out CPU onnxruntime
COPY requirements.txt .
RUN grep -v 'onnxruntime==' requirements.txt > req_filtered.txt && pip3 install --no-cache-dir -r req_filtered.txt

# Copy the rest of the application code
COPY . /app/

# Expose default Streamlit port
EXPOSE 8501

CMD ["streamlit", "run", "Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
