FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-dev \
    git curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --upgrade pip setuptools wheel && \
    pip3 install --no-cache-dir torch==2.5.1 && \
    pip3 install --no-cache-dir -r requirements.txt

COPY run_student.py .

# Llama 3.2 11B Vision is ~22GB in fp16; model + 4-bit LoRA will be downloaded at runtime
# (not baked into image) because HF_TOKEN is required and pulling via SDK uses auth.
ENV HF_HUB_CACHE=/app/hf_cache
ENV TRANSFORMERS_OFFLINE=0
ENV PYTHONUNBUFFERED=1

CMD ["python3", "run_student.py"]
