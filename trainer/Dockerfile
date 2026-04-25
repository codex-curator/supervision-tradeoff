FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-dev \
    git curl build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --upgrade pip setuptools wheel && \
    pip3 install --no-cache-dir torch==2.5.1 && \
    pip3 install --no-cache-dir -r requirements.txt

COPY train_gen1.py train_gen1_continue.py train_gen1_orpo.py ./

ENV HF_HUB_CACHE=/app/hf_cache
ENV TRANSFORMERS_OFFLINE=0
ENV PYTHONUNBUFFERED=1
# Override to run Gen-1-continue: ENTRY_SCRIPT=train_gen1_continue.py
ENV ENTRY_SCRIPT=train_gen1.py

CMD ["sh", "-c", "exec python3 $ENTRY_SCRIPT"]
