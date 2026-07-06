
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y python3.11 python3.11-venv python3-pip git build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/twinforge
COPY requirements.txt requirements.txt
RUN python3.11 -m pip install --no-cache-dir --upgrade pip && python3.11 -m pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python3.11 -m pip install -e .
