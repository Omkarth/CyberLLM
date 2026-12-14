FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /app

# CPU-only torch wheel keeps the image ~5 GB smaller than the default
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user model/ model/
COPY --chown=user configs/ configs/
COPY --chown=user app.py *.json ./

USER user
ENV HF_HOME=/tmp/hf

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
