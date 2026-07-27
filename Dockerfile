FROM python:3.11-slim

WORKDIR /app

# Dependencias del sistema para OpenCV / PIL
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Instalar dependencias Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar aplicacion
COPY main.py .

# Carpeta de modelos (los .pt se descargan en runtime desde Drive)
RUN mkdir -p models

EXPOSE 10000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "10000"]
