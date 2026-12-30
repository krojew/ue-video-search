FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

# yt-dlp needs a JavaScript runtime to solve YouTube's player challenges.
# Without one it falls back to a degraded extraction path that warns
# ("No supported JavaScript runtime could be found") and silently drops
# formats. Deno is the only runtime yt-dlp enables by default, so dropping the
# static binary on PATH is enough — no --js-runtimes flag required.
COPY --from=denoland/deno:bin-2.9.9 /deno /usr/local/bin/deno

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --break-system-packages --no-cache-dir -r requirements.txt

COPY main.py .
COPY src/ src/
COPY static/ static/

VOLUME /app/data

EXPOSE 8000

ENTRYPOINT ["python", "main.py"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
