# Real-Time Cricket Highlight Generator

Modular, event-driven Python system to generate cricket highlights from live or recorded video streams.

## Features

- Ingestion of frames (1 FPS) and audio chunks (2-3 sec)
- Scoreboard OCR-based event detection (`FOUR`, `SIX`, `WICKET`)
- Whisper-based commentary transcription + keyword event detection
- Audio energy spike detection (crowd cheering proxy)
- Event fusion engine (confidence logic + override rules)
- Highlight clip generation with FFmpeg (`-10s` to `+10s` around event)
- Caption generation from templates
- Storage in SQLite (schema ready for Postgres migration)
- FastAPI endpoints for events/highlights/video access

## Project Structure

```
project/
├── ingestion/
├── scoreboard/
├── audio_commentary/
├── audio_signal/
├── fusion/
├── highlight/
├── storage/
├── api/
├── utils/
└── main.py
```

## Quick Start

1. Create virtualenv and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Put a sample cricket video at:

```bash
assets/input/sample.mp4
```

3. (Optional) If scoreboard OCR is needed, configure scoreboard crop via env vars:

- `SCOREBOARD_X`
- `SCOREBOARD_Y`
- `SCOREBOARD_W`
- `SCOREBOARD_H`

4. Run pipeline:

```bash
python main.py --input assets/input/sample.mp4
```

5. Run API:

```bash
uvicorn api.app:app --reload
```

## API Endpoints

- `GET /events`
- `GET /highlights`
- `GET /video/{id}`

## Notes

- If Whisper/OpenCV/Tesseract/librosa are unavailable, modules degrade gracefully with warnings.
- Timestamps are always propagated as seconds from the source video timeline.
- Scoreboard events are treated as highest confidence in fusion logic.
# sports-highlights-generator
