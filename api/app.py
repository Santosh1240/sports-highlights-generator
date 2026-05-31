from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from storage.repository import StorageRepository

app = FastAPI(title="Cricket Highlight Generator API")
repo = StorageRepository()


@app.get("/events")
def get_events():
    return repo.list_highlights()


@app.get("/highlights")
def get_highlights():
    return repo.list_highlights()


@app.get("/video/{event_id}")
def get_video(event_id: int):
    row = repo.get_highlight(event_id)
    if not row:
        raise HTTPException(status_code=404, detail="Event not found")
    return FileResponse(row["video_path"], media_type="video/mp4", filename=f"highlight_{event_id}.mp4")
