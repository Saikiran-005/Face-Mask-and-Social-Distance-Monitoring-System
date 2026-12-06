"""CSV event log (replaces the in-memory React state + MOCK_DATA of the original app)."""
import random
import uuid
from datetime import datetime, timedelta

import cv2
import pandas as pd

from config import FRAMES_DIR, LOG_FILE

COLUMNS = ["id", "timestamp", "location", "imagePath", "personCount", "maskCompliantCount",
           "avgDistanceMeters", "minDistanceMeters", "complianceStatus", "description", "model"]


def load_events() -> pd.DataFrame:
    if not LOG_FILE.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(LOG_FILE)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def _append(rows):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(
        LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)


def add_event(result, location, model, frame=None):
    """Persist one Result (and its annotated frame, if given)."""
    eid = f"evt-{uuid.uuid4().hex[:8]}"
    path = ""
    if frame is not None:
        FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        path = str(FRAMES_DIR / f"{eid}.jpg")
        cv2.imwrite(path, frame)
    row = dict(id=eid, timestamp=datetime.now().isoformat(timespec="seconds"), location=location,
               imagePath=path, personCount=result.personCount,
               maskCompliantCount=result.maskCompliantCount,
               avgDistanceMeters=result.avgDistanceMeters, minDistanceMeters=result.minDistanceMeters,
               complianceStatus=result.complianceStatus, description=result.analysisSummary, model=model)
    _append([row])
    return row


def clear_events():
    if LOG_FILE.exists():
        LOG_FILE.unlink()


def seed_demo(n=20):
    """Random placeholder rows (marked model='demo') so the dashboard has something to show."""
    rows = []
    for i in range(n):
        ok = random.random() > 0.4
        count = random.randint(2, 10)
        masks = count if ok else random.randint(0, count - 1)
        dist = random.uniform(2.1, 3.5) if ok else random.uniform(0.4, 1.6)
        status = "Compliant" if ok else ("Critical" if dist < 1.0 and masks == 0 else "Non-Compliant")
        rows.append(dict(id=f"demo-{1000 + i}",
                         timestamp=(datetime.now() - timedelta(hours=i)).isoformat(timespec="seconds"),
                         location=random.choice(["Main Entrance", "Cafeteria", "Lobby B"]), imagePath="",
                         personCount=count, maskCompliantCount=masks, avgDistanceMeters=round(dist, 2),
                         minDistanceMeters=round(dist * 0.8, 2), complianceStatus=status,
                         description=f"Demo log entry #{i + 1}", model="demo"))
    _append(rows)
