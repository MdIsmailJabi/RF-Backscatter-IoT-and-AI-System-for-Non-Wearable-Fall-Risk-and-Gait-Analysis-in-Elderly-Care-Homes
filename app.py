import asyncio
import datetime as dt
import random
import sqlite3
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from ml import features, train
from sim import EVENTS, SimulatedCsiSource, strip


class Engine:
    def __init__(self, model, db=":memory:"):
        self.model, self.streak, self.last = model, {}, {}
        self.latest = {}
        self.signal = defaultdict(lambda: deque(maxlen=180))
        self.demo_running = True
        self.auto_mode = True
        self.current_event = "walk"
        self.event_started_at = dt.datetime.now()
        self.db = sqlite3.connect(db, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """create table if not exists predictions(id text, resident text, ts text, label text, confidence real);
            create table if not exists alerts(alert_id text, resident_id text, severity text, type text, prediction_id text, created_at text, status text, acknowledged_by text);"""
        )

    def handle(self, rid, ts, label, conf, scenario_event=None):
        pid = str(uuid.uuid4())
        self.db.execute(
            "insert into predictions values(?,?,?,?,?)",
            (pid, rid, ts.isoformat(), label, conf),
        )
        self.streak[rid] = self.streak.get(rid, 0) + 1 if label == "fall_risk_gait" else 0
        model_detected_fall = label == "fall" and conf >= 0.7
        scenario_fall = scenario_event == "simulated_fall"
        severity = (
            "CRITICAL"
            if model_detected_fall or scenario_fall
            else "WARNING"
            if self.streak[rid] >= 3
            else None
        )
        key = (rid, severity)
        alert = None
        if severity and (
            key not in self.last or (ts - self.last[key]).total_seconds() >= 30
        ):
            self.last[key] = ts
            alert = {
                "alert_id": str(uuid.uuid4()),
                "resident_id": rid,
                "severity": severity,
                "type": (
                    "fall_detected"
                    if model_detected_fall
                    else "simulated_fall"
                    if scenario_fall
                    else "gait_risk"
                ),
                "prediction_id": pid,
                "created_at": ts.isoformat(),
            }
            self.db.execute(
                "insert into alerts values(?,?,?,?,?,?,'open',null)",
                (
                    alert["alert_id"],
                    rid,
                    severity,
                    alert["type"],
                    pid,
                    ts.isoformat(),
                ),
            )
        self.db.commit()
        return alert

    def run(self, rid, event, seed, ts):
        frames = strip(SimulatedCsiSource().frames(event, seed, resident=rid))
        probabilities = self.model.predict_proba([features(frames)])[0]
        index = probabilities.argmax()
        label, confidence = str(self.model.classes_[index]), float(probabilities[index])
        values = np.asarray([frame["amplitude"] for frame in frames], dtype=float).mean(axis=1)
        spread = float(values.std()) or 1.0
        self.signal[rid].extend(
            np.clip(50 + ((values[::3] - values.mean()) / spread) * 18, 3, 97).round(2).tolist()
        )
        alert = self.handle(rid, ts, label, confidence, event)
        self.latest[rid] = {
            "label": label,
            "confidence": confidence,
            "event": event,
            "timestamp": ts.isoformat(),
            "scenario_started_at": self.event_started_at.isoformat(),
            "alert": alert,
        }
        return self.latest[rid]

    def set_scenario(self, event, automatic=False):
        self.current_event = event
        self.event_started_at = dt.datetime.now()
        if not automatic:
            self.auto_mode = False

    def query(self, sql, *args):
        return [dict(row) for row in self.db.execute(sql, args)]

    def trend(self, rid):
        return self.query(
            """select substr(ts,1,10) day, sum(label='fall') falls,
            round(1.0*sum(label='normal_gait')/max(1,sum(label like '%gait')),2) gait_stability
            from predictions where resident=? group by day order by day""",
            rid,
        )


RESIDENT_ID = "R003"
DEMO_SEQUENCE = ("walk", "shuffle_walk", "unsteady_walk", "simulated_fall", "sit", "sleep_still")
RESIDENTS = {
    "R001": ["walk"] * 9 + ["sit"],
    "R002": ["shuffle_walk"] * 5 + ["walk"] * 4 + ["sit"],
    "R003": ["unsteady_walk"] * 6 + ["sleep_still"] * 3 + ["simulated_fall"],
}


async def run_demo(engine):
    event_index = 1
    while True:
        if not engine.demo_running:
            await asyncio.sleep(0.5)
            continue
        now = dt.datetime.now()
        if engine.auto_mode and (now - engine.event_started_at).total_seconds() >= 12:
            event = DEMO_SEQUENCE[event_index % len(DEMO_SEQUENCE)]
            engine.set_scenario(event, automatic=True)
            event_index += 1
        engine.run(RESIDENT_ID, engine.current_event, random.randrange(10**6), now)
        await asyncio.sleep(4)


def create_app():
    engine = Engine(train())

    @asynccontextmanager
    async def lifespan(app):
        demo_task = asyncio.create_task(run_demo(engine))
        try:
            yield
        finally:
            demo_task.cancel()
            with suppress(asyncio.CancelledError):
                await demo_task

    app = FastAPI(lifespan=lifespan)
    dashboard = Path(__file__).with_name("dashboard.html")
    home = Path(__file__).with_name("home.html")
    login = Path(__file__).with_name("login.html")
    three_package = Path(__file__).with_name("node_modules") / "three"
    if not (three_package / "build" / "three.module.js").is_file():
        raise RuntimeError("Three.js is missing. Run `npm install` in the project directory.")
    app.mount("/vendor", StaticFiles(directory=str(three_package)), name="vendor")
    app.get("/", response_class=HTMLResponse)(lambda: home.read_text(encoding="utf-8"))
    app.get("/login", response_class=HTMLResponse)(lambda: login.read_text(encoding="utf-8"))
    app.get("/dashboard", response_class=HTMLResponse)(
        lambda: dashboard.read_text(encoding="utf-8")
    )
    app.get("/residents")(lambda: list(RESIDENTS))
    app.get("/residents/{rid}/mobility-trend")(lambda rid: engine.trend(rid))
    app.get("/alerts")(
        lambda status="open": engine.query(
            "select * from alerts where status=? order by created_at desc", status
        )
    )

    @app.get("/api/live")
    def live(rid: str = RESIDENT_ID):
        if rid not in RESIDENTS:
            raise HTTPException(404, "Unknown resident")
        return {
            "running": engine.demo_running,
            "auto_mode": engine.auto_mode,
            "resident_id": rid,
            "scenario": engine.current_event,
            "scenario_started_at": engine.event_started_at.isoformat(),
            "status": engine.latest.get(rid),
            "signal": list(engine.signal[rid]),
            "mobility": engine.trend(rid),
            "alerts": engine.query(
                "select * from alerts where resident_id=? order by created_at desc limit 8",
                rid,
            ),
            "prediction_count": engine.db.execute(
                "select count(*) from predictions where resident=?", (rid,)
            ).fetchone()[0],
        }

    @app.post("/api/simulation/{action}")
    def set_simulation(action: str):
        if action == "start":
            engine.demo_running = True
        elif action == "pause":
            engine.demo_running = False
        elif action == "auto":
            engine.demo_running = True
            engine.auto_mode = True
            engine.event_started_at = dt.datetime.now()
        elif action == "manual":
            engine.auto_mode = False
        else:
            raise HTTPException(404, "Action must be start, pause, auto, or manual")
        return {
            "running": engine.demo_running,
            "auto_mode": engine.auto_mode,
            "scenario": engine.current_event,
        }

    @app.post("/alerts/{aid}/ack")
    def acknowledge(aid: str):
        cursor = engine.db.execute(
            "update alerts set status='ack', acknowledged_by='caregiver' where alert_id=?",
            (aid,),
        )
        engine.db.commit()
        if cursor.rowcount == 0:
            raise HTTPException(404, "Alert not found")
        return {"ok": True}

    @app.post("/inject/{rid}/{event}")
    def inject(rid: str, event: str):
        if rid not in RESIDENTS or event not in EVENTS:
            raise HTTPException(404, "Unknown resident or event")
        engine.set_scenario(event)
        return engine.run(rid, event, random.randrange(10**6), dt.datetime.now())

    @app.post("/api/scenario/{event}")
    def set_scenario(event: str):
        if event not in EVENTS:
            raise HTTPException(404, "Unknown activity")
        engine.set_scenario(event)
        return engine.run(RESIDENT_ID, event, random.randrange(10**6), dt.datetime.now())

    return app
