"""Meetings → speakers gallery and transcripts, through the real pawn-diarize.

    demo/run.py python demo/seed_sessions.py enroll
    demo/run.py python demo/seed_sessions.py transcribe [--force]
    demo/run.py python demo/seed_sessions.py correct
    demo/run.py python demo/seed_sessions.py check

Done work is skipped, so all can be repeated; --force transcribes again.
Meeting ids after the command limit the run.
"""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timezone
from difflib import SequenceMatcher
from typing import Any

import soundfile as sf
from common import RUNTIME, at, cfg, ensure_buckets, s3_client, story
from make_audio import RATE, speak, trim, wanted
from sqlalchemy import create_engine, text

PARALLEL = 3  # the speech server is shared with the live system
HELLO = (
    "Hello, this is a short voice sample for the speakers gallery. I am reading a few plain "
    "sentences at my normal pace, so that my voice can be recognised in the next meeting."
)


def engine() -> Any:
    return create_engine(cfg().db_dsn)


def run(*argv: str) -> tuple[int, str]:
    out = subprocess.run(argv, capture_output=True, text=True, cwd=RUNTIME)
    return out.returncode, (out.stdout + out.stderr)


def enroll() -> int:
    clips = RUNTIME / "audio/voices"
    clips.mkdir(parents=True, exist_ok=True)
    with engine().connect() as db:
        done = set(db.execute(text("select speaker_id from speaker_enrollments")).scalars())
    failed = 0
    for person in story("cast")["people"]:
        if not person["enroll"] or person["id"] in done:
            continue
        clip = clips / f"{person['id']}.wav"
        sf.write(clip, trim(speak(HELLO, person["voice"])), RATE)
        code, out = run("pawn-diarize", "speakers", "enroll", "-s", person["short"], "--audio", str(clip), "-d", "cpu")
        print(person["short"], "ok" if code == 0 else out[-600:], flush=True)
        failed += bool(code)
    return failed


def transcribe_one(meeting: dict[str, Any]) -> str:
    sid = meeting["id"]
    force = "--force" in sys.argv
    with engine().connect() as db:
        if not force and db.execute(text("select 1 from transcription_segments where session_id=:s limit 1"), {"s": sid}).first():
            return f"{sid}: kept"
    key = f"sessions/{sid}.wav"
    s3_client().upload_file(str(RUNTIME / "audio" / f"{sid}.wav"), "demo-audio", key)
    argv = ["pawn-diarize", "transcribe-diarize", f"s3://demo-audio/{key}", "--session", sid, "--device", "cpu"]
    code, out = run(*argv, *(["--overwrite"] if force else []))
    if code:
        return f"{sid}: FAILED\n{out[-1200:]}"
    # The recording date is the first segment's created_at.
    when = at(meeting["day"], meeting["time"])
    with engine().begin() as db:
        db.execute(
            text("update transcription_segments set created_at=:t where session_id=:s"),
            {"t": when.astimezone(timezone.utc).replace(tzinfo=None), "s": sid},
        )
    line = next((x.strip() for x in out.splitlines() if x.startswith("All speakers")), "")
    return f"{sid}: {line}"


def transcribe() -> int:
    ensure_buckets()
    with ThreadPoolExecutor(PARALLEL) as pool:
        results = list(pool.map(transcribe_one, wanted()))
    print("\n".join(results))
    return sum("FAILED" in r for r in results)


# The diarizer merges people in these recordings of synthetic voices, so their
# transcripts are corrected from the script. Meeting screenshots on the site must
# not use them: power-budget, launch-planning, kestrel-call and halden-pilot are raw output.
CORRECTED = ("sprig2-kickoff", "hiring-firmware", "enclosure-decision", "team-sync")


def correct() -> int:
    """Put the script's words and speakers back into the CORRECTED sessions."""
    names = {p["id"]: p["short"] for p in story("cast")["people"]}
    for m in story("meetings"):
        sid = m["id"]
        if sid not in CORRECTED:
            continue
        audio = f"s3://demo-audio/sessions/{sid}.wav"
        info = sf.info(str(RUNTIME / "audio" / f"{sid}.wav"))
        words = [len(line.split()) + 2 for _, line in m["turns"]]  # +2: the pause between turns
        step, clock = (info.duration - 0.6) / sum(words), 0.6
        when = at(m["day"], m["time"]).astimezone(timezone.utc).replace(tzinfo=None)
        with engine().begin() as db:
            for table in ("transcription_segments", "session_speaker_map"):
                db.execute(text(f"delete from {table} where session_id=:s"), {"s": sid})
            for i, ((who, line), n) in enumerate(zip(m["turns"], words)):
                db.execute(
                    text(
                        "insert into transcription_segments (id, session_id, audio_file, original_speaker_label,"
                        " start_time, end_time, text, segment_index, created_at)"
                        " values (:id, :s, :a, :w, :b, :e, :t, :i, :c)"
                    ),
                    {"id": f"{sid}_{i}", "s": sid, "a": audio, "w": names[who], "b": clock,
                     "e": clock + (n - 2) * step, "t": line, "i": i, "c": when},
                )
                clock += n * step
            for i, who in enumerate(dict.fromkeys(w for w, _ in m["turns"])):
                db.execute(
                    text(
                        "insert into session_speaker_map (session_id, local_label, speaker_id, display_name,"
                        " match_method, updated_at) select :s, :l, id, :n, 'manual', :u from speakers where id=:w"
                    ),
                    {"s": sid, "l": f"SPEAKER_{i:02d}", "n": names[who], "w": who, "u": when},
                )
        print(f"{sid}: {len(m['turns'])} turns from the script")
    return 0


def check() -> int:
    """Compare each transcript with its script: words kept, and who said them."""
    names = {p["id"]: p["short"] for p in story("cast")["people"]}

    def plain(value: str) -> list[str]:
        return ["".join(c for c in w.lower() if c.isalnum()) for w in value.split()]

    for meeting in wanted():
        said = [(w, names[who]) for who, line in meeting["turns"] for w in plain(line)]
        with engine().connect() as db:
            rows = db.execute(
                text(
                    "select original_speaker_label, text from transcription_segments "
                    "where session_id=:s order by start_time"
                ),
                {"s": meeting["id"]},
            ).all()
        heard = [(w, who) for who, line in rows for w in plain(line or "")]
        blocks = SequenceMatcher(None, [w for w, _ in said], [w for w, _ in heard], False).get_matching_blocks()
        pairs = [(said[b.a + i][1], heard[b.b + i][1]) for b in blocks for i in range(b.size)]
        right = sum(a == b for a, b in pairs)
        wrong = sorted({f"{a}->{b}" for a, b in pairs if a != b})
        print(f"{meeting['id']:20} words {len(pairs)}/{len(said)}  speaker right {right}/{len(pairs)}  {wrong}")
    return 0


if __name__ == "__main__":
    raise SystemExit({"enroll": enroll, "transcribe": transcribe, "correct": correct, "check": check}[sys.argv[1]]())
