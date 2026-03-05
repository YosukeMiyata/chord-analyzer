import sys
import argparse
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from analysis.chord_detector import ChordDetector
from analysis.ml_chord_detector import MLChordDetector
from analysis.tempo_detector import TempoDetector
from analysis.key_detector import KeyDetector
from analysis.vocal_separator import VocalSeparator
from analysis.lyrics_engine import LyricsEngine

app = FastAPI(title="Chord Analyzer Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

basic_detector = ChordDetector()
ml_detector = MLChordDetector()
tempo_detector = TempoDetector()
key_detector = KeyDetector()
vocal_separator = VocalSeparator()
lyrics_engine = LyricsEngine()


class AnalyzeRequest(BaseModel):
    file_path: str
    mode: str = "standard"  # "fast" | "standard" | "accurate"
    remove_vocals: bool = False


class ChordSegment(BaseModel):
    start: float
    end: float
    chord: str


class AnalysisResult(BaseModel):
    chords: list[ChordSegment]
    tempo: float
    key: str
    mode: str
    duration: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalysisResult)
def analyze(request: AnalyzeRequest):
    try:
        analysis_path = request.file_path

        if request.remove_vocals and vocal_separator.available:
            try:
                analysis_path = vocal_separator.get_accompaniment(request.file_path)
            except Exception:
                analysis_path = request.file_path

        if request.mode == "fast":
            chords = basic_detector.detect(analysis_path)
            duration = basic_detector.get_duration(request.file_path)
        else:
            chords = ml_detector.detect(analysis_path)
            duration = ml_detector.get_duration(request.file_path)

        tempo = tempo_detector.detect(request.file_path)
        key_info = key_detector.detect(request.file_path)

        return AnalysisResult(
            chords=[
                ChordSegment(start=c["start"], end=c["end"], chord=c["chord"])
                for c in chords
            ],
            tempo=tempo,
            key=key_info["key"],
            mode=key_info["mode"],
            duration=duration,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Audio file not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class LyricsRequest(BaseModel):
    file_path: str
    language: str | None = None


class LyricsWordItem(BaseModel):
    start: float
    end: float
    word: str


class LyricsSegmentItem(BaseModel):
    start: float
    end: float
    text: str


class LyricsResult(BaseModel):
    language: str
    language_probability: float
    segments: list[LyricsSegmentItem]
    words: list[LyricsWordItem]


@app.post("/lyrics", response_model=LyricsResult)
def transcribe_lyrics(request: LyricsRequest):
    try:
        result = lyrics_engine.transcribe(request.file_path, request.language)
        return LyricsResult(**result)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Audio file not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/capabilities")
def capabilities():
    return {
        "vocal_separation": vocal_separator.available,
        "ml_chord_detection": ml_detector.session is not None,
        "lyrics_transcription": lyrics_engine.available,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18234)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port)
