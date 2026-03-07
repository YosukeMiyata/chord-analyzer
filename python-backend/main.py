import sys
import logging
import argparse
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from analysis.chord_detector import ChordDetector
from analysis.ml_chord_detector import MLChordDetector
from analysis.btc_chord_detector import BTCChordDetector
from analysis.tempo_detector import TempoDetector
from analysis.key_detector import KeyDetector
from analysis.vocal_separator import VocalSeparator
from analysis.lyrics_engine import LyricsEngine
from analysis.chord_evaluator import evaluate_chords
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Chord Analyzer Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

basic_detector = ChordDetector()
ml_detector = MLChordDetector()
btc_detector = BTCChordDetector()
tempo_detector = TempoDetector()
key_detector = KeyDetector()
vocal_separator = VocalSeparator()
lyrics_engine = LyricsEngine()


class AnalyzeRequest(BaseModel):
    file_path: str
    mode: str = "standard"  # "fast" | "standard" | "accurate"
    remove_vocals: bool = False
    a4_freq: float | None = None  # A4 tuning frequency in Hz (default: auto-detect, e.g. 432)
    ground_truth: list[str] | None = None  # 正解のコード進行（時系列順）。指定時は検出結果を補正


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
        logger.info("Analyzing: %s (mode=%s, remove_vocals=%s)",
                     request.file_path, request.mode, request.remove_vocals)

        if request.remove_vocals and vocal_separator.available:
            try:
                logger.info("Separating vocals...")
                analysis_path = vocal_separator.get_accompaniment(request.file_path)
                logger.info("Vocal separation complete: %s", analysis_path)
            except Exception as e:
                logger.error("Vocal separation failed: %s", e, exc_info=True)
                analysis_path = request.file_path

        if request.mode == "fast":
            chords = basic_detector.detect(analysis_path)
            duration = basic_detector.get_duration(request.file_path)
        elif btc_detector.available:
            logger.info("Using BTC model for chord detection")
            chords = btc_detector.detect(
                analysis_path,
                a4_freq=request.a4_freq,
                ground_truth=request.ground_truth,
                use_enhanced=True,
            )
            duration = btc_detector.get_duration(request.file_path)
        else:
            logger.info("BTC unavailable, falling back to template matching")
            chords = ml_detector.detect(analysis_path, a4_freq=request.a4_freq)
            duration = ml_detector.get_duration(request.file_path)

        tempo = tempo_detector.detect(request.file_path)
        key_info = key_detector.detect(request.file_path)

        logger.info("Analysis complete: %d chords, tempo=%.1f, key=%s %s",
                     len(chords), tempo, key_info["key"], key_info["mode"])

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
        logger.error("Analysis failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


class EvaluateRequest(BaseModel):
    file_path: str
    ground_truth: list[str]
    mode: str = "standard"
    remove_vocals: bool = False
    a4_freq: float | None = None
    use_enhanced: bool = True  # True=改善後パイプライン、False=従来


@app.post("/evaluate")
def evaluate(request: EvaluateRequest):
    """正解コード列と推定結果を比較し、精度メトリクスを返す。"""
    try:
        analysis_path = request.file_path
        logger.info("Evaluating: %s (enhanced=%s)", request.file_path, request.use_enhanced)

        if request.remove_vocals and vocal_separator.available:
            try:
                analysis_path = vocal_separator.get_accompaniment(request.file_path)
            except Exception:
                analysis_path = request.file_path

        if request.mode == "fast":
            chords = basic_detector.detect(analysis_path)
            duration = basic_detector.get_duration(request.file_path)
        elif btc_detector.available:
            chords = btc_detector.detect(
                analysis_path,
                a4_freq=request.a4_freq,
                use_enhanced=request.use_enhanced,
            )
            duration = btc_detector.get_duration(request.file_path)
        else:
            chords = ml_detector.detect(analysis_path, a4_freq=request.a4_freq)
            duration = ml_detector.get_duration(request.file_path)

        metrics = evaluate_chords(chords, request.ground_truth, duration)

        return {
            "metrics": metrics,
            "detected_chords": [
                {"start": c["start"], "end": c["end"], "chord": c["chord"]}
                for c in chords
            ],
            "ground_truth": request.ground_truth,
            "use_enhanced": request.use_enhanced,
        }
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Audio file not found")
    except Exception as e:
        logger.error("Evaluation failed: %s", e, exc_info=True)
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
        logger.error("Lyrics transcription failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/capabilities")
def capabilities():
    return {
        "vocal_separation": vocal_separator.available,
        "ml_chord_detection": True,
        "btc_model": btc_detector.available,
        "lyrics_transcription": lyrics_engine.available,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18234)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port)
