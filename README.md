# Chord Analyzer

ローカル完結型の楽曲コード進行解析デスクトップアプリケーション。

## 機能

- 音声ファイルからコード進行を自動推定 (7th / 9th / 分数コード対応)
- テンポ・キー自動検出
- タイムライン表示 + 再生位置連動
- ディグリーネーム表示
- コードごとの推奨スケール表示 (ピアノ鍵盤可視化)
- ボーカル除去による精度向上 (demucs)
- 歌詞自動書き起こし + コード同期表示 (faster-whisper)

## 技術スタック

- **Frontend**: Tauri v2 + React 19 + TypeScript + Tailwind CSS
- **Backend**: Python 3.11+ + FastAPI + librosa + ONNX Runtime
- **音源分離**: demucs-infer
- **歌詞**: faster-whisper (CTranslate2)

## セットアップ

### 前提条件

- Node.js 18+
- Rust (rustup)
- Python 3.11+

### インストール

```bash
# フロントエンド依存
npm install

# Python 仮想環境 + 依存
cd python-backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd ..
```

### 開発

```bash
# ターミナル 1: Python バックエンド
cd python-backend && source .venv/bin/activate && python main.py

# ターミナル 2: Tauri アプリ
npm run tauri dev
```

### 本番ビルド

```bash
# Python バイナリ生成
npm run backend:build

# Tauri アプリビルド
npm run tauri build
```

## 対応フォーマット

wav, mp3, flac, ogg, m4a, aac

## ライセンス

MIT
