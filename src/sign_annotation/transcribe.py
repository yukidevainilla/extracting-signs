"""Optional standalone WhisperX adapter; run in a speech-specific environment."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import wave


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--language', default='fr')
    p.add_argument('--model', default='large-v2')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--ffmpeg', default='ffmpeg')
    p.add_argument('--cache-dir', default=None)
    args = p.parse_args()
    target = Path(args.out)
    if target.exists():
        p.error('Output already exists; choose a new path')
    target.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import whisperx
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        wav = Path(tmp) / 'audio.wav'
        subprocess.run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', args.video,
                        '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(wav)], check=True, timeout=7200)
        with wave.open(str(wav)) as reader:
            audio = np.frombuffer(reader.readframes(reader.getnframes()), dtype='<i2').astype(np.float32) / 32768.0
        model = whisperx.load_model(args.model, args.device, language=args.language,
                                    compute_type='float16' if args.device == 'cuda' else 'int8',
                                    vad_method='silero', download_root=args.cache_dir)
        result = model.transcribe(audio, batch_size=args.batch_size)
        del model
        import torch
        if args.device == 'cuda':
            torch.cuda.empty_cache()
        aligner, metadata = whisperx.load_align_model(language_code=args.language, device=args.device, model_dir=args.cache_dir)
        aligned = whisperx.align(result['segments'], aligner, metadata, audio, args.device, return_char_alignments=False)
        aligned['language'] = args.language
        aligned['timeline_note'] = 'Audio-aligned transcription; NOT word-to-sign or interpreter-delay alignment. Review before annotation.'
        target.write_text(json.dumps(aligned, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Saved {target}; review its timing against the signer before using it')


if __name__ == '__main__':
    main()
