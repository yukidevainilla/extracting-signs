"""Video/subtitle stages with explicit timing, model assets and resumable outputs."""
import hashlib
import html
import importlib.metadata
import importlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unicodedata
import xml.etree.ElementTree as ET

import numpy as np
import torch
from torch.nn import functional as F
from .artifacts import file_sha256, write_json

TOKEN_RE = re.compile(r"[^\W_]+(?:[’'][^\W_]+)*(?:-[^\W_]+)*")
TIMING_RE = re.compile(r"^\s*(?P<a>(?:\d+:)?\d{2}:\d{2}[.,]\d{3})\s*-->\s*(?P<b>(?:\d+:)?\d{2}:\d{2}[.,]\d{3})(?:\s.*)?$")


def timestamp(value):
    parts = value.replace(',', '.').split(':')
    if len(parts) not in (2, 3) or any(not 0 <= float(x) < 60 for x in parts[-2:]):
        raise ValueError(f'Invalid subtitle timestamp: {value}')
    return sum(float(x) * 60 ** i for i, x in enumerate(reversed(parts)))


def subtitles(path):
    """SRT/VTT or WhisperX JSON, with stable IDs in source cue order."""
    path = Path(path)
    if path.suffix.lower() == '.json':
        payload = json.loads(path.read_text(encoding='utf-8-sig'))
        rows = payload['segments'] if isinstance(payload, dict) else payload
        cues = [{'start': float(x['start']), 'end': float(x['end']), 'text': x['text']} for x in rows]
    else:
        text = path.read_text(encoding='utf-8-sig').replace('\r\n', '\n')
        cues = []
        for block in re.split(r'\n[ \t]*\n', text.strip()):
            lines = block.splitlines()
            if not lines or lines[0].startswith(('WEBVTT', 'NOTE', 'STYLE', 'REGION')):
                continue
            timing_index = 0 if '-->' in lines[0] else 1
            if timing_index >= len(lines):
                raise ValueError('Subtitle block has no timing line')
            match = TIMING_RE.match(lines[timing_index])
            if not match:
                raise ValueError(f'Invalid subtitle timing line: {lines[timing_index]}')
            cues.append({'start': timestamp(match['a']), 'end': timestamp(match['b']),
                         'text': ' '.join(lines[timing_index + 1:])})
    for i, cue in enumerate(cues):
        cue['seg_id'] = i
        if not isinstance(cue['text'], str):
            raise ValueError(f'Subtitle text must be a string at cue {i}')
        cue['text'] = unicodedata.normalize('NFC', ' '.join(html.unescape(re.sub(r'<[^>]*>', '', cue['text'])).split()))
        if not math.isfinite(cue['start']) or not math.isfinite(cue['end']) or not 0 <= cue['start'] < cue['end']:
            raise ValueError(f'Invalid subtitle interval at cue {i}')
    if not cues or not any(x['text'] for x in cues):
        raise ValueError(f'No nonempty subtitle cues in {path.name}')
    return cues


def eaf_signs(path):
    root = ET.parse(path).getroot()
    slots = {x.attrib['TIME_SLOT_ID']: int(x.attrib['TIME_VALUE']) / 1000
             for x in root.findall('.//TIME_SLOT') if 'TIME_VALUE' in x.attrib}
    result = []
    for tier in root.findall('TIER'):
        if tier.attrib.get('TIER_ID') != 'SIGN':
            continue
        for annotation in tier.findall('.//ALIGNABLE_ANNOTATION'):
            start, end = slots[annotation.attrib['TIME_SLOT_REF1']], slots[annotation.attrib['TIME_SLOT_REF2']]
            if start < end:
                result.append((start, end))
    return sorted(result)


def translate_bobsl(state):
    """Map BOBSL backbone keys to torchvision, rejecting duplicate target keys."""
    result = {}
    for key, value in state.items():
        new = key.removeprefix('backbone.')
        match = re.search(r'layers\.(\d+)\.', new)
        if match:
            layer = int(match[1])
            if 'blocks' in new:
                new = re.sub(r'layers\.\d+\.blocks', f'features.{layer * 2}', new)
            elif 'downsample' in new:
                new = re.sub(r'layers\.\d+\.downsample', f'features.{layer * 2 + 1}', new)
        new = new.replace('mlp.fc1', 'mlp.0').replace('mlp.fc2', 'mlp.3')
        if new in result:
            raise ValueError(f'Duplicate visual weight after translation: {new}')
        result[new] = value
    return result


def visual_model(path, device):
    from torchvision.models.video import swin3d_s
    model = swin3d_s(weights=None)
    model.head = torch.nn.Identity()
    payload = torch.load(path, map_location='cpu', weights_only=True)
    state = payload.get('state_dict', payload.get('model', payload))
    # No random missing backbone weights are accepted.
    model.load_state_dict(translate_bobsl(state), strict=True)
    return model.to(device).eval()


def video_info(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {path}')
    fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0 or frames <= 0:
        raise ValueError(f'Invalid video duration: {path}')
    return {'fps': fps, 'frames': frames, 'duration': frames / fps, 'width': width, 'height': height}


def visual_vectors(model, path, intervals, device, minimum_frames=1):
    """Recovered uniform 16-frame RGB /255 -> Resize224 -> CenterCrop224 profile."""
    import cv2
    from torchvision import transforms
    info = video_info(path)
    transform = transforms.Compose([transforms.Resize(224, antialias=True), transforms.CenterCrop(224)])
    cap = cv2.VideoCapture(str(path))
    features, selected = [], []
    try:
        for start, end in intervals:
            a = max(0, int(start * info['fps']))
            b = min(info['frames'], int(end * info['fps']))
            if b - a < minimum_frames:
                continue
            indices = np.linspace(a, b - 1, 16).astype(int)
            frames = []
            for frame_index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'Cannot decode frame {frame_index} in {path.name}')
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            tensor = torch.from_numpy(np.stack(frames)).float().permute(3, 0, 1, 2) / 255.0
            tensor = transform(tensor).unsqueeze(0).to(device)
            with torch.inference_mode():
                vector = model(tensor).float().cpu().numpy()[0]
            if vector.shape != (768,) or not np.isfinite(vector).all():
                raise ValueError('Invalid visual model output')
            features.append(vector)
            # Coordinates of the frames actually sampled, relative to the cut subtitle video.
            selected.append((a / info['fps'], b / info['fps']))
    finally:
        cap.release()
    return np.stack(features) if features else np.empty((0, 768), dtype=np.float32), selected


def text_vectors(tokenizer, model, text, device, nlp=None):
    text = unicodedata.normalize('NFC', text)
    matches = list(TOKEN_RE.finditer(text))
    encoded = tokenizer(text, return_tensors='pt', return_offsets_mapping=True, truncation=False)
    offsets = encoded.pop('offset_mapping')[0].tolist()
    if encoded['input_ids'].shape[1] > 256:
        raise ValueError('Subtitle exceeds the historical 256-token context limit; split it before running')
    with torch.inference_mode():
        hidden = model(**{k: v.to(device) for k, v in encoded.items()}).last_hidden_state[0]
    result = []
    doc = nlp(text) if nlp is not None else None
    for i, match in enumerate(matches):
        selected = [j for j, (a, b) in enumerate(offsets) if b > a and b > match.start() and a < match.end()]
        if not selected:
            raise ValueError(f'No contextual subtokens for {match.group()}')
        vector = F.normalize(hidden[selected].mean(dim=0), dim=0).cpu().numpy()
        annotations = [t for t in doc if t.idx < match.end() and t.idx + len(t.text) > match.start()] if doc is not None else []
        result.append({'word_idx': i, 'raw_word': match.group(), 'token': match.group().replace('’', "'").lower(),
                       'char_start': match.start(), 'char_end': match.end(), 'vector': vector,
                       'lemma': max(annotations, key=lambda t: min(t.idx + len(t.text), match.end()) - max(t.idx, match.start())).lemma_ if annotations else '',
                       'is_stopword': bool(annotations) and all(t.is_stop for t in annotations),
                       'is_name': any(t.ent_type_ in {'PER', 'ORG', 'LOC', 'MISC'} for t in annotations)})
    return result


def external(command, log, timeout):
    with Path(log).open('w', encoding='utf-8') as handle:
        try:
            process = subprocess.run([str(x) for x in command], stdout=handle, stderr=subprocess.STDOUT,
                                     timeout=timeout, text=True, encoding='utf-8', errors='replace')
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f'External stage exceeded {timeout} seconds; see {log}') from exc
    if process.returncode:
        tail = '\n'.join(Path(log).read_text(encoding='utf-8').splitlines()[-15:])
        raise ValueError(f'External stage failed ({process.returncode}); see {log}\n{tail}')


def read_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    for key in ['output_dir', 'visual_checkpoint', 'alignment_checkpoint']:
        config[key] = str((path.parent / config[key]).resolve())
    for key in ['ffmpeg', 'pose_python', 'whisperx_python']:
        if key in config and (Path(config[key]).is_absolute() or '/' in config[key] or '\\' in config[key]):
            config[key] = str((path.parent / config[key]).resolve())
    if 'segmentation_model' in config and ('/' in config['segmentation_model'] or '\\' in config['segmentation_model']):
        config['segmentation_model'] = str((path.parent / config['segmentation_model']).resolve())
    if 'text_model' in config and (path.parent / config['text_model']).is_dir():
        config['text_model'] = str((path.parent / config['text_model']).resolve())
    ids = set()
    if not config.get('videos'):
        raise ValueError('Config needs a nonempty videos list')
    for row in config['videos']:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', row['id']) or row['id'].lower() in ids:
            raise ValueError('Video IDs must be unique safe file stems (letters, digits, _, -, .)')
        ids.add(row['id'].lower())
        row['video'] = str((path.parent / row['video']).resolve())
        if row.get('subtitles'):
            row['subtitles'] = str((path.parent / row['subtitles']).resolve())
        if config.get('subtitle_source', 'provided') == 'provided' and not row.get('subtitles'):
            raise ValueError('Provided-subtitle route requires a subtitle path for each video')
        if row.get('timeline_reviewed') is not True:
            raise ValueError('Review subtitle-to-sign timing first, then set timeline_reviewed=true for each video')
        offset = row.get('subtitle_offset_seconds', 0.0)
        if not isinstance(offset, (int, float)) or not math.isfinite(offset):
            raise ValueError('subtitle_offset_seconds must be finite')
    if config.get('subtitle_source', 'provided') not in {'provided', 'whisperx'}:
        raise ValueError('subtitle_source must be provided or whisperx')
    for key in ['minimum_clip_frames', 'topk', 'max_subtitle_segments']:
        if key in config and (not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < 1):
            raise ValueError(f'{key} must be a positive integer; omit max_subtitle_segments to process everything')
    for key in ['drop_stopwords', 'drop_names']:
        if key in config and not isinstance(config[key], bool):
            raise ValueError(f'{key} must be a JSON boolean (true or false)')
    if (config.get('drop_stopwords') or config.get('drop_names')) and not config.get('spacy_model'):
        raise ValueError('Requested linguistic filters need spacy_model in config')
    if config.get('device', 'auto') not in {'auto', 'cpu', 'cuda'}:
        raise ValueError('device must be auto, cpu or cuda')
    for key in ['external_timeout_seconds', 'transcription_timeout_seconds']:
        if key in config and (not isinstance(config[key], (int, float)) or isinstance(config[key], bool)
                              or not math.isfinite(config[key]) or config[key] <= 0):
            raise ValueError(f'{key} must be finite and positive')
    if config.get('language', 'fr') != 'fr' and not config.get('text_model'):
        raise ValueError('Non-French text needs an explicit compatible text model and alignment checkpoint')
    return config


def fingerprint(config):
    sources = []
    for row in config['videos']:
        for key in ['video', 'subtitles']:
            if key == 'subtitles' and config.get('subtitle_source', 'provided') != 'provided':
                continue
            if row.get(key):
                path = Path(row[key])
                stat = path.stat()
                sources.append([str(path), stat.st_size, stat.st_mtime_ns,
                                file_sha256(path) if key == 'subtitles' else None])
    for key in ['visual_checkpoint', 'alignment_checkpoint']:
        path = Path(config[key])
        sources.append([str(path), file_sha256(path)])
    text_path = Path(config.get('text_model', ''))
    if config.get('text_model') and text_path.is_dir():
        sources.extend([str(path), file_sha256(path)] for path in sorted(text_path.rglob('*'))
                       if path.is_file() and path.suffix in {'.json', '.model', '.bin', '.safetensors', '.txt', '.vocab'})
    segmentation = Path(config.get('segmentation_model', 'model_E1s-1.pth'))
    if segmentation.is_file():
        sources.append([str(segmentation), file_sha256(segmentation)])
    code = [[name, hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()]
            for name in sorted(p.name for p in Path(__file__).parent.glob('*.py'))]
    versions = {}
    for name in ['torch', 'torchvision', 'transformers', 'numpy', 'tokenizers', 'spacy']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return hashlib.sha256(json.dumps([config, sources, code, versions], sort_keys=True).encode()).hexdigest()


def segment_assets(records, output):
    paths = {row[key] for row in records for key in ['text_embedding', 'visual_embeddings']}
    result = {}
    for relative in sorted(paths):
        path = (output / relative).resolve()
        if not path.is_relative_to(output.resolve()):
            raise ValueError('Cached embedding path is outside the run directory')
        result[relative] = file_sha256(path)
    return result


def restore_segment(saved, output):
    if 'assets_sha256' not in saved or segment_assets(saved['records'], output) != saved['assets_sha256']:
        raise ValueError('Cached segment assets changed; use a fresh run directory')
    return saved['records'], saved['summary']


def bags_match_manifest(bags, manifest):
    if (bags / '.incomplete').exists() or not (bags / 'manifest.json').is_file():
        return False
    metadata = json.loads((bags / 'manifest.json').read_text(encoding='utf-8'))
    checksums = metadata.get('shard_sha256', {})
    if metadata.get('input_sha256') != file_sha256(manifest) or not checksums:
        return False
    files = {p.name for p in bags.glob('train_shard_*.pt')}
    return files == set(checksums) and all(file_sha256(bags / name) == digest for name, digest in checksums.items())


def archive_partial(path):
    """Preserve an interrupted stage inside its existing run instead of deleting it."""
    for index in range(10000):
        destination = path.with_name(path.name + f'.interrupted_{index:04d}')
        if not destination.exists():
            path.rename(destination)
            return
    raise ValueError('Too many interrupted stages; use a new run directory')


def doctor(args):
    config = read_config(args.config)
    result = {'configuration_valid': True, 'files': {}, 'packages': {}, 'pose_runtime': None}
    for name in ['torch', 'numpy', 'torchvision', 'transformers', 'cv2']:
        try:
            result['packages'][name] = str(importlib.import_module(name).__version__)
        except Exception as exc:
            result['packages'][name] = f'ERROR: {exc}'
    for key in ['visual_checkpoint', 'alignment_checkpoint']:
        result['files'][key] = Path(config[key]).is_file()
    for entry in config['videos']:
        result['files'][entry['id'] + ':video'] = Path(entry['video']).is_file()
        if config.get('subtitle_source', 'provided') == 'provided':
            result['files'][entry['id'] + ':subtitles'] = Path(entry['subtitles']).is_file()
    result['ffmpeg'] = shutil.which(config.get('ffmpeg', 'ffmpeg'))
    pose_python = config.get('pose_python', sys.executable)
    pose_ok = False
    try:
        probe = subprocess.run([pose_python, '-c', 'import pose_format,mediapipe,sign_language_segmentation; print("pose imports OK")'],
                               capture_output=True, text=True, timeout=60)
        pose_ok = probe.returncode == 0
        result['pose_runtime'] = probe.stdout.strip() if pose_ok else probe.stderr[-1500:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        result['pose_runtime'] = str(exc)
    print(json.dumps(result, indent=2))
    if not all(result['files'].values()) or not result['ffmpeg'] or not pose_ok or any(x.startswith('ERROR:') for x in result['packages'].values()):
        raise ValueError('Some prerequisites are missing; see the doctor report')


def pipeline(args):
    from transformers import AutoTokenizer, AutoModel
    from .cli import device_for, prepare, predict
    from .core import load_model
    config = read_config(args.config)
    signature = fingerprint(config)
    output = Path(config['output_dir'])
    if output.exists():
        if not args.resume:
            raise ValueError('Run directory exists; use a new path or --resume with unchanged inputs/config')
        previous = json.loads((output / 'run.json').read_text(encoding='utf-8'))
        if previous['fingerprint'] != signature:
            raise ValueError('Inputs or config changed; use a new output directory')
        if (output / 'report.json').exists():
            report = json.loads((output / 'report.json').read_text(encoding='utf-8'))
            predictions = output / 'predictions.csv'
            if not predictions.is_file() or report.get('predictions_sha256') != file_sha256(predictions):
                raise ValueError('Completed prediction output is missing or changed; use a fresh run directory')
            print(f'Completed run already available: {output}')
            return
    else:
        output.mkdir(parents=True)
        write_json(output / 'run.json', {'fingerprint': signature, 'config': config})
    device = device_for(config.get('device', 'auto'))
    # Check the small alignment model before running any expensive video stages.
    load_model(config['alignment_checkpoint'])
    ffmpeg = config.get('ffmpeg', 'ffmpeg')
    pose_python = config.get('pose_python', sys.executable)
    timeout = config.get('external_timeout_seconds', 600)
    text_name = config.get('text_model', 'almanach/camembert-base')
    text_kwargs = {'revision': config['text_revision']} if config.get('text_revision') else {}
    tokenizer = AutoTokenizer.from_pretrained(text_name, use_fast=True, **text_kwargs)
    text_model = AutoModel.from_pretrained(text_name, **text_kwargs).to(device).eval()
    if text_model.config.hidden_size != 768:
        raise ValueError('This alignment architecture requires a 768-dimensional text model')
    vision = visual_model(config['visual_checkpoint'], device)
    nlp = None
    if config.get('spacy_model'):
        import spacy
        nlp = spacy.load(config['spacy_model'])
    if (config.get('drop_stopwords') or config.get('drop_names')) and nlp is None:
        raise ValueError('Requested linguistic filters need spacy_model in config')
    all_records, segment_reports = [], []
    for entry in config['videos']:
        directory = output / entry['id']
        directory.mkdir(exist_ok=True)
        source_subtitles = entry.get('subtitles')
        if config.get('subtitle_source', 'provided') == 'whisperx':
            source_subtitles = directory / 'whisperx.json'
            if not Path(source_subtitles).exists():
                external([config.get('whisperx_python', sys.executable), Path(__file__).with_name('transcribe.py'),
                          '--video', entry['video'], '--out', source_subtitles,
                          '--language', config.get('language', 'fr'), '--model', config.get('whisperx_model', 'large-v2'),
                          '--device', device, '--ffmpeg', ffmpeg, '--cache-dir', output / 'speech_models'],
                         directory / 'whisperx.log', config.get('transcription_timeout_seconds', 7200))
        cues = subtitles(source_subtitles)
        if config.get('max_subtitle_segments'):
            cues = cues[:config['max_subtitle_segments']]
        info = video_info(entry['video'])
        for cue in cues:
            if not cue['text']:
                continue
            start = cue['start'] + entry.get('subtitle_offset_seconds', 0.0)
            end = cue['end'] + entry.get('subtitle_offset_seconds', 0.0)
            if start < 0 or end > info['duration'] + 0.05:
                raise ValueError(f"Subtitle {entry['id']}:{cue['seg_id']} outside video after offset; review timing")
            unit = directory / f"seg_{cue['seg_id']:05d}"
            unit.mkdir(exist_ok=True)
            if (unit / 'complete.json').exists() and args.resume:
                saved = json.loads((unit / 'complete.json').read_text(encoding='utf-8'))
                records, summary = restore_segment(saved, output)
                all_records.extend(records)
                segment_reports.append(summary)
                continue
            print(f"[segment] {entry['id']}:{cue['seg_id']} {start:.3f}-{end:.3f}s", flush=True)
            clip, pose, eaf = unit / 'subtitle.mp4', unit / 'subtitle.pose', unit / 'segments.eaf'
            external([ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-i', entry['video'],
                      '-ss', start, '-t', end - start, '-an', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', clip],
                     unit / 'cut.log', timeout)
            external([pose_python, '-c', 'from pose_format.bin.pose_estimation import main; main()', '--format', 'mediapipe', '-i', clip, '-o', pose,
                      '--additional-config', config.get('pose_config', 'model_complexity=2,smooth_landmarks=false,refine_face_landmarks=true')],
                     unit / 'pose.log', timeout)
            if not pose.is_file() or pose.stat().st_size == 0:
                raise ValueError(f'Pose extractor produced no output; see {unit / "pose.log"}')
            external([pose_python, '-m', 'sign_language_segmentation.bin', '--pose', pose, '--elan', eaf,
                      '--model', config.get('segmentation_model', 'model_E1s-1.pth'), '--no-pose-link'],
                     unit / 'segmentation.log', timeout)
            intervals = eaf_signs(eaf)
            vectors, sampled_intervals = visual_vectors(vision, clip, intervals, device, config.get('minimum_clip_frames', 1))
            records = []
            dropped_words = 0
            if sampled_intervals:
                np.save(unit / 'visual.npy', vectors)
                words = text_vectors(tokenizer, text_model, cue['text'], device, nlp)
                for word in words:
                    if (config.get('drop_stopwords') and word['is_stopword']) or (config.get('drop_names') and word['is_name']):
                        dropped_words += 1
                        continue
                    text_file = unit / f"word_{word['word_idx']:04d}.npy"
                    np.save(text_file, word['vector'])
                    record = {'occurrence_id': f"{entry['id']}-s{cue['seg_id']}-w{word['word_idx']}",
                              'token': word['token'], 'raw_word': word['raw_word'], 'lemma': word['lemma'], 'video_id': entry['id'],
                              'word_idx': word['word_idx'], 'char_start': word['char_start'], 'char_end': word['char_end'],
                              'seg_id': cue['seg_id'], 'subtitle_text': cue['text'],
                              'segment_start': start, 'segment_end': end,
                              'text_embedding': text_file.relative_to(output).as_posix(),
                              'visual_embeddings': (unit / 'visual.npy').relative_to(output).as_posix(),
                              'candidates': [{'key': f"{entry['id']}-s{cue['seg_id']}-c{i}", 'start': start + a, 'end': start + b}
                                             for i, (a, b) in enumerate(sampled_intervals)]}
                    records.append(record)
            summary = {'video_id': entry['id'], 'seg_id': cue['seg_id'], 'start': start, 'end': end,
                       'detected_sign_intervals': len(intervals), 'usable_candidates': len(sampled_intervals),
                       'occurrences': len(records), 'filtered_words': dropped_words}
            write_json(unit / 'complete.json', {'records': records, 'summary': summary,
                                               'assets_sha256': segment_assets(records, output)})
            all_records.extend(records)
            segment_reports.append(summary)
    if not all_records:
        write_json(output / 'segments_report.json', segment_reports)
        raise ValueError('No usable word/candidate bags. Inspect EAFs, pose logs and segment reports; no fallback proposals were invented')
    manifest = output / 'occurrences.jsonl'
    manifest.write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in all_records) + '\n', encoding='utf-8')
    # Cutting at frame boundaries can produce <=1-frame duration rounding overhang.
    overhang = max(max(0.0, c['end'] - row['segment_end']) for row in all_records for c in row['candidates']) + 1e-6
    bags = output / 'bags'
    if bags.exists() and not bags_match_manifest(bags, manifest):
        archive_partial(bags)
    if not bags.exists():
        prepare(SimpleNamespace(manifest=str(manifest), out=str(bags), shard_size=20000,
                                allow_segment_margin=overhang))
    predictions = output / 'predictions.csv'
    if predictions.exists():
        archive_partial(predictions)
    predict(SimpleNamespace(shards=str(bags), checkpoint=config['alignment_checkpoint'], out=str(predictions),
                            device=device, topk=config.get('topk', 5), max_items=None,
                            allow_segment_margin=overhang))
    report = {'fingerprint': signature, 'occurrences': len(all_records), 'segments': segment_reports,
              'device': device, 'model_profile': 'historical_uniform16_rgb01_resize224_centercrop224_float32_opencv',
              'text_model': text_name, 'text_revision': config.get('text_revision'), 'linguistic_accuracy_evaluated': False,
              'predictions_sha256': file_sha256(predictions),
              'model_sha256': {key: file_sha256(config[key]) for key in ['visual_checkpoint', 'alignment_checkpoint']},
              'resolved_text_revision': getattr(text_model.config, '_commit_hash', None),
              'packages': {name: importlib.metadata.version(name) for name in ['torch', 'torchvision', 'transformers', 'numpy']},
              'note': 'New upstream integration; historical LSF visual extraction settings have not been proven identical'}
    write_json(output / 'report.json', report)
    print(f'Completed: {predictions}')


def export_clips(args):
    import csv
    from .cli import write_json
    config = read_config(args.config)
    video_map = {row['id']: row['video'] for row in config['videos']}
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=False)
    exported = []
    source_info = {}
    with Path(args.predictions).open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            if int(row['rank']) != args.rank:
                continue
            if row['video_id'] not in video_map:
                raise ValueError('Prediction video_id not present in config')
            start, end = float(row['pred_abs_s']), float(row['pred_abs_e'])
            if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
                raise ValueError('Invalid predicted interval')
            if row['video_id'] not in source_info:
                source_info[row['video_id']] = video_info(video_map[row['video_id']])
            info = source_info[row['video_id']]
            if start >= info['duration'] or end > info['duration'] + 1 / info['fps']:
                raise ValueError('Predicted interval is outside the source video')
            name = f"clip_{len(exported):05d}.mp4"
            external([config.get('ffmpeg', 'ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin',
                      '-i', video_map[row['video_id']], '-ss', start, '-t', end - start,
                      '-an', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', output / name],
                     output / f'{name}.log', 600)
            exported_info = video_info(output / name)
            if abs(exported_info['duration'] - (end - start)) > max(2 / info['fps'], 0.1):
                raise ValueError(f'Exported clip duration does not match its prediction: {name}')
            row['clip_file'] = name
            row['clip_duration_seconds'] = exported_info['duration']
            exported.append(row)
            if args.limit and len(exported) >= args.limit:
                break
    write_json(output / 'clips.json', exported)
    print(f'Exported {len(exported)} candidate clips for review: {output}')
