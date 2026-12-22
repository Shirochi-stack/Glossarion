"""A RapidOCR engine with PP-OCR models the rapidocr_onnxruntime package does not ship (moved from ocr_manager).

Used by ``ocr_manager.RapidOCRProvider`` (manga pages, ``manga_models.RAPIDOCR_MODELS``) and ``subtitle_ocr`` (picture
subtitles). It imports nothing heavy itself, so every build can have it; :func:`build_ppocr_engine` needs
rapidocr_onnxruntime.

rapidocr_onnxruntime 1.2.x (the phone build) takes a detector path through its kwargs but no character dict for the
recognizer (only 1.4.x reads rec_keys_path), so the engine is built with the new detector and its own recognizer is
then pointed at the new model and dict: the package's detection, cropping, batching and CTC decoding stay in use.
"""
from __future__ import annotations

from typing import Any, List

#: The PP-OCRv6_manga model card's detection settings.
ENGINE_KWARGS = {
    'det_limit_side_len': 960, 'det_limit_type': 'max',
    'det_thresh': 0.15, 'det_box_thresh': 0.25, 'det_unclip_ratio': 1.4, 'det_use_dilation': False,
    # ImageNet normalisation: 1.4.x reads these (its own v4 detector uses 0.5); 1.2.x always uses them
    'det_mean': [0.485, 0.456, 0.406], 'det_std': [0.229, 0.224, 0.225],
    'text_score': 0.0,  # the caller keeps or drops lines itself (ocr_manager._RAPIDOCR_MIN_SCORE)
    'use_angle_cls': False, 'use_cls': False,  # 1.2.x / 1.4.x: no 180° classifier (rotated columns are read as is)
}


def characters(path: str) -> List[str]:
    """A recognizer's characters: a dict file (one per line), PaddleX's inference.yml
    (PostProcess.character_dict) or a preprocessor_config.json (character_list, with the CTC blank first and the
    space last: both are added by the decoder)."""
    if path.lower().endswith('.json'):
        import json
        with open(path, 'r', encoding='utf-8') as fh:
            listed = [str(c) for c in json.load(fh)['character_list']]
        return listed[1:-1] if listed[-1:] == [' '] else listed[1:]
    if path.lower().endswith(('.yml', '.yaml')):
        import yaml  # a rapidocr_onnxruntime dependency
        with open(path, 'r', encoding='utf-8') as fh:
            data = yaml.safe_load(fh)
        return [str(c) for c in data['PostProcess']['character_dict']]
    with open(path, 'r', encoding='utf-8') as fh:
        return [line.rstrip('\r\n') for line in fh]


def recognizer(engine):
    """The engine's TextRecognizer (``text_rec`` in rapidocr_onnxruntime 1.4.x, ``text_recognizer`` in 1.2.x)."""
    rec = getattr(engine, 'text_rec', None)
    return rec if rec is not None else getattr(engine, 'text_recognizer')


def detect(engine, picture) -> List[List[List[float]]]:
    """The corners of the text boxes in a BGR picture, without reading them."""
    detector = getattr(engine, 'text_det', None)
    boxes = (detector if detector is not None else getattr(engine, 'text_detector'))(picture)[0]
    return [] if boxes is None else [[[float(x), float(y)] for x, y in box] for box in boxes]


def scores(engine, lines) -> None:
    """``[box, text, score]`` / ``[text, score]`` lines with the mean character probability as
    the score, in place: rapidocr_onnxruntime 1.2.x averages one extra 1e-50 into it (a 1-character
    line scores below 0.5, a 9-character one at most 0.9); 1.4.x does not."""
    if not hasattr(recognizer(engine).postprocess_op, 'character_str'):  # 1.4.x
        return
    for line in lines:
        n = len(str(line[-2]))
        if n:
            line[-1] = float(line[-1]) * (n + 1) / n


def build_ppocr_engine(det_path: str, rec_path: str, characters: List[str], **detection: Any):
    """A rapidocr_onnxruntime RapidOCR engine reading with a PP-OCR detector / recognizer pair
    (ONNX, input ``x`` [N,3,48,W], softmax CTC output over blank + ``characters`` + space).
    ``detection`` replaces entries of :data:`ENGINE_KWARGS`."""
    import copy
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR(det_model_path=det_path, **{**ENGINE_KWARGS, **detection})
    rec = recognizer(engine)
    swapped = copy.copy(rec)
    swapped.session = type(rec.session)({'model_path': rec_path, 'use_cuda': False, 'use_dml': False,
                                         'intra_op_num_threads': -1, 'inter_op_num_threads': -1})
    swapped.postprocess_op = type(rec.postprocess_op)(list(characters))  # adds blank + space like Paddle
    setattr(engine, 'text_rec' if getattr(engine, 'text_rec', None) is not None else 'text_recognizer', swapped)
    return engine
