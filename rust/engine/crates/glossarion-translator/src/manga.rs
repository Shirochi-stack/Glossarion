//! Manga page files, local model downloads and the structured translation output of a page.
//! The page pipeline itself (detection, OCR, translation, cleaning, typesetting) is in `manga_pipeline`.

use anyhow::{anyhow, Result};
use glossarion_providers::adapter::strip_thinking_tags;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MangaModelInfo {
    pub id: String,
    pub name: String,
    pub role: String,
    pub description: String,
    pub filename: String,
    pub approx_mb: u32,
    pub url: String,
    pub installed: bool,
    pub size_bytes: u64,
    pub path: String,
    /// The PySide6 setting value that selects this model: the `rtdetr_onnx_variant` file name for a
    /// detector, the local inpainting model (`manga_local_inpaint_model`) for an inpainter, the OCR
    /// provider (`manga_ocr_provider`) for an OCR model.
    pub variant: String,
    /// Bytes of every file of the model (what a download costs).
    pub total_bytes: u64,
}

/// One downloadable file of a local model, with its size and SHA-256 (computed by streaming the file
/// from its pinned source; for LFS files it equals the Hugging Face LFS object id).
pub struct ModelFile {
    pub filename: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub struct ModelSpec {
    pub id: &'static str,
    pub name: &'static str,
    /// `detector`, `inpaint` or `ocr`; `subtitle_ocr`: reads a video's picture subtitles.
    pub role: &'static str,
    /// The PySide6 setting value that selects the model (see [`MangaModelInfo::variant`]).
    pub variant: &'static str,
    pub description: &'static str,
    pub files: &'static [ModelFile],
}

impl ModelSpec {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}


/// Every downloadable local model. Ids are PySide6's `manga_models.REGISTRY` keys (MangaOCR, which
/// PySide6 runs on PyTorch, has no key there). The full RT-DETR keeps its old file name so an
/// existing download stays installed.
pub const MANGA_MODEL_CATALOG: &[ModelSpec] = &[
    ModelSpec {
        id: "rtdetr",
        name: "RT-DETR detector, full (detector.onnx)",
        role: "detector",
        variant: "detector.onnx",
        description: "Finds speech bubbles, text bubbles and free text. Full precision (PySide6 default).",
        files: &[ModelFile {
            filename: "rtdetr_bubble_v1.onnx",
            url: "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/16e8a622f91fabc6b5b65c96d32d1183f8843546/detector.onnx",
            size: 168_481_531,
            sha256: "065744e91c0594ad8663aa8b870ce3fb27222942eded5a3cc388ce23421bd195",
        }],
    },
    ModelSpec {
        id: "rtdetr_int8",
        name: "RT-DETR detector, INT8 (detector_int8.onnx)",
        role: "detector",
        variant: "detector_int8.onnx",
        description: "The same detector quantized to INT8: a quarter of the size, faster on the CPU.",
        files: &[ModelFile {
            filename: "detector_int8.onnx",
            url: "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/16e8a622f91fabc6b5b65c96d32d1183f8843546/detector_int8.onnx",
            size: 43_838_857,
            sha256: "b5022ad46416b6fe4f88b0cc082cfd2ff5b1cfc624088c2f19879485493f5913",
        }],
    },
    ModelSpec {
        id: "rtdetr_v4_s_int8",
        name: "RT-DETR v4 Small, INT8 (detector-v4-s_int8.onnx)",
        role: "detector",
        variant: "detector-v4-s_int8.onnx",
        description: "Small quantized v4 detector (11 MB). Fastest; PySide6's phone default.",
        files: &[ModelFile {
            filename: "detector-v4-s_int8.onnx",
            url: "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/16e8a622f91fabc6b5b65c96d32d1183f8843546/detector-v4-s_int8.onnx",
            size: 11_120_765,
            sha256: "5fe9e4f576e49d4e7e8b0e029d6d3cdc252abd4694113e1cae120e62c931ea79",
        }],
    },
    // PySide6's YOLOv8 detectors (detector_type 'yolo'; `bubble_model_path` is the Hugging Face repo).
    // The authors publish only ultralytics .pt pickles: these are their TorchScript exports (yolo export
    // format=torchscript imgsz=640, rust/torch_runner/export_yolo.py), run by the TorchScript runner on
    // the PyTorch download (yolo.rs); `.torchscript` files never need ONNX Runtime.
    ModelSpec {
        id: "yolo_speech",
        name: "YOLOv8 Speech (comic-speech-bubble-detector-yolov8m, TorchScript)",
        role: "detector",
        variant: "ogkalu/comic-speech-bubble-detector-yolov8m",
        description: "YOLOv8m speech bubble detector (text bubbles and free text). Runs on the PyTorch download.",
        files: &[ModelFile {
            filename: "comic-speech-bubble-detector.torchscript",
            url: "https://github.com/Shirochi-stack/Glossarion-models/releases/download/torch-runner-v1/comic-speech-bubble-detector.torchscript",
            size: 103_904_774,
            sha256: "51694ae5316478832806efe046bf671d9c308fd09054b1730a1b099f5aff1af1",
        }],
    },
    ModelSpec {
        id: "yolo_text",
        name: "YOLOv8 Text (comic-text-segmenter-yolov8m, TorchScript)",
        role: "detector",
        variant: "ogkalu/comic-text-segmenter-yolov8m",
        description: "YOLOv8m comic text segmenter (its boxes; PySide6 does not use its masks). Runs on the PyTorch download.",
        files: &[ModelFile {
            filename: "comic-text-segmenter.torchscript",
            url: "https://github.com/Shirochi-stack/Glossarion-models/releases/download/torch-runner-v1/comic-text-segmenter.torchscript",
            size: 109_488_300,
            sha256: "c6ded14c8733ba1bdda6cf38f82252d118b6af0370722929324b2bde98cc195e",
        }],
    },
    ModelSpec {
        id: "yolo_manga",
        name: "YOLOv8 Manga (manga-text-detector-yolov8s, TorchScript)",
        role: "detector",
        variant: "ogkalu/manga-text-detector-yolov8s",
        description: "YOLOv8s manga text detector (balloons, boxes, text outside balloons). Runs on the PyTorch download.",
        files: &[ModelFile {
            filename: "manga-text-detector.torchscript",
            url: "https://github.com/Shirochi-stack/Glossarion-models/releases/download/torch-runner-v1/manga-text-detector.torchscript",
            size: 44_948_918,
            sha256: "ea1094f4969910b6aaaf8bd5610d8eca557aef4bb87857a542661d893edeacf0",
        }],
    },
    ModelSpec {
        id: "anime_onnx",
        name: "Anime / Manga LaMa inpainter (anime_onnx)",
        role: "inpaint",
        variant: "anime_onnx",
        description: "LaMa tuned for manga: erases the original text and redraws the bubble or art behind it (any size).",
        files: &[ModelFile {
            filename: "lama-manga-dynamic.onnx",
            url: "https://huggingface.co/ogkalu/lama-manga-onnx-dynamic/resolve/ee4ed4a8447b6730fc41d34f90876b6c48af925a/lama-manga-dynamic.onnx",
            size: 206_291_843,
            sha256: "de31ffa5ba26916b8ea35319f6c12151ff9654d4261bccf0583a69bb095315f9",
        }],
    },
    ModelSpec {
        id: "lama_onnx",
        name: "LaMa inpainter, Carve (lama_onnx)",
        role: "inpaint",
        variant: "lama_onnx",
        description: "General LaMa inpainter (fixed 512 x 512).",
        files: &[ModelFile {
            filename: "lama_fp32.onnx",
            url: "https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx",
            size: 208_044_816,
            sha256: "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
        }],
    },
    ModelSpec {
        id: "aot_onnx",
        name: "AOT inpainter (aot_onnx)",
        role: "inpaint",
        variant: "aot_onnx",
        description: "Fast, light inpainting model (23 MB).",
        files: &[ModelFile {
            filename: "aot.onnx",
            url: "https://huggingface.co/ogkalu/aot-inpainting/resolve/42ffc84ff1bd46dd95f1c5a41e83ee7e98f39189/aot.onnx",
            size: 23_068_213,
            sha256: "ffd39ed8e2a275869d3b49180d030f0d8b8b9c2c20ed0e099ecd207201f0eada",
        }],
    },
    ModelSpec {
        id: "manga_ocr_onnx",
        name: "Manga OCR (manga-ocr)",
        role: "ocr",
        variant: "manga-ocr",
        description: "Offline Japanese manga OCR (ONNX export of kha-white/manga-ocr: encoder, decoder, vocabulary).",
        files: &[
            ModelFile {
                filename: "manga_ocr_encoder.onnx",
                url: "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/encoder_model.onnx",
                size: 343_454_249,
                sha256: "15fa8155fe9bc1a7d25d9bb353debaa4def033d0174e907dbd2dd6d995def85f",
            },
            ModelFile {
                filename: "manga_ocr_decoder.onnx",
                url: "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/decoder_model.onnx",
                size: 117_480_262,
                sha256: "ef7765261e9d1cdc34d89356986c2bbc2a082897f753a89605ae80fdfa61f5e8",
            },
            ModelFile {
                filename: "manga_ocr_vocab.txt",
                url: "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/vocab.txt",
                size: 30_216,
                sha256: "5cb5c5586d98a2f331d9f8828e4586479b0611bfba5d8c3b6dadffc84d6a36a3",
            },
        ],
    },
    ModelSpec {
        id: "hayai_ocr",
        name: "Hayai OCR v2.5 Nova (hayai-ocr)",
        role: "ocr",
        variant: "hayai-ocr",
        description: "Reads Japanese (horizontal and vertical), Chinese, Korean and English bubble text in one pass (SigLIP2 encoder + decoder, ONNX).",
        files: &[
            ModelFile {
                filename: "hayai-ocr-vision.onnx",
                url: "https://huggingface.co/bixii/hayai-ocr-v2.5-nova-onnx/resolve/23653e3c09c6e07b9172668cf7fa238f6411ab14/hayai-ocr-vision.onnx",
                size: 343_538_300,
                sha256: "379ec20e7d5b134e6bd0e7c5cf0a4e705318129bfb710e25e69c6ca027b84021",
            },
            ModelFile {
                filename: "hayai-ocr-decoder.onnx",
                url: "https://huggingface.co/bixii/hayai-ocr-v2.5-nova-onnx/resolve/23653e3c09c6e07b9172668cf7fa238f6411ab14/hayai-ocr-decoder.onnx",
                size: 255_717_567,
                sha256: "23342ad16efee65486347b7ac15c98d5f78412eb4c4bee3236d03d8478cb0e20",
            },
            ModelFile {
                filename: "hayai-ocr-tokenizer.json",
                url: "https://huggingface.co/bixii/hayai-ocr-v2.5-nova-onnx/resolve/23653e3c09c6e07b9172668cf7fa238f6411ab14/hayai-ocr-tokenizer.json",
                size: 1_247_253,
                sha256: "f8a0a909c628a684fe463094614e236a8b1d3609e7770f77e7beafaf1056bf13",
            },
        ],
    },
    // PP-OCRv6 manga. The detector is repinned with PySide6 to det/manga_det.onnx at d658389 (the
    // repo's history was rewritten; PySide6's earlier revision is gone). The reader and dictionary
    // stay on the v0.2 files at de0e793 (still downloadable on 2026-12-20).
    ModelSpec {
        id: "ppocr_manga_det",
        name: "RapidOCR manga text detector (PP-OCRv6)",
        role: "ocr",
        variant: "rapidocr",
        description: "Finds the text lines for RapidOCR's Japanese / Chinese and Korean readers.",
        // Repinned with PySide6 to the current det/manga_det.onnx (same detection settings).
        files: &[ModelFile {
            filename: "ppocr_manga_det.onnx",
            url: "https://huggingface.co/Kellenok/PP-OCRv6_manga/resolve/d65838996a00ef6b1c73ca3a700d7a8c5fbbef8a/det/manga_det.onnx",
            size: 1_816_958,
            sha256: "97c434ae8deaad83513fb132b605d5085a3af8ffac2cb15e2aa096815c206172",
        }],
    },
    ModelSpec {
        id: "ppocr_manga_rec",
        name: "RapidOCR Japanese / Chinese manga reader (PP-OCRv6)",
        role: "ocr",
        variant: "rapidocr",
        description: "RapidOCR text recognition tuned on manga: Japanese (vertical and horizontal) and Chinese.",
        files: &[
            ModelFile {
                filename: "ppocr_manga_rec_v0.2.onnx",
                url: "https://huggingface.co/Kellenok/PP-OCRv6_manga/resolve/de0e793da4e213f4b13c738204fe2a832f16d57c/rec/manga_rec_v0.2.onnx",
                size: 21_167_540,
                sha256: "de12c84c63e62c80339e882e675983d886670dcb6f0147e1ed041afd6fa81888",
            },
            ModelFile {
                filename: "ppocr_manga_dict_v0.2.txt",
                url: "https://huggingface.co/Kellenok/PP-OCRv6_manga/resolve/de0e793da4e213f4b13c738204fe2a832f16d57c/ppocrv6_dict.txt",
                size: 74_947,
                sha256: "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d",
            },
        ],
    },
    ModelSpec {
        id: "ppocr_korean_rec",
        name: "RapidOCR Korean reader (PP-OCRv5)",
        role: "ocr",
        variant: "rapidocr",
        description: "RapidOCR text recognition for Korean (Hangul).",
        files: &[
            ModelFile {
                filename: "ppocr_korean_rec.onnx",
                url: "https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx/resolve/5c6f574b8e2230adf4287b33e736d71b9fabd28e/inference.onnx",
                size: 13_418_787,
                sha256: "92f0b7785e64fc9090106a241cf4c1eb97472824558272751b88a2a4476d3a08",
            },
            ModelFile {
                filename: "ppocr_korean_rec.yml",
                url: "https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx/resolve/5c6f574b8e2230adf4287b33e736d71b9fabd28e/inference.yml",
                size: 96_039,
                sha256: "f757fa1c40e99edcf27e9cce879b93eb2a51fa46f5ef39095689b8c37dd75998",
            },
        ],
    },
    ModelSpec {
        id: "ppocr_builtin",
        name: "RapidOCR built-in models (PP-OCRv4 Chinese)",
        role: "ocr",
        variant: "rapidocr",
        description: "The models the rapidocr_onnxruntime package ships (rapidocr_language 'builtin'): PP-OCRv4 detector and Chinese reader plus the 180-degree line classifier, from RapidOCR's own model repository.",
        files: &[
            ModelFile {
                filename: "ch_PP-OCRv4_det_infer.onnx",
                url: "https://huggingface.co/SWHL/RapidOCR/resolve/1cfba2e90fc938db55889873735088de210cc173/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
                size: 4_745_517,
                sha256: "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
            },
            ModelFile {
                filename: "ch_PP-OCRv4_rec_infer.onnx",
                url: "https://huggingface.co/SWHL/RapidOCR/resolve/1cfba2e90fc938db55889873735088de210cc173/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
                size: 10_857_958,
                sha256: "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b",
            },
            ModelFile {
                filename: "ch_ppocr_mobile_v2.0_cls_infer.onnx",
                url: "https://huggingface.co/SWHL/RapidOCR/resolve/1cfba2e90fc938db55889873735088de210cc173/PP-OCRv1/ch_ppocr_mobile_v2.0_cls_infer.onnx",
                size: 585_532,
                sha256: "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
            },
        ],
    },
    ModelSpec {
        id: "doctr_onnx",
        name: "DocTR (OnnxTR exports of fast_base + crnn_vgg16_bn)",
        role: "ocr",
        variant: "doctr",
        description: "DocTR's default ocr_predictor models (FAST text detector, CRNN VGG16 reader) as published by the OnnxTR project.",
        files: &[
            ModelFile {
                filename: "rep_fast_base-1b89ebf9.onnx",
                url: "https://github.com/felixdittrich92/OnnxTR/releases/download/v0.0.1/rep_fast_base-1b89ebf9.onnx",
                size: 42_342_927,
                sha256: "1b89ebf9b6a5e01eb21b1775efc54aab6dbf8c726dcce938e40ddcb91404b43a",
            },
            ModelFile {
                filename: "crnn_vgg16_bn-743599aa.onnx",
                url: "https://github.com/felixdittrich92/OnnxTR/releases/download/v0.7.1/crnn_vgg16_bn-743599aa.onnx",
                size: 63_213_845,
                sha256: "743599aa33cb4d254e14f3fe013f1c2a49eaff1329a7ec451844a0caa4f84bc5",
            },
        ],
    },
    // Qota-OCR (`qota-ocr`): PP-OCRv6_small_rec with Korean added, read like a PP-OCR recognizer on
    // the lines the PP-OCRv6 manga detector finds. The CTC classes are `character_list` of its
    // preprocessor_config.json (blank first, space last). The files are those of `subocr_qota`
    // (picture subtitles), so they download once.
    ModelSpec {
        id: "qota_ocr",
        name: "Qota-OCR reader (PP-OCRv6 small + Korean)",
        role: "ocr",
        variant: "qota-ocr",
        description: "Korean + CJK text recognition (30,244 characters) on the lines the PP-OCRv6 manga detector finds.",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/qota/rec.onnx",
                url: "https://huggingface.co/atonlee/Qota-OCR/resolve/b3e644a61b307b55d82839016576cbee03670d58/onnx/model.onnx",
                size: 26_743_431,
                sha256: "27ccd15d20a753652273a49e36b75530477687738dd503edce5f4e2b819a4d36",
            },
            ModelFile {
                filename: "subtitle_ocr/qota/characters.json",
                url: "https://huggingface.co/atonlee/Qota-OCR/resolve/b3e644a61b307b55d82839016576cbee03670d58/preprocessor_config.json",
                size: 333_099,
                sha256: "fffcd60e1d556f2529efeb026797bbea269951c0f633812852c2aa33aa42e460",
            },
        ],
    },
    // PaddleOCR-VL 1.8 (`paddleocr-vl`): a vision-language OCR model served by llama.cpp's
    // llama-server (downloaded with it, `manga_ocr_vl.rs`); not ONNX.
    ModelSpec {
        id: "paddleocr_vl",
        name: "PaddleOCR-VL 1.8 (GGUF + vision projector)",
        role: "ocr",
        variant: "paddleocr-vl",
        description: "Vision-language OCR model, run by a local llama.cpp server on the CPU (slow without a GPU).",
        files: &[
            ModelFile {
                filename: "PaddleOCR-VL-1.8-GGUF.gguf",
                url: "https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF/resolve/160d75aebaf1c56c6bd3b8b195e14d2a2b9b52a2/PaddleOCR-VL-1.8-GGUF.gguf",
                size: 935_768_736,
                sha256: "01583c92c074f87c87b6b79f40097848fdc79c752eb312dd77dfed4af61414ac",
            },
            ModelFile {
                filename: "PaddleOCR-VL-1.8-GGUF-mmproj.gguf",
                url: "https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF/resolve/160d75aebaf1c56c6bd3b8b195e14d2a2b9b52a2/PaddleOCR-VL-1.8-GGUF-mmproj.gguf",
                size: 881_770_560,
                sha256: "7562bdda11508e21e988791409a01b2e65a7e7dd97d8ecd5baec475ec76ab567",
            },
        ],
    },
    // Picture subtitles (subtitle_ocr.rs): the models of ocrrr, as `manga_models._SUBTITLE_OCR_ROWS` pins them.
    ModelSpec {
        id: "subocr_detector",
        name: "PP-OCRv5 text detector for subtitles",
        role: "subtitle_ocr",
        variant: "detector",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5_mobile_det.onnx",
                url: "https://huggingface.co/opticsWolf/rapidocr-ppocrv5-onnx/resolve/d19f569c677b3b883276a901a2cefe1aaf0e36a6/ppocrv5_det_infer.onnx",
                size: 4_826_518,
                sha256: "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
            },
        ],
    },
    ModelSpec {
        id: "subocr_qota",
        name: "Qota-OCR: Korean + Chinese/Japanese/English",
        role: "subtitle_ocr",
        variant: "qota",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/qota/rec.onnx",
                url: "https://huggingface.co/atonlee/Qota-OCR/resolve/b3e644a61b307b55d82839016576cbee03670d58/onnx/model.onnx",
                size: 26_743_431,
                sha256: "27ccd15d20a753652273a49e36b75530477687738dd503edce5f4e2b819a4d36",
            },
            ModelFile {
                filename: "subtitle_ocr/qota/characters.json",
                url: "https://huggingface.co/atonlee/Qota-OCR/resolve/b3e644a61b307b55d82839016576cbee03670d58/preprocessor_config.json",
                size: 333_099,
                sha256: "fffcd60e1d556f2529efeb026797bbea269951c0f633812852c2aa33aa42e460",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv5-korean",
        name: "PP-OCRv5 Korean",
        role: "subtitle_ocr",
        variant: "ppocrv5-korean",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-korean/rec.onnx",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/korean/rec.onnx",
                size: 13_401_252,
                sha256: "322f140154c820fcb83c3d24cfe42c9ec70dd1a1834163306a7338136e4f1eaa",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-korean/characters.txt",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/korean/dict.txt",
                size: 47_451,
                sha256: "a88071c68c01707489baa79ebe0405b7beb5cca229f4fc94cc3ef992328802d7",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv5-chinese",
        name: "PP-OCRv5 Chinese + Japanese + English",
        role: "subtitle_ocr",
        variant: "ppocrv5-chinese",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-chinese/rec.onnx",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/chinese/rec.onnx",
                size: 84_468_836,
                sha256: "26fa4f47060f58e25962b9af6beaee05c8182b90e026c4ecc6db165d9dfdc38a",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-chinese/characters.txt",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/chinese/dict.txt",
                size: 74_012,
                sha256: "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv5-chinese-mobile",
        name: "PP-OCRv5 mobile Chinese + Japanese + English",
        role: "subtitle_ocr",
        variant: "ppocrv5-chinese-mobile",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-chinese-mobile/rec.onnx",
                url: "https://huggingface.co/opticsWolf/rapidocr-ppocrv5-onnx/resolve/d19f569c677b3b883276a901a2cefe1aaf0e36a6/ppocrv5_rec_infer.onnx",
                size: 16_534_782,
                sha256: "da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-chinese-mobile/characters.txt",
                url: "https://huggingface.co/opticsWolf/rapidocr-ppocrv5-onnx/resolve/d19f569c677b3b883276a901a2cefe1aaf0e36a6/ppocrv5_dict.txt",
                size: 92_395,
                sha256: "1ea29636956177e400af712d9782e7693f3fb25f98617bed10479d2965a836fd",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv4-japan",
        name: "PP-OCRv4 Japanese",
        role: "subtitle_ocr",
        variant: "ppocrv4-japan",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv4-japan/rec.onnx",
                url: "https://huggingface.co/cycloneboy/japan_PP-OCRv4_rec_infer/resolve/8b74c9c49566cda5dee25c719bb85890363f1d49/model.onnx",
                size: 9_735_983,
                sha256: "bb0f23444c059d27a615c1a426414240bbd02d3658900d0455e007dc47d3e4a4",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv4-japan/characters.txt",
                url: "https://huggingface.co/cycloneboy/japan_PP-OCRv4_rec_infer/resolve/8b74c9c49566cda5dee25c719bb85890363f1d49/japan_dict.txt",
                size: 21_731,
                sha256: "2a0842e81ef31d6a99d811a36fc12c33e37aa9406667ef1bd9b468f9108a66bf",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv5-english",
        name: "PP-OCRv5 English",
        role: "subtitle_ocr",
        variant: "ppocrv5-english",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-english/rec.onnx",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/english/rec.onnx",
                size: 7_830_888,
                sha256: "4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-english/characters.txt",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/english/dict.txt",
                size: 1_416,
                sha256: "e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv5-latin",
        name: "PP-OCRv5 Latin: French, German, Spanish...",
        role: "subtitle_ocr",
        variant: "ppocrv5-latin",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-latin/rec.onnx",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/latin/rec.onnx",
                size: 7_862_832,
                sha256: "614ffc2d6d3902d360fad7f1b0dd455ee45e877069d14c4e51a99dc4ef144409",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-latin/characters.txt",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/latin/dict.txt",
                size: 1_634,
                sha256: "3c0a8a79b612653c25f765271714f71281e4e955962c153e272b7b8c1d2b13ff",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv5-cyrillic",
        name: "PP-OCRv5 Cyrillic: Russian, Ukrainian...",
        role: "subtitle_ocr",
        variant: "ppocrv5-cyrillic",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-cyrillic/rec.onnx",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/eslav/rec.onnx",
                size: 7_870_092,
                sha256: "dc6bf0e855247decce214ba6dae5bc135fa0ad725a5918a7fcfb59fad6c9cdee",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-cyrillic/characters.txt",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/eslav/dict.txt",
                size: 1_663,
                sha256: "3e95f1581557162870cacdba5af91a4c6be2890710d395b0c3c7578e7ee5e6eb",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv5-arabic",
        name: "PP-OCRv5 Arabic",
        role: "subtitle_ocr",
        variant: "ppocrv5-arabic",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-arabic/rec.onnx",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/arabic/rec.onnx",
                size: 8_978_664,
                sha256: "7982d371612785238fd99080cff36354deaec84fdc6ff7da9c82af4243fa0c9a",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-arabic/characters.txt",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/arabic/dict.txt",
                size: 405,
                sha256: "637c27c88512c22089bef927b34ada08f748dc132ac70facd68d8202384c2726",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv5-greek",
        name: "PP-OCRv5 Greek",
        role: "subtitle_ocr",
        variant: "ppocrv5-greek",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-greek/rec.onnx",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/greek/rec.onnx",
                size: 7_791_200,
                sha256: "13373f736dbb229e96945fc41c2573403d91503b0775c7b7294839e0c5f3a7a3",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-greek/characters.txt",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/greek/dict.txt",
                size: 1_103,
                sha256: "31defc62c0c3ad3674a82da6192226a2ba98ef4ff014a7045cb88d59f9c3de31",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv5-thai",
        name: "PP-OCRv5 Thai",
        role: "subtitle_ocr",
        variant: "ppocrv5-thai",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-thai/rec.onnx",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/thai/rec.onnx",
                size: 7_873_480,
                sha256: "2b6e56b1872200349e227574c25aeb0e0f9af9b8356e9ff5f75ac543a535669a",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-thai/characters.txt",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/thai/dict.txt",
                size: 1_767,
                sha256: "57f5406f94bb6688fb7077f7be65f08bbd71cecf48c01ea26c522cb5c4836b7a",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv5-devanagari",
        name: "PP-OCRv5 Devanagari: Hindi, Marathi...",
        role: "subtitle_ocr",
        variant: "ppocrv5-devanagari",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-devanagari/rec.onnx",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/hindi/rec.onnx",
                size: 8_980_224,
                sha256: "43df175fa3c877fbf7bcc4e5bd1e203e24ec450cd3ea96c9e802c86e39a4d4cf",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-devanagari/characters.txt",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/hindi/dict.txt",
                size: 508,
                sha256: "b5f1be6d8bbff1a19fb96c5d4ca96a423380234bb7d2ce0e07b5838adb4d18ea",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv5-tamil",
        name: "PP-OCRv5 Tamil",
        role: "subtitle_ocr",
        variant: "ppocrv5-tamil",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-tamil/rec.onnx",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/tamil/rec.onnx",
                size: 8_970_084,
                sha256: "fba9a00af746c8f3ef4f091cf966880222cd7245a60f6a953670593630c0ca4f",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-tamil/characters.txt",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/tamil/dict.txt",
                size: 352,
                sha256: "e93e694814afd9ff1e918b6f4bb4267fb4c65a9344ee5d7464f9135b90c0a270",
            },
        ],
    },
    ModelSpec {
        id: "subocr_ppocrv5-telugu",
        name: "PP-OCRv5 Telugu",
        role: "subtitle_ocr",
        variant: "ppocrv5-telugu",
        description: "Reads picture subtitles (Settings > Subtitles).",
        files: &[
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-telugu/rec.onnx",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/telugu/rec.onnx",
                size: 8_976_064,
                sha256: "669946d9ad4de93e8d1b13f7e72c59cc2cc2de91bb24e22aad7503a6cc5757ee",
            },
            ModelFile {
                filename: "subtitle_ocr/ppocrv5-telugu/characters.txt",
                url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/telugu/dict.txt",
                size: 429,
                sha256: "ee9946a60d7701977474e89883694a4ca20eaa3868a23334bf7940dcd008f0f9",
            },
        ],
    },
];

/// Model ids of earlier Glossarion Rust builds, mapped to the current ones.
pub fn canonical_model_id(id: &str) -> &str {
    match id {
        "rtdetr_bubble_v1" => "rtdetr",
        "lama_manga_onnx" => "anime_onnx",
        "lama_inpaint_fp16" => "lama_onnx",
        other => other,
    }
}

pub fn model_spec(id: &str) -> Option<&'static ModelSpec> {
    let id = canonical_model_id(id);
    MANGA_MODEL_CATALOG.iter().find(|m| m.id == id)
}

/// The path of one file of a catalog model under the models folder.
pub fn model_file_path(data_dir: &Path, model_id: &str, index: usize) -> Option<PathBuf> {
    let spec = model_spec(model_id)?;
    spec.files.get(index).map(|f| manga_models_dir(data_dir).join(f.filename))
}

pub fn manga_models_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("models").join("manga")
}

fn file_present(path: &Path) -> bool {
    std::fs::metadata(path).map(|m| m.is_file() && m.len() > 0).unwrap_or(false)
}

/// Whether every file of a model is downloaded.
pub fn model_installed(data_dir: &Path, model_id: &str) -> bool {
    let Some(spec) = model_spec(model_id) else { return false };
    let dir = manga_models_dir(data_dir);
    spec.files.iter().all(|f| file_present(&dir.join(f.filename)))
}

fn spec_info(dir: &Path, spec: &ModelSpec) -> MangaModelInfo {
    let mut size_bytes = 0u64;
    let mut installed = true;
    for f in spec.files {
        match std::fs::metadata(dir.join(f.filename)) {
            Ok(m) if m.is_file() && m.len() > 0 => size_bytes += m.len(),
            _ => installed = false,
        }
    }
    let primary = &spec.files[0];
    let total = spec.total_bytes();
    MangaModelInfo {
        id: spec.id.into(),
        name: spec.name.into(),
        role: spec.role.into(),
        description: spec.description.into(),
        filename: primary.filename.into(),
        approx_mb: ((total + 512 * 1024) / (1024 * 1024)) as u32,
        url: primary.url.into(),
        installed,
        size_bytes,
        path: dir.join(primary.filename).to_string_lossy().into_owned(),
        variant: spec.variant.into(),
        total_bytes: total,
    }
}

/// List all on-demand Manga ONNX models and their local install status (0 MB until downloaded).
pub fn list_manga_models(data_dir: &Path) -> Vec<MangaModelInfo> {
    let dir = manga_models_dir(data_dir);
    MANGA_MODEL_CATALOG.iter().map(|s| spec_info(&dir, s)).collect()
}

/// Size of a model's missing files (a resumed `.part` file counts as not yet downloaded).
pub fn model_download_bytes(data_dir: &Path, model_id: &str) -> u64 {
    let Some(spec) = model_spec(model_id) else {
        return 0;
    };
    let dir = manga_models_dir(data_dir);
    spec.files
        .iter()
        .filter(|f| !file_present(&dir.join(f.filename)))
        .map(|f| f.size)
        .sum()
}

/// Download a specific on-demand Manga model (resumable `.part` files, size and SHA-256 checked,
/// renamed to the final name only when whole).
pub async fn download_manga_model(data_dir: &Path, model_id: &str) -> Result<MangaModelInfo> {
    let client = crate::manga_deps::download_client();
    let cancel = tokio_util::sync::CancellationToken::new();
    download_manga_model_with(&client, data_dir, model_id, &cancel, &mut |_| {}).await
}

/// [`download_manga_model`] with a cancel token and a progress callback (bytes of this model so far).
pub async fn download_manga_model_with(
    client: &reqwest::Client,
    data_dir: &Path,
    model_id: &str,
    cancel: &tokio_util::sync::CancellationToken,
    on_bytes: &mut (dyn FnMut(u64) + Send),
) -> Result<MangaModelInfo> {
    let spec = model_spec(model_id).ok_or_else(|| anyhow!("Unknown manga model '{model_id}'"))?;
    let dir = manga_models_dir(data_dir);
    std::fs::create_dir_all(&dir)?;
    let mut done_before: u64 = 0;
    for file in spec.files {
        let final_path = dir.join(file.filename);
        if file_present(&final_path) {
            continue;
        }
        let base = done_before;
        let size = (file.size > 0).then_some(file.size);
        let sha = (!file.sha256.is_empty()).then_some(file.sha256);
        crate::manga_deps::download_verified(client, file.url, &final_path, size, sha, cancel, &mut |n| on_bytes(base + n))
            .await?;
        done_before += file.size;
    }
    Ok(spec_info(&dir, spec))
}

/// Delete a downloaded on-demand Manga model to reclaim disk space.
pub fn delete_manga_model(data_dir: &Path, model_id: &str) -> Result<bool> {
    let spec = model_spec(model_id).ok_or_else(|| anyhow!("Unknown manga model '{model_id}'"))?;
    let dir = manga_models_dir(data_dir);
    let mut removed = false;
    for f in spec.files {
        let path = dir.join(f.filename);
        if path.is_file() {
            std::fs::remove_file(&path)?;
            removed = true;
        }
    }
    Ok(removed)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MangaBubble {
    #[serde(rename = "box", default, skip_serializing_if = "Option::is_none")]
    pub box_norm: Option<[f32; 4]>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub speaker: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    pub translation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MangaPageTranslation {
    pub text: String,
    #[serde(default)]
    pub bubbles: Vec<MangaBubble>,
}

fn is_supported_image_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|s| matches!(s.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif"))
        .unwrap_or(false)
}

fn is_archive_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|s| matches!(s.to_ascii_lowercase().as_str(), "cbz" | "zip"))
        .unwrap_or(false)
}

/// Split a filename into alternating text & numeric chunks so `page_2.png` sorts before `page_10.png`.
pub fn natural_sort_key(name: &str) -> Vec<(u8, u64, String)> {
    let mut parts = Vec::new();
    let mut chars = name.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_ascii_digit() {
            let mut num_str = String::new();
            while let Some(&d) = chars.peek() {
                if d.is_ascii_digit() {
                    num_str.push(d);
                    chars.next();
                } else {
                    break;
                }
            }
            let n = num_str.parse::<u64>().unwrap_or(u64::MAX);
            parts.push((1u8, n, num_str));
        } else {
            let mut txt = String::new();
            while let Some(&t) = chars.peek() {
                if !t.is_ascii_digit() {
                    txt.push(t.to_ascii_lowercase());
                    chars.next();
                } else {
                    break;
                }
            }
            parts.push((0u8, 0, txt));
        }
    }
    parts
}

/// Safely unpack image pages from a `.cbz` / `.zip` archive into `<parent>/<stem>_pages/`.
pub fn extract_manga_archive(archive_path: &Path) -> Result<PathBuf> {
    let stem = archive_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("manga");
    let out_dir = archive_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{stem}_pages"));
    std::fs::create_dir_all(&out_dir)?;

    let file = std::fs::File::open(archive_path)?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut extracted_any = false;

    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let Some(enclosed) = entry.enclosed_name().map(|p| p.to_path_buf()) else {
            continue; // Reject zip-slip paths
        };
        let path_str = enclosed.to_string_lossy();
        if path_str.contains("__MACOSX") {
            continue;
        }
        let Some(fname) = enclosed.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.starts_with('.') || !is_supported_image_ext(&enclosed) {
            continue;
        }
        // Flatten subfolder hierarchy safely while keeping relative order prefix when nested
        let safe_name = enclosed
            .components()
            .filter_map(|c| match c {
                std::path::Component::Normal(os) => Some(os.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("_");
        let dest = out_dir.join(safe_name);
        if !dest.is_file() {
            let mut out = std::fs::File::create(&dest)?;
            std::io::copy(&mut entry, &mut out)?;
        }
        extracted_any = true;
    }

    if !extracted_any {
        return Err(anyhow!(
            "No supported manga images (.png/.jpg/.webp/.bmp/.gif) found inside {}",
            archive_path.display()
        ));
    }
    Ok(out_dir)
}

pub fn discover_manga_pages(folder: &Path) -> Result<Vec<PathBuf>> {
    let mut pages = Vec::new();
    if folder.is_file() {
        if is_archive_ext(folder) {
            let unpacked = extract_manga_archive(folder)?;
            return discover_manga_pages(&unpacked);
        }
        if is_supported_image_ext(folder) {
            pages.push(folder.to_path_buf());
        }
        return Ok(pages);
    }
    walk_manga_folder(folder, &mut pages);
    Ok(pages)
}

/// Subfolders a folder import never enters: PySide6's `_add_folder` / drop list (`*_translated`,
/// `glossary`, `ocr text`, `mangaglossary_backup`, `__macosx`) plus Glossarion Rust's own output
/// folder (`translated/`, where the translated pages and the debug images go).
fn skipped_manga_subfolder(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.ends_with("_translated")
        || matches!(lower.as_str(), "translated" | "glossary" | "ocr text" | "mangaglossary_backup" | "__macosx")
}

/// PySide6's `_add_folder`: `os.walk` the folder top-down (links to folders are not followed), the
/// files of each folder in natural order before its subfolders (also in natural order). Images are
/// pages; every `.cbz` / `.zip` archive is unpacked where it appears and its pages added (an archive
/// that cannot be read is skipped, as PySide6 logs and skips it). The `<stem>_pages` folder an archive
/// is unpacked into is not walked again.
fn walk_manga_folder(dir: &Path, pages: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<PathBuf> = Vec::new();
    let mut dirs: Vec<PathBuf> = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        match e.file_type() {
            Ok(t) if t.is_dir() => dirs.push(p),
            _ if p.is_file() => files.push(p),
            _ => {}
        }
    }
    let by_name = |a: &PathBuf, b: &PathBuf| {
        natural_sort_key(&a.file_name().unwrap_or_default().to_string_lossy())
            .cmp(&natural_sort_key(&b.file_name().unwrap_or_default().to_string_lossy()))
    };
    files.sort_by(by_name);
    dirs.sort_by(by_name);
    let mut unpack_dirs: Vec<String> = Vec::new();
    for f in files {
        if is_supported_image_ext(&f) {
            pages.push(f);
        } else if is_archive_ext(&f) {
            if let Some(stem) = f.file_stem() {
                unpack_dirs.push(format!("{}_pages", stem.to_string_lossy()).to_lowercase());
            }
            if let Ok(unpacked) = extract_manga_archive(&f) {
                if let Ok(found) = discover_manga_pages(&unpacked) {
                    pages.extend(found);
                }
            }
        }
    }
    for d in dirs {
        let name = d.file_name().unwrap_or_default().to_string_lossy().into_owned();
        if skipped_manga_subfolder(&name) || unpack_dirs.contains(&name.to_lowercase()) {
            continue;
        }
        walk_manga_folder(&d, pages);
    }
}

/// The pages of several inputs, in the given order (the Manga Studio's image list): image files are
/// taken as they are, folders and archives are expanded. A page listed twice is kept once.
pub fn discover_manga_inputs(inputs: &[String]) -> Result<Vec<PathBuf>> {
    let mut out: Vec<PathBuf> = Vec::new();
    for input in inputs {
        let p = Path::new(input.trim());
        if input.trim().is_empty() {
            continue;
        }
        let found = if p.is_file() && is_supported_image_ext(p) {
            vec![p.to_path_buf()]
        } else {
            discover_manga_pages(p)?
        };
        for f in found {
            if !out.contains(&f) {
                out.push(f);
            }
        }
    }
    Ok(out)
}

pub fn page_translation_txt_path(page_path: &Path) -> PathBuf {
    let name = page_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "page".into());
    page_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("translated")
        .join(format!("{name}.txt"))
}

pub fn page_translation_json_path(page_path: &Path) -> PathBuf {
    let name = page_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "page".into());
    page_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("translated")
        .join(format!("{name}.json"))
}

pub fn read_page_translation(page_path: &Path) -> (Option<String>, Vec<MangaBubble>) {
    let txt_path = page_translation_txt_path(page_path);
    let json_path = page_translation_json_path(page_path);
    let text = std::fs::read_to_string(&txt_path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let bubbles: Vec<MangaBubble> = std::fs::read_to_string(&json_path)
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<MangaBubble>>(&s).ok())
        .unwrap_or_default();
    (text, bubbles)
}

pub fn save_page_translation(
    page_path: &Path,
    text: &str,
    bubbles: Option<&[MangaBubble]>,
) -> Result<()> {
    let txt_path = page_translation_txt_path(page_path);
    if let Some(parent) = txt_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&txt_path, text)?;
    if let Some(b) = bubbles {
        if !b.is_empty() {
            let json_path = page_translation_json_path(page_path);
            let _ = std::fs::write(&json_path, serde_json::to_string_pretty(b)?);
        }
    }
    Ok(())
}

/// Parse Vision-LLM output that may be structured JSON (`{"bubbles":[...]}` or `[...]`)
/// or plain numbered dialogue text into `(display_text, bubbles)`.
pub fn parse_manga_translation_output(raw: &str) -> MangaPageTranslation {
    let cleaned = strip_thinking_tags(raw).trim().to_string();
    let candidate = if let Some(start) = cleaned.find("```") {
        let rest = &cleaned[start + 3..];
        let body = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest)
            .trim_start();
        if let Some(end) = body.find("```") {
            body[..end].trim()
        } else {
            cleaned.as_str()
        }
    } else {
        cleaned.as_str()
    };

    let parsed_bubbles: Option<Vec<MangaBubble>> = serde_json::from_str::<Value>(candidate)
        .ok()
        .and_then(|v| {
            let arr = if let Some(a) = v.as_array() {
                Some(a)
            } else {
                v.get("bubbles").and_then(|b| b.as_array())
            }?;
            let mut out = Vec::new();
            for item in arr {
                let translation = item
                    .get("translation")
                    .or_else(|| item.get("text"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if translation.is_empty() {
                    continue;
                }
                let speaker = item
                    .get("speaker")
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let source = item
                    .get("source")
                    .or_else(|| item.get("original"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let box_norm = item.get("box").and_then(|b| b.as_array()).and_then(|a| {
                    if a.len() == 4 {
                        Some([
                            a[0].as_f64()? as f32,
                            a[1].as_f64()? as f32,
                            a[2].as_f64()? as f32,
                            a[3].as_f64()? as f32,
                        ])
                    } else {
                        None
                    }
                });
                out.push(MangaBubble {
                    box_norm,
                    speaker,
                    source,
                    translation,
                });
            }
            if out.is_empty() {
                None
            } else {
                Some(out)
            }
        });

    if let Some(bubbles) = parsed_bubbles {
        let mut lines = Vec::with_capacity(bubbles.len());
        for (idx, b) in bubbles.iter().enumerate() {
            if !b.speaker.is_empty() {
                lines.push(format!("{}. [{}] {}", idx + 1, b.speaker, b.translation));
            } else {
                lines.push(format!("{}. {}", idx + 1, b.translation));
            }
        }
        return MangaPageTranslation {
            text: lines.join("\n"),
            bubbles,
        };
    }

    MangaPageTranslation {
        text: cleaned,
        bubbles: Vec::new(),
    }
}

pub fn build_manga_html_export(pages: &[PathBuf]) -> String {
    let mut combined = String::from(
        "<!DOCTYPE html><html><head><meta charset=\"utf-8\"/><title>Manga Translation</title>\
        <style>body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:24px}\
        .page{display:grid;grid-template-columns:minmax(280px,1fr) 1fr;gap:20px;margin-bottom:32px;background:#1a1a22;border-radius:12px;padding:16px}\
        .page img{max-width:100%;height:auto;border-radius:8px;display:block}\
        .page pre{white-space:pre-wrap;word-break:break-word;font:14px/1.6 system-ui,sans-serif;margin:0}</style></head><body>\n",
    );
    for page in pages {
        let name = page
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let (tr_opt, _) = read_page_translation(page);
        let tr = tr_opt.unwrap_or_default();
        let rel_img = format!("../{name}");
        combined.push_str(&format!(
            "<section class=\"page\"><div><h3>{}</h3><img src=\"{}\" alt=\"{}\"/></div><div><h3>Translation</h3><pre>{}</pre></div></section>\n",
            name.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;"),
            rel_img.replace('"', "&quot;"),
            name.replace('"', "&quot;"),
            tr.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
        ));
    }
    combined.push_str("</body></html>\n");
    combined
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn natural_sort_orders_manga_pages_numerically() {
        let mut names = vec!["page_10.png", "page_2.png", "page_1.png", "ch10_p2.jpg", "ch2_p10.jpg", "ch2_p2.jpg"];
        names.sort_by(|a, b| natural_sort_key(a).cmp(&natural_sort_key(b)));
        assert_eq!(
            names,
            vec!["ch2_p2.jpg", "ch2_p10.jpg", "ch10_p2.jpg", "page_1.png", "page_2.png", "page_10.png"]
        );
    }

    #[test]
    fn discovers_and_unpacks_cbz_archives_safely_in_natural_order() {
        let tmp = tempfile::tempdir().unwrap();
        let cbz_path = tmp.path().join("vol01.cbz");
        {
            let file = std::fs::File::create(&cbz_path).unwrap();
            let mut zw = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default();
            for (entry_name, bytes) in [
                ("ch1/page_10.png", b"png10".as_slice()),
                ("ch1/page_2.png", b"png2".as_slice()),
                ("ch1/page_1.png", b"png1".as_slice()),
                ("__MACOSX/ch1/._page_1.png", b"junk".as_slice()),
                ("ch1/.DS_Store", b"junk".as_slice()),
                ("../escape.png", b"evil".as_slice()),
                ("ch1/readme.txt", b"ignored".as_slice()),
            ] {
                zw.start_file(entry_name, opts).unwrap();
                zw.write_all(bytes).unwrap();
            }
            zw.finish().unwrap();
        }

        let pages = discover_manga_pages(&cbz_path).unwrap();
        let names: Vec<String> = pages
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec!["ch1_page_1.png", "ch1_page_2.png", "ch1_page_10.png"]
        );
        assert!(
            !tmp.path().join("escape.png").exists(),
            "zip-slip entry must never escape extraction folder"
        );
    }

    #[test]
    fn parses_structured_fenced_and_plain_manga_outputs() {
        let raw_fenced = "<think>reading bubbles right to left</think>\n```json\n{\"bubbles\":[{\"speaker\":\"Hero\",\"source\":\"行くぞ！\",\"translation\":\"Let's go!\",\"box\":[10,20,200,80]},{\"translation\":\"Wait for me!\"}]}\n```";
        let parsed = parse_manga_translation_output(raw_fenced);
        assert_eq!(parsed.bubbles.len(), 2);
        assert_eq!(parsed.bubbles[0].speaker, "Hero");
        assert_eq!(parsed.bubbles[0].source, "行くぞ！");
        assert_eq!(parsed.bubbles[0].box_norm, Some([10.0, 20.0, 200.0, 80.0]));
        assert_eq!(parsed.text, "1. [Hero] Let's go!\n2. Wait for me!");

        let raw_plain = "1. Watch out!\n2. Too late!";
        let plain = parse_manga_translation_output(raw_plain);
        assert!(plain.bubbles.is_empty());
        assert_eq!(plain.text, "1. Watch out!\n2. Too late!");
    }

    #[test]
    fn saves_reads_and_exports_manga_translations_to_html() {
        let tmp = tempfile::tempdir().unwrap();
        let p1 = tmp.path().join("01.png");
        let p2 = tmp.path().join("02.png");
        std::fs::write(&p1, b"fake-png-1").unwrap();
        std::fs::write(&p2, b"fake-png-2").unwrap();

        let bubbles = vec![MangaBubble {
            box_norm: None,
            speaker: "Rin".into(),
            source: "すごい！".into(),
            translation: "Amazing <wow> & cool!".into(),
        }];
        save_page_translation(&p1, "1. [Rin] Amazing <wow> & cool!", Some(&bubbles)).unwrap();

        let (read_txt, read_bubbles) = read_page_translation(&p1);
        assert_eq!(read_txt.as_deref(), Some("1. [Rin] Amazing <wow> & cool!"));
        assert_eq!(read_bubbles, bubbles);

        let (empty_txt, empty_bubbles) = read_page_translation(&p2);
        assert!(empty_txt.is_none());
        assert!(empty_bubbles.is_empty());

        let html = build_manga_html_export(&[p1, p2]);
        assert!(html.contains("src=\"../01.png\""));
        assert!(html.contains("Amazing &lt;wow&gt; &amp; cool!"));
        assert!(html.contains("src=\"../02.png\""));
    }


    #[test]
    fn lists_and_deletes_on_demand_manga_models_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let initial = list_manga_models(tmp.path());
        assert_eq!(initial.len(), MANGA_MODEL_CATALOG.len());
        assert!(initial.iter().all(|m| !m.installed && m.size_bytes == 0));

        let dir = manga_models_dir(tmp.path());
        std::fs::create_dir_all(&dir).unwrap();
        // the full detector keeps the file name of earlier builds
        let model_file = dir.join("rtdetr_bubble_v1.onnx");
        std::fs::write(&model_file, b"onnx-stub-bytes").unwrap();

        let after = list_manga_models(tmp.path());
        let det = after.iter().find(|m| m.id == "rtdetr").unwrap();
        assert!(det.installed);
        assert_eq!(det.size_bytes, 15);
        assert!(model_installed(tmp.path(), "rtdetr_bubble_v1"), "old ids still resolve");

        // MangaOCR is only installed when all three files are there
        std::fs::write(dir.join("manga_ocr_encoder.onnx"), b"e").unwrap();
        std::fs::write(dir.join("manga_ocr_decoder.onnx"), b"d").unwrap();
        let ocr = list_manga_models(tmp.path()).into_iter().find(|m| m.id == "manga_ocr_onnx").unwrap();
        assert!(!ocr.installed);
        std::fs::write(dir.join("manga_ocr_vocab.txt"), b"v").unwrap();
        let ocr = list_manga_models(tmp.path()).into_iter().find(|m| m.id == "manga_ocr_onnx").unwrap();
        assert!(ocr.installed);
        assert_eq!(ocr.size_bytes, 3);
        assert!(delete_manga_model(tmp.path(), "manga_ocr_onnx").unwrap());
        assert!(!dir.join("manga_ocr_vocab.txt").exists());

        assert!(delete_manga_model(tmp.path(), "rtdetr").unwrap());
        assert!(!model_file.exists());
        assert!(!delete_manga_model(tmp.path(), "rtdetr").unwrap());
    }

    #[test]
    fn every_catalog_file_has_a_pinned_size_and_sha256() {
        let mut names = std::collections::HashSet::new();
        let mut ids = std::collections::HashSet::new();
        for spec in MANGA_MODEL_CATALOG {
            assert!(ids.insert(spec.id), "duplicate id {}", spec.id);
            assert!(!spec.files.is_empty(), "{} has no files", spec.id);
            assert!(matches!(spec.role, "detector" | "inpaint" | "ocr" | "subtitle_ocr"), "{}: role {}", spec.id, spec.role);
            for f in spec.files {
                assert!(f.size > 0, "{}: {} has no size", spec.id, f.filename);
                assert_eq!(f.sha256.len(), 64, "{}: {} has no sha256", spec.id, f.filename);
                assert!(f.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
                // Hugging Face at a pinned revision, a GitHub release asset (OnnxTR publishes its
                // exports only there; release assets are immutable once published), or this repo's
                // TorchScript runner release (exports made by build-rust.yml)
                let torchscript = f.filename.ends_with(".torchscript");
                if torchscript {
                    assert!(f.url == crate::torch_runner::release_url(f.filename), "{}", f.url);
                } else {
                    assert!(
                        f.url.starts_with("https://huggingface.co/")
                            || (f.url.starts_with("https://github.com/") && f.url.contains("/releases/download/")),
                        "{}",
                        f.url
                    );
                }
                assert_eq!(torchscript, spec.id.starts_with("yolo_"), "{}", spec.id);
                assert!(names.insert(f.filename), "two models share the file {}", f.filename);
            }
        }
    }

    #[test]
    fn variant_ids_match_pyside6() {
        // PySide6: manga_settings_dialog.rtdetr_onnx_variants / bubble_detector.RTDETR_ONNX_FILENAMES
        let detectors: Vec<&str> =
            MANGA_MODEL_CATALOG.iter().filter(|s| s.role == "detector").map(|s| s.variant).collect();
        // ... and manga_settings_dialog.detector_models' YOLOv8 repos (the bubble_model_path values)
        assert_eq!(
            detectors,
            vec![
                "detector.onnx",
                "detector_int8.onnx",
                "detector-v4-s_int8.onnx",
                "ogkalu/comic-speech-bubble-detector-yolov8m",
                "ogkalu/comic-text-segmenter-yolov8m",
                "ogkalu/manga-text-detector-yolov8s",
            ]
        );
        // PySide6: manga_models.REGISTRY inpainter selectors
        let inpainters: Vec<&str> =
            MANGA_MODEL_CATALOG.iter().filter(|s| s.role == "inpaint").map(|s| s.variant).collect();
        assert_eq!(inpainters, vec!["anime_onnx", "lama_onnx", "aot_onnx"]);
        // PySide6 OCR provider values
        for (id, provider) in [
            ("manga_ocr_onnx", "manga-ocr"),
            ("hayai_ocr", "hayai-ocr"),
            ("ppocr_manga_det", "rapidocr"),
            ("ppocr_manga_rec", "rapidocr"),
            ("ppocr_korean_rec", "rapidocr"),
            ("ppocr_builtin", "rapidocr"),
            ("doctr_onnx", "doctr"),
            ("qota_ocr", "qota-ocr"),
            ("paddleocr_vl", "paddleocr-vl"),
        ] {
            assert_eq!(model_spec(id).unwrap().variant, provider);
        }
        // the ids are PySide6's registry keys
        for id in ["rtdetr", "rtdetr_int8", "rtdetr_v4_s_int8", "anime_onnx", "lama_onnx", "aot_onnx", "ppocr_manga_det", "ppocr_manga_rec", "ppocr_korean_rec"] {
            assert!(model_spec(id).is_some(), "{id} missing");
        }
        assert_eq!(model_spec("hayai_ocr").unwrap().files.len(), 3);
        // PP-OCRv6 manga: PySide6's pinned v0.2 files (manga_models.py sizes and SHA-256)
        let pins: Vec<(u64, &str)> = ["ppocr_manga_det", "ppocr_manga_rec"]
            .iter()
            .flat_map(|id| model_spec(id).unwrap().files.iter().map(|f| (f.size, f.sha256)))
            .collect();
        assert_eq!(
            pins,
            vec![
                (1_816_958, "97c434ae8deaad83513fb132b605d5085a3af8ffac2cb15e2aa096815c206172"),
                (21_167_540, "de12c84c63e62c80339e882e675983d886670dcb6f0147e1ed041afd6fa81888"),
                (74_947, "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d"),
            ]
        );
    }

    #[test]
    fn inputs_keep_their_order_and_expand_folders() {
        let tmp = tempfile::tempdir().unwrap();
        let a = tmp.path().join("b.png");
        let b = tmp.path().join("a.bmp");
        std::fs::write(&a, b"1").unwrap();
        std::fs::write(&b, b"2").unwrap();
        let sub = tmp.path().join("ch");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("p2.jpg"), b"3").unwrap();
        std::fs::write(sub.join("p10.jpg"), b"4").unwrap();
        let pages = discover_manga_inputs(&[
            a.to_string_lossy().into_owned(),
            b.to_string_lossy().into_owned(),
            sub.to_string_lossy().into_owned(),
            a.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let names: Vec<String> = pages.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, vec!["b.png", "a.bmp", "p2.jpg", "p10.jpg"]);
    }

    #[test]
    fn folder_import_walks_subfolders_like_pyside6() {
        // PySide6 `_add_folder`: os.walk, files before subfolders, both in natural order, output and
        // glossary folders skipped, every CBZ unpacked where it appears.
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("book");
        let write = |rel: &str| {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        };
        write("p2.png");
        write("p10.png");
        write("notes.txt");
        write("ch10/a.jpg");
        write("ch2/b.webp");
        write("ch2/deeper/c.png");
        write("translated/p2.png");
        write("translated/debug/p2_mask.png");
        write("ch2_translated/x.png");
        write("Glossary/g.png");
        write("OCR Text/o.png");
        write("__MACOSX/m.png");
        {
            std::fs::create_dir_all(root.join("ch3")).unwrap();
            let file = std::fs::File::create(root.join("ch3").join("vol.cbz")).unwrap();
            let mut zw = zip::ZipWriter::new(file);
            for name in ["q10.png", "q2.png"] {
                zw.start_file(name, zip::write::SimpleFileOptions::default()).unwrap();
                zw.write_all(b"png").unwrap();
            }
            zw.finish().unwrap();
        }
        let rel = |pages: &[PathBuf]| -> Vec<String> {
            pages
                .iter()
                .map(|p| p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/"))
                .collect()
        };
        let want = vec![
            "p2.png",
            "p10.png",
            "ch2/b.webp",
            "ch2/deeper/c.png",
            "ch3/vol_pages/q2.png",
            "ch3/vol_pages/q10.png",
            "ch10/a.jpg",
        ];
        assert_eq!(rel(&discover_manga_pages(&root).unwrap()), want);
        // a second import does not walk the unpacked archive folder again
        assert_eq!(rel(&discover_manga_pages(&root).unwrap()), want);
        // the Manga Studio list expands folders the same way
        let listed = discover_manga_inputs(&[root.to_string_lossy().into_owned()]).unwrap();
        assert_eq!(rel(&listed), want);
    }
}
