#!/usr/bin/env python3
"""
Inferência em tempo real com modelo Keras e webcam.

Abre e configura a webcam primeiro (vídeo estável), depois carrega o modelo
em segundo plano enquanto a imagem segue ao vivo; em seguida exibe rótulos,
confiança, FPS e permite salvar screenshots com a tecla 's'. Encerra com 'q' ou ESC.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Antes de importar TensorFlow: esconde INFO no terminal (ex.: oneDNN).
# 0=tudo, 1=sem INFO, 2=sem INFO+WARNING, 3=só FATAL.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

# TensorFlow 2.16+ usa Keras 3; muitos .h5 antigos só carregam com a API Keras 2 (pacote tf-keras).
try:
    import tf_keras as keras  # type: ignore[import-not-found]
except ImportError:
    try:
        from tensorflow import keras
    except ImportError as exc:  # pragma: no cover
        print(
            "Erro: TensorFlow não está instalado.\n"
            "Instale com: pip install -r requirements.txt",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc


def _patch_keras_load_depthwise_groups() -> None:
    """
    Modelos (ex. MobileNet) salvos com Keras mais novo podem serializar
    ``groups`` em DepthwiseConv2D; versões do TensorFlow que rejeitam esse
    argumento falham ao deserializar. Remove ``groups`` antes do __init__ real.
    """
    try:
        Layer = keras.layers.DepthwiseConv2D
    except AttributeError:
        return
    _orig_init = Layer.__init__

    def _init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs.pop("groups", None)
        return _orig_init(self, *args, **kwargs)

    Layer.__init__ = _init  # type: ignore[method-assign]


_patch_keras_load_depthwise_groups()


# ---------------------------------------------------------------------------
# Configuração (ajuste os caminhos se precisar)
# ---------------------------------------------------------------------------

CAMERA_INDEX: int = 0
# Resolução solicitada à webcam (ajuste se a câmera não suportar).
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480
# Lê e descarta frames após abrir (primeiros frames costumam vir ruins ou atrasados).
CAMERA_WARMUP_FRAMES: int = 24
# Se a imagem piorar com MJPEG nesta câmera, defina False.
CAMERA_TRY_MJPG: bool = True
# Espelho horizontal (efeito “selfie”, mais natural para o usuário).
MIRROR_WEBCAM: bool = True
# Com rosto detectado, a inferência usa um recorte quadrado ao redor do rosto
# (melhor para modelos treinados em faces). Se False, sempre usa o quadro inteiro.
INFER_ON_FACE_CROP: bool = True
# Expansão do retângulo do rosto ao montar o recorte (0.35 = +35 % de margem).
FACE_CROP_MARGIN: float = 0.35
# Tamanho do texto principal sobre o rosto (OpenCV font scale).
FACE_LABEL_FONT_SCALE: float = 1.15
FACE_RECT_COLOR: Tuple[int, int, int] = (64, 200, 255)  # BGR (laranja claro)
SCREENSHOT_DIR: Path = Path("screenshots")
# Ordem de busca do arquivo de modelo
MODEL_CANDIDATES: Tuple[Path, ...] = (
    Path("converted_keras/model.keras"),
    Path("converted_keras/model.h5"),
)
# Se os nomes acima não existirem, procura qualquer *.keras ou *.h5 nesta pasta.
MODEL_SEARCH_DIR: Path = Path("converted_keras")
LABELS_FILE: Path = Path("converted_keras/labels.txt")


# ---------------------------------------------------------------------------
# Modelo e rótulos
# ---------------------------------------------------------------------------


def resolve_model_path(
    candidates: Sequence[Path],
    fallback_dir: Optional[Path] = None,
) -> Optional[Path]:
    """
    Retorna o caminho do modelo: primeiro entre `candidates`, senão qualquer
    arquivo .keras ou .h5 em `fallback_dir` (ordem alfabética).

    Args:
        candidates: Arquivos preferidos (ex.: model.keras, model.h5).
        fallback_dir: Pasta para buscar outros nomes (ex.: meu_modelo.keras).

    Returns:
        Caminho absoluto do modelo ou None se nenhum existir.
    """
    for path in candidates:
        resolved = path.resolve()
        if resolved.is_file():
            return resolved

    if fallback_dir is None:
        return None

    directory = fallback_dir.resolve()
    if not directory.is_dir():
        return None

    found = sorted(directory.glob("*.keras")) + sorted(directory.glob("*.h5"))
    if not found:
        return None

    chosen = found[0]
    if len(found) > 1:
        listing = ", ".join(p.name for p in found)
        print(
            f"Aviso: varios modelos em {directory} ({listing}).\n"
            f"Usando: {chosen.name}",
            file=sys.stderr,
        )
    return chosen.resolve()


def load_labels(path: Path) -> Tuple[List[str], bool]:
    """
    Lê labels.txt no formato 'índice nome' (ex.: '0 gato').

    Args:
        path: Arquivo de rótulos.

    Returns:
        Tupla (lista de nomes indexados pelo ID da classe, arquivo_existia).
        Se o arquivo não existir, retorna lista vazia e False.
    """
    if not path.is_file():
        return [], False

    text = path.read_text(encoding="utf-8", errors="replace")
    pairs: List[Tuple[int, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        name = parts[1].strip()
        pairs.append((idx, name))

    if not pairs:
        return [], True

    pairs.sort(key=lambda x: x[0])
    max_idx = max(i for i, _ in pairs)
    labels = [f"classe_{i}" for i in range(max_idx + 1)]
    for idx, name in pairs:
        if idx >= 0:
            while len(labels) <= idx:
                labels.append(f"classe_{len(labels)}")
            labels[idx] = name

    return labels, True


def get_model_input_hw(model: keras.Model) -> Tuple[int, int]:
    """
    Obtém altura e largura esperadas pelo modelo (NHWC).

    Returns:
        (height, width) para redimensionar o frame BGR.
    """
    shape = model.input_shape
    if shape is None:
        raise ValueError("O modelo não define input_shape.")

    # Formato comum: (None, H, W, C) ou (None, H, W)
    if len(shape) == 4:
        _, h, w, _ = shape
    elif len(shape) == 3:
        _, h, w = shape
    else:
        raise ValueError(f"input_shape não suportado: {shape}")

    if h is None or w is None:
        raise ValueError("Altura/largura do modelo são None; defina dimensões fixas no modelo.")
    return int(h), int(w)


def preprocess_frame(
    frame_bgr: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """
    Converte BGR -> RGB, redimensiona e normaliza para [0, 1].

    Aceita o quadro inteiro ou qualquer recorte BGR (ex.: ROI do rosto).
    Se o treino usou outro pré-processamento (ex.: ImageNet mean), ajuste aqui.
    """
    if frame_bgr.size == 0 or frame_bgr.shape[0] < 2 or frame_bgr.shape[1] < 2:
        raise ValueError("Recorte vazio ou muito pequeno para preprocessamento.")
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    batch = resized.astype(np.float32) / 255.0
    return np.expand_dims(batch, axis=0)


@dataclass
class PredictionTop:
    """Resultado da predição para exibição."""

    class_id: int
    label: str
    confidence: float


def predict_top_k(
    model: keras.Model,
    batch: np.ndarray,
    labels: List[str],
    k: int = 3,
) -> List[PredictionTop]:
    """Executa inferência e retorna as k maiores probabilidades."""
    probs = model.predict(batch, verbose=0)[0]
    k = min(k, len(probs))
    top_indices = np.argsort(probs)[-k:][::-1]
    out: List[PredictionTop] = []
    for i in top_indices:
        cid = int(i)
        name = labels[cid] if cid < len(labels) else f"classe_{cid}"
        out.append(PredictionTop(class_id=cid, label=name, confidence=float(probs[cid])))
    return out


# ---------------------------------------------------------------------------
# Detecção de rosto (Haar, sem dependências extras)
# ---------------------------------------------------------------------------

_face_cascade: Optional[cv2.CascadeClassifier] = None
_face_cascade_unavailable: bool = False


def _get_face_cascade() -> Optional[cv2.CascadeClassifier]:
    global _face_cascade, _face_cascade_unavailable
    if _face_cascade_unavailable:
        return None
    if _face_cascade is not None:
        return _face_cascade
    path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    cc = cv2.CascadeClassifier(path)
    if cc.empty():
        _face_cascade_unavailable = True
        print(
            "Aviso: não foi possível carregar o classificador Haar de rostos; "
            "retângulo e recorte facial desativados.",
            file=sys.stderr,
        )
        return None
    _face_cascade = cc
    return _face_cascade


def square_face_roi_bgr(
    frame_bgr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    margin: float = FACE_CROP_MARGIN,
) -> np.ndarray:
    """Recorte quadrado centrado no rosto, com margem relativa ao maior lado."""
    fh, fw = frame_bgr.shape[:2]
    cx = x + w * 0.5
    cy = y + h * 0.5
    side = int(max(w, h) * (1.0 + max(0.0, margin)))
    side = max(side, 1)
    half = side // 2
    x0 = int(round(cx - half))
    y0 = int(round(cy - half))
    x0 = max(0, min(x0, fw - 1))
    y0 = max(0, min(y0, fh - 1))
    x1 = min(fw, x0 + side)
    y1 = min(fh, y0 + side)
    if x1 <= x0 + 1 or y1 <= y0 + 1:
        return frame_bgr
    return frame_bgr[y0:y1, x0:x1]


def detect_largest_face(
    gray: np.ndarray,
    cascade: cv2.CascadeClassifier,
    min_side: int = 72,
) -> Optional[Tuple[int, int, int, int]]:
    """Retorna (x, y, w, h) do maior rosto ou None."""
    h, w = gray.shape[:2]
    min_sz = max(min_side, min(w, h) // 14)
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=5,
        flags=cv2.CASCADE_SCALE_IMAGE,
        minSize=(min_sz, min_sz),
    )
    if len(faces) == 0:
        return None
    best = max(faces, key=lambda r: int(r[2]) * int(r[3]))
    return int(best[0]), int(best[1]), int(best[2]), int(best[3])


def _draw_text_outline(
    frame: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_scale: float,
    color: Tuple[int, int, int],
    thickness: int,
) -> None:
    """Texto com contorno escuro para leitura sobre qualquer fundo."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-2, -2), (-2, 2), (2, -2), (2, 2)):
        cv2.putText(
            frame,
            text,
            (org[0] + dx, org[1] + dy),
            font,
            font_scale,
            (0, 0, 0),
            thickness + 3,
            cv2.LINE_AA,
        )
    cv2.putText(frame, text, org, font, font_scale, color, thickness, cv2.LINE_AA)


def draw_face_box_and_label(
    frame: np.ndarray,
    face_rect: Optional[Tuple[int, int, int, int]],
    top_prediction: Optional[PredictionTop],
) -> None:
    """Retângulo no rosto e rótulo principal grande (classe + confiança)."""
    if face_rect is None:
        return
    x, y, w, h = face_rect
    cv2.rectangle(frame, (x, y), (x + w, y + h), FACE_RECT_COLOR, 2, cv2.LINE_AA)
    if top_prediction is None:
        return
    text = f"{top_prediction.label}   {top_prediction.confidence * 100:.0f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = FACE_LABEL_FONT_SCALE
    thick = max(2, int(round(scale * 2)))
    (tw, th), bl = cv2.getTextSize(text, font, scale, thick)
    pad = 10
    # Centraliza o texto acima do rosto; se não couber, coloca abaixo.
    tx = x + (w - tw) // 2
    ty = y - pad
    if ty < th + pad:
        ty = y + h + th + pad * 2
    tx = max(pad, min(tx, frame.shape[1] - tw - pad))
    ty = max(th + bl + pad, min(ty, frame.shape[0] - pad))
    _draw_text_outline(frame, text, (tx, ty), scale, (255, 255, 255), thick)


# ---------------------------------------------------------------------------
# Câmera e UI
# ---------------------------------------------------------------------------


def _flush_capture(cap: cv2.VideoCapture, n: int) -> None:
    """Descarta frames antigos do buffer (reduz artefatos e atraso)."""
    for _ in range(max(0, n)):
        cap.grab()


def configure_capture(cap: cv2.VideoCapture) -> None:
    """
    Torna o fluxo mais estável no Windows: buffer curto, MJPEG comum em USB,
    resolução explícita e descarte de warm-up (evita imagem “chuviscada”/verde).
    """
    # 1 frame no buffer => sempre frame mais recente (menos corrupção por fila).
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if CAMERA_TRY_MJPG:
        # MJPEG costuma estabilizar USB; algumas câmeras ignoram o set sem erro.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(CAMERA_WIDTH))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(CAMERA_HEIGHT))
    _flush_capture(cap, CAMERA_WARMUP_FRAMES)


def open_webcam(index: int) -> cv2.VideoCapture:
    """
    Abre a webcam com backend preferencial no Windows (DirectShow) e
    aplica ``configure_capture``.

    Raises:
        RuntimeError: Se nenhuma câmera puder ser aberta.
    """
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Não foi possível abrir a webcam (índice {index}).\n"
            "Verifique se a câmera está conectada, não está em uso por outro app "
            "e se o índice está correto (tente 0, 1, 2…)."
        )
    configure_capture(cap)
    return cap


def draw_overlay(
    frame: np.ndarray,
    predictions: List[PredictionTop],
    fps: float,
    status_line: Optional[str] = None,
    font_scale: float = 0.55,
    show_corner_ranking: bool = True,
) -> None:
    """
    HUD: FPS e status à esquerda; opcionalmente top-k compacto no canto superior direito
    (o rótulo principal grande fica em ``draw_face_box_and_label``).
    """
    y0 = 24
    line_h = 20
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, y0),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    y0 += line_h + 4
    if status_line:
        cv2.putText(
            frame,
            status_line,
            (10, y0),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.95,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y0 += line_h + 4
    if show_corner_ranking and predictions:
        fh, fw = frame.shape[:2]
        ry = 22
        for j, p in enumerate(predictions[:3]):
            line = f"{j + 1}. {p.label}  {p.confidence * 100:.1f}%"
            tw, th = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0]
            rx = max(8, fw - tw - 12)
            cv2.putText(
                frame,
                line,
                (rx, ry),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )
            ry += line_h


def save_screenshot(frame: np.ndarray, directory: Path) -> Path:
    """Salva PNG com timestamp; cria o diretório se necessário."""
    directory.mkdir(parents=True, exist_ok=True)
    name = time.strftime("capture_%Y%m%d_%H%M%S.png")
    path = directory / name
    cv2.imwrite(str(path), frame)
    return path


# ---------------------------------------------------------------------------
# Fluxo principal
# ---------------------------------------------------------------------------


def _extend_labels_to_output(model: keras.Model, labels: List[str]) -> None:
    """Garante nomes suficientes para cada índice de saída."""
    try:
        out_shape = model.output_shape
        if not out_shape or len(out_shape) < 2 or out_shape[-1] is None:
            return
        out_dim = int(out_shape[-1])
    except Exception:
        return
    while len(labels) < out_dim:
        labels.append(f"classe_{len(labels)}")


def run() -> None:
    """Abre a webcam primeiro; carrega o modelo em segundo plano e inferência em seguida."""
    model_path = resolve_model_path(MODEL_CANDIDATES, MODEL_SEARCH_DIR)
    if model_path is None:
        preferred = ", ".join(str(p) for p in MODEL_CANDIDATES)
        folder = MODEL_SEARCH_DIR.resolve()
        print(
            "Erro: nenhum modelo Keras encontrado.\n"
            f"Preferência: {preferred}\n"
            f"Ou qualquer arquivo .keras / .h5 em: {folder}\n\n"
            "O que fazer:\n"
            "  1. Exporte o modelo do treino (SavedModel Keras .keras ou .h5).\n"
            "  2. Copie para a pasta acima (crie-a se não existir).\n"
            "  3. Rode o script de novo.",
            file=sys.stderr,
        )
        sys.exit(1)

    labels, labels_found = load_labels(LABELS_FILE.resolve())
    if not labels_found:
        print(
            f"Aviso: arquivo de rótulos não encontrado: {LABELS_FILE}\n"
            "Serão usados nomes genéricos (classe_0, classe_1, …).",
            file=sys.stderr,
        )
    elif not labels:
        print(
            f"Aviso: {LABELS_FILE} está vazio ou sem linhas válidas.\n"
            "Serão usados nomes genéricos.",
            file=sys.stderr,
        )

    print("Abrindo e configurando webcam…")
    try:
        cap = open_webcam(CAMERA_INDEX)
    except RuntimeError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        sys.exit(1)

    load_lock = threading.Lock()
    load_state: Dict[str, Any] = {
        "model": None,
        "in_h": None,
        "in_w": None,
        "error": None,
    }

    def _load_model_worker() -> None:
        try:
            print(f"Carregando modelo em segundo plano: {model_path}")
            m = keras.models.load_model(model_path, compile=False)
            in_h, in_w = get_model_input_hw(m)
            with load_lock:
                load_state["model"] = m
                load_state["in_h"], load_state["in_w"] = in_h, in_w
            print("Modelo pronto. Reconhecimento ativo.")
        except Exception as exc:
            with load_lock:
                load_state["error"] = exc
            print(
                f"Erro ao carregar o modelo Keras: {exc}\n"
                "Confirme se o arquivo está íntegro. Com TensorFlow 2.20+ ou Python 3.13, "
                "instale também: pip install tf-keras (já listado em requirements.txt).",
                file=sys.stderr,
            )

    threading.Thread(target=_load_model_worker, name="keras-load", daemon=True).start()

    window = "Keras Webcam"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    print("Controles: 'q' ou ESC = sair | 's' = salvar screenshot")
    fps_smooth = 0.0
    alpha = 0.9
    labels_padded = False

    try:
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Aviso: falha ao ler frame da webcam; encerrando.", file=sys.stderr)
                break

            if MIRROR_WEBCAM:
                frame = cv2.flip(frame, 1)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cascade = _get_face_cascade()
            face_rect: Optional[Tuple[int, int, int, int]] = None
            if cascade is not None:
                face_rect = detect_largest_face(gray, cascade)

            with load_lock:
                err = load_state["error"]
                model = load_state["model"]
                in_h = load_state["in_h"]
                in_w = load_state["in_w"]

            status: Optional[str] = None
            preds: List[PredictionTop] = []

            if err is not None:
                status = f"Erro ao carregar modelo: {err}"
            elif model is None:
                status = "Carregando modelo… (imagem ao vivo; aguarde)"
            else:
                if not labels_padded:
                    _extend_labels_to_output(model, labels)
                    labels_padded = True
                try:
                    if in_h is None or in_w is None:
                        raise RuntimeError("Dimensoes do modelo indefinidas.")
                    infer_bgr = frame
                    if face_rect is not None and INFER_ON_FACE_CROP:
                        roi = square_face_roi_bgr(frame, *face_rect)
                        if roi.shape[0] >= 16 and roi.shape[1] >= 16:
                            infer_bgr = roi
                    batch = preprocess_frame(infer_bgr, int(in_h), int(in_w))
                    preds = predict_top_k(model, batch, labels, k=3)
                except Exception as exc:
                    cv2.putText(
                        frame,
                        f"Inferencia erro: {exc}",
                        (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )

            elapsed = time.perf_counter() - t0
            inst_fps = 1.0 / elapsed if elapsed > 1e-6 else 0.0
            fps_smooth = alpha * fps_smooth + (1.0 - alpha) * inst_fps if fps_smooth > 0 else inst_fps

            top_for_face = preds[0] if (preds and model is not None and err is None) else None
            # Retângulo no rosto mesmo enquanto o modelo carrega; rótulo grande só após inferência.
            draw_face_box_and_label(frame, face_rect, top_for_face)
            draw_overlay(frame, preds, fps_smooth, status_line=status)
            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                shot_path = save_screenshot(frame, SCREENSHOT_DIR)
                print(f"Screenshot salvo: {shot_path.resolve()}")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
