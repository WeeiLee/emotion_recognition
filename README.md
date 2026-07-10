# Emotion Recognition

Repositorio para entrenar y evaluar modelos de reconocimiento de emociones a partir de audio, video facial y fusion multimodal. El proyecto trabaja con datos preprocesados en LMDB y metadatos en CSV, separando el flujo en tres ramas principales:

- Audio: WavLM fine-tuned para clasificacion emocional.
- Video: HSEmotion como extractor facial y Transformer temporal sobre clips de frames.
- Multimodal: fusion de representaciones de audio y video con varias estrategias configurables.

## Contenido del repositorio

```text
emotion_recognition/
|-- run_audio.py                 # Entrenamiento y evaluacion del modelo de audio
|-- run_video.py                 # Entrenamiento y evaluacion del modelo de video
|-- run_multimodal.py            # Entrenamiento y evaluacion del modelo multimodal
|-- configs/                     # Configuracion de rutas, hiperparametros y modelos
|-- common/                      # Utilidades compartidas: CSV, lectura LMDB, metricas, plots
|-- custom_datasets/             # Datasets PyTorch para audio, video y multimodal
|-- models/                      # Definicion de modelos y fusion
|-- training/                    # Bucles de entrenamiento y helpers
`-- dataset_processing/          # Scripts de preparacion de audio/video y metadatos
```

## Dataset

El conjunto de datos utilizado en este trabajo procede de una colaboracion entre la Universidad de Las Palmas de Gran Canaria (ULPGC), la Universidad de Salerno (UNISA) y la Universidad del Pais Vasco (EHU).

El dataset contempla siete categorias emocionales: alegria, asco, enfado, miedo, neutralidad, sorpresa y tristeza. Cada muestra incluye simultaneamente informacion visual y acustica, lo que permite su utilizacion tanto en sistemas unimodales como multimodales.

Con el objetivo de analizar la influencia del idioma en el reconocimiento emocional, cada participante realiza las grabaciones tanto en ingles como en su lengua materna. Dependiendo del sujeto, esta lengua puede corresponder principalmente al italiano o al espanol, aunque tambien existen muestras pertenecientes a otros idiomas presentes en una proporcion reducida del conjunto de datos.

## Objetivo

El objetivo del proyecto es comparar el rendimiento de diferentes modalidades para el reconocimiento de emociones: audio, video facial y fusion multimodal. Para ello, se entrenan y evaluan modelos independientes para cada modalidad, manteniendo un flujo comun de particiones, metricas y analisis de resultados.

Ademas de la comparacion entre modalidades, el trabajo separa el conjunto de datos en distintos grupos linguisticos y culturales con el fin de analizar si existen diferencias de rendimiento asociadas al idioma o al origen de los participantes. Este analisis permite estudiar la posible presencia de sesgo cultural en los modelos de reconocimiento emocional.

La tarea principal consiste en clasificar cada muestra en una de las 7 clases emocionales:

```text
Neutral, Angry, Disgust, Fear, Happy, Sad, Surprise
```

El codigo esta pensado para trabajar con particiones `train`, `val` y `test`, evitando leakage por `person_id` en la rama de audio y manteniendo la alineacion por video en la rama multimodal.

## Arquitectura general

### Audio

La rama de audio usa `microsoft/wavlm-base-plus` mediante Hugging Face Transformers:

- Modelo: `WavLMForSequenceClassification`.
- Entrada: audio extraido desde videos y almacenado en LMDB.
- Frecuencia: `16000 Hz`.
- Longitud maxima por muestra: `6 s`.
- Fine-tuning configurable por capas en `configs/audio_config.py`.
- Entrenamiento con `Trainer` de Transformers o `ImbalancedTrainer`.

Script principal:

```powershell
python run_audio.py
```

### Video

La rama de video usa `HSEmotionRecognizer` como backbone visual:

- Backbone: `enet_b0_8_best_afew`.
- Frames faciales recortados y almacenados en LMDB.
- Clips de `32` frames por video.
- Extraccion de caracteristicas frame a frame.
- Agregacion temporal mediante `TemporalTransformer`.
- Clasificador final sobre la representacion temporal.

Script principal:

```powershell
python run_video.py
```

### Multimodal

La rama multimodal carga modelos ya entrenados de audio y video, congela sus encoders y entrena una cabeza de fusion:

- Encoder de audio: WavLM entrenado previamente.
- Encoder de video: modelo de video entrenado previamente.
- Proyeccion de ambas modalidades a una dimension comun.
- Fusion configurable:
  - `concat`
  - `weighted_concat`
  - `weighted_sum`
  - `gated`
- Soporte para ablation:
  - `audio_only`
  - `video_only`
- Modality dropout opcional.

Script principal:

```powershell
python run_multimodal.py
```

## Preparacion de datos

Los datos finales se leen desde LMDB y CSV. Las rutas estan definidas en los archivos dentro de `configs/`.

### 1. Extraer audio

El script `dataset_processing/extract_audio.py` recorre videos `.mp4`, extrae audio con `ffmpeg`, lo guarda en LMDB y genera un CSV con metadatos:

```powershell
python dataset_processing\extract_audio.py
```

Columnas esperadas del CSV de audio:

```text
video, key, person_id, label, language, split, audio_extracted
```

### 2. Generar LMDB de video

El script `dataset_processing/interpolation.py` usa bounding boxes faciales, interpola frames faltantes, recorta caras y guarda los crops en LMDB:

```powershell
python dataset_processing\interpolation.py
```

Columnas principales del CSV de video:

```text
key, video_name, frame_id, label
```

Para el entrenamiento de video y multimodal tambien se necesitan:

```text
split, language
```

### 3. Anadir `split` al CSV de video

El script `dataset_processing/add_split_to_video_metadata.py` toma el `split` del CSV de audio y lo incorpora al CSV de video usando pandas:

```powershell
python dataset_processing\add_split_to_video_metadata.py
```

Salida por defecto:

```text
D:\Uni\TFG\EMO_DB\ulpgc_face_lmdb_metadata_with_split.csv
```

## Configuracion

Los parametros principales se encuentran en:

- `configs/audio_config.py`
- `configs/video_config.py`
- `configs/multimodal_config.py`

Antes de ejecutar los entrenamientos, revisa especialmente:

- Rutas de LMDB.
- Rutas de CSV.
- Directorios de salida.
- Checkpoints de modelos preentrenados.
- Batch size y numero de epochs.
- Uso de CUDA.

Ejemplo de rutas importantes:

```python
LMDB_PATH = r"D:\Uni\TFG\EMO_DB\processed_audio\audio_lmdb"
CSV_PATH = r"D:\Uni\TFG\EMO_DB\processed_audio\metadata_audio_final.csv"
```

## Resultados generados

Durante la evaluacion se generan:

- `test_predictions.csv`
- Matriz de confusion global.
- Matrices de confusion por idioma, cuando el CSV incluye `language`.
- Checkpoints del mejor modelo.

Los directorios de salida dependen de cada archivo de configuracion.

## Dependencias principales

El proyecto usa Python y librerias del ecosistema PyTorch. Las dependencias principales son:

```text
torch
transformers
scikit-learn
pandas
numpy
lmdb
opencv-python
tqdm
matplotlib
seaborn
hsemotion
ffmpeg
```

`ffmpeg` debe estar instalado en el sistema y disponible desde la terminal para poder extraer audio desde videos.

## Flujo recomendado

1. Ajustar rutas en `configs/` y en los scripts de `dataset_processing/`.
2. Generar el LMDB y CSV de audio.
3. Generar el LMDB y CSV de video.
4. Completar el CSV de video con `split` y `language`.
5. Entrenar audio con `run_audio.py`.
6. Entrenar video con `run_video.py`.
7. Actualizar en `configs/multimodal_config.py` las rutas de los mejores checkpoints.
8. Entrenar la fusion multimodal con `run_multimodal.py`.


## Estado del proyecto

El repositorio contiene un pipeline completo para:

- Preprocesar audio y video.
- Entrenar modelos unimodales.
- Evaluar resultados con metricas y matrices de confusion.
- Combinar audio y video en un modelo multimodal.

Esta estructura permite experimentar con diferentes estrategias de fusion, congelacion de backbones, pesos por modalidad y ablations.
