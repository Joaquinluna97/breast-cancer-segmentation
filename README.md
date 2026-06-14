# Segmentación Automática de Lesiones de Cáncer de Mama en DCE-MRI

**Trabajo de Fin de Grado · Ingeniería Biomédica · Universitat Rovira i Virgili · 2024**  
**Autor:** Joaquín Luna Barco  
**Supervisor:** Alfonso José Romero Nevado  
**Grupo de investigación:** GIBI230 · Hospital Universitario y Politécnico La Fe (Valencia)

---

## ⚠️ Nota sobre los datos y reproducibilidad

Este repositorio contiene **todo el código** del proyecto pero **no incluye los datos clínicos**.

Los datos son imágenes DCE-MRI de pacientes del Hospital La Fe (Valencia), cedidas a través del proyecto **RadioVal** y sujetas a regulaciones de privacidad (RGPD). Por ello:

- No hay imágenes `.nii`, `.dcm` ni archivos `.h5` en este repositorio
- El notebook está documentado para reproducir el pipeline completo si se dispone de los datos
- Los resultados están descritos en [`results/metrics_summary.md`](results/metrics_summary.md)

Esta es la práctica estándar en proyectos de IA médica — los datos nunca se publican, el código sí.

---

## Descripción del proyecto

Desarrollo de un modelo de **segmentación automática de lesiones de cáncer de mama** en imágenes de Resonancia Magnética con contraste dinámico (DCE-MRI) usando una arquitectura **U-Net** con TensorFlow/Keras.

El modelo fue entrenado con datos de 21 pacientes (~748 cortes 2D relevantes tras filtrado) proporcionados por el Hospital La Fe a través del proyecto RadioVal. Se iteraron **6 configuraciones** progresivamente mejoradas, desde una U-Net base hasta una versión con Tversky loss, Batch Normalisation y ajuste dinámico del learning rate.

**Mejor resultado (Modelo 6): Dice = 30.8% en casos nunca vistos.**

---

## Motivación clínica

El cáncer de mama es el más frecuente a nivel mundial — aproximadamente **2.3 millones de nuevos casos y 670.000 muertes en 2022** (OMS). La segmentación manual de lesiones en MRI es lenta y dependiente del radiólogo; un modelo automático puede acelerar el diagnóstico y estandarizar la delineación.

---

## Dataset

| Propiedad | Valor |
|---|---|
| Pacientes | 21 |
| Modalidad | DCE-MRI (perfusión fase 2, potenciación T1) |
| Cortes originales | ~4.000 (512×512) |
| Cortes con lesión | 748 (tras filtrar máscaras vacías) |
| Formato | DICOM → NIfTI → HDF5 → arrays NumPy |
| Split train / val / test | 14 / 4 / 3 pacientes (70 / 20 / 10 %) |
| Origen | Hospital Universitario y Politécnico La Fe · Proyecto RadioVal |

---

## Estructura del repositorio

```
breast-cancer-segmentation/
│
├── notebooks/
│   └── modelo_seg_final_github.ipynb   ← Pipeline completo: 44 celdas documentadas
│
├── src/
│   ├── preprocessing.py    ← DICOM→NIfTI, flip eje Y, extracción HDF5
│   ├── data_utils.py       ← Filtrado, split por paciente, resize, normalización
│   ├── model.py            ← U-Net + Tversky loss + Dice + MCC
│   └── train.py            ← Entrenamiento con callbacks (CLI)
│
├── results/
│   └── metrics_summary.md  ← Dice/MCC/Loss de los 6 modelos
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Arquitectura del modelo

**U-Net** con estructura simétrica encoder-decoder:

```
Input (256×256×1)
  │
  ├── Encoder: 4 bloques Conv2D (64→128→256→512 filtros) + MaxPooling
  │            + Dropout + L2 + BatchNorm
  ├── Bottleneck: 1024 filtros
  │
  └── Decoder: 4 × (ConvTranspose + skip connection + Conv2D)
                    (512→256→128→64 filtros)
        │
        └── Output: Conv2D(1, sigmoid) → máscara binaria
```

---

## Resultados

| Modelo | Loss Function | Dropout | L2 | BatchNorm | Dice (test) |
|---|---|---|---|---|---|
| 1 | Binary CE | — | — | — | 6.0% |
| 2 | Binary CE | 0.5 | — | — | 12.3% |
| 3 | Binary CE | 0.5 | 0.001 | — | 9.4% |
| 4 | Binary CE | 0.3 | 0.0001 | — | 16.5% |
| 5 | Tversky | 0.3 | 0.0001 | — | 13.5% |
| **6** | **Tversky** | **0.5** | **0.0001** | **✓** | **30.8%** |

---

## Uso (si dispones de los datos)

```bash
git clone https://github.com/JoaquinLuna97/breast-cancer-segmentation.git
cd breast-cancer-segmentation
pip install -r requirements.txt

# Preprocesamiento
python src/preprocessing.py --base_dir ruta/a/dataset --output data/processed/data.h5 --flip

# Entrenamiento (Modelo 6)
python src/train.py --data data/processed/data.h5

# O directamente el notebook
jupyter notebook notebooks/modelo_seg_final_github.ipynb
```

---

## Dependencias principales

- TensorFlow 2.4+ / Keras
- nibabel (lectura NIfTI)
- h5py (almacenamiento HDF5)
- numpy, opencv-python, matplotlib, scikit-learn

---

## Limitaciones y trabajo futuro

- Dataset pequeño (solo 14 pacientes para entrenamiento) — principal cuello de botella
- Sin data augmentation (rotaciones, deformaciones elásticas mejorarían la generalización)
- Enfoque 2D — una U-Net 3D capturaría mejor la continuidad entre cortes
- Hardware limitado → imágenes reducidas a 256×256 y batch_size=4
- Próximos pasos: más datos, encoders preentrenados (ResNet/EfficientNet), bucle de retroalimentación con radiólogo

---

## Citación

```
Luna Barco, J. (2024). Desarrollo de un Modelo de Segmentación Automática para la
Detección de Lesiones de Cáncer de Mama en Imágenes de Resonancia Magnética.
TFG, Grado de Ingeniería Biomédica, Universitat Rovira i Virgili.
```

---

## Contacto

**Joaquín Luna Barco**  
📧 joaquinlb26@gmail.com  
💼 [linkedin.com/in/joaquin-luna-barco-033145144](https://www.linkedin.com/in/joaquin-luna-barco-033145144)

---

*Proyecto realizado en colaboración con el grupo GIBI230 del Hospital Universitario y Politécnico La Fe, Valencia, dentro del proyecto RadioVal.*
