# Resultados — Todos los modelos

Evaluación sobre el **conjunto de prueba** (casos 18, 19, 20 — 97 cortes nunca vistos durante el entrenamiento).

## Métricas utilizadas

| Métrica | Descripción |
|---|---|
| **Dice** | Coeficiente de Dice — mide el solapamiento entre máscara predicha y ground truth |
| **MCC** | Matthews Correlation Coefficient — métrica balanceada para clases desbalanceadas |
| **Loss** | Valor de la función de pérdida al final del entrenamiento |

---

## Configuraciones y resultados

| Modelo | Épocas | Loss Function | LR | Dropout | L2 | BatchNorm | Dice (test) |
|---|---|---|---|---|---|---|---|
| 1 | 150 | Binary CE | 1e-4 | — | — | — | 6.0% |
| 2 | 150 | Binary CE | 1e-4 | 0.5 | — | — | 12.3% |
| 3 | 150 | Binary CE | 1e-4 | 0.5 | 0.001 | — | 9.4% |
| 4 | 150 | Binary CE | 1e-4 | 0.3 | 0.0001 | — | 16.5% |
| 5 | 150 | Tversky | 1e-4 | 0.3 | 0.0001 | — | 13.5% |
| **6** | **130** | **Tversky** | **ReduceLR** | **0.5** | **0.0001** | **✓** | **30.8%** |

---

## Observaciones clave

**La accuracy no es una métrica útil aquí.**
Más del 90% de los píxeles son fondo — un modelo que siempre predice fondo consigue >99% de accuracy.
Dice y MCC son las métricas relevantes para esta tarea desbalanceada.

**Modelo 6 — inspección visual (casos 18, 19, 20):**
- Localiza correctamente la lesión en los 3 casos de prueba
- Buen perfilado de bordes sin excesivos falsos positivos
- Diferencia tejido mamario de estructuras anatómicas adyacentes

**¿Por qué los resultados son modestos?**
- Solo 14 pacientes para entrenamiento — el principal cuello de botella
- Las lesiones de mama no tienen forma, tamaño ni localización consistente
- Sin data augmentation
- Hardware limitado → resolución reducida a 256×256 y batch_size=4

---

## Comparativa con la literatura

| Estudio | Método | Dataset | Dice |
|---|---|---|---|
| Khaled et al. 2022 | Ensemble de 3 U-Net | TCGA-BRCA (46 casos, DCE-MRI) | 0.680 / 0.802 |
| Hossain et al. 2023 | U-Net híbrida + CNN | BUI (780 imágenes, ecografía) | Alto (ecografía es más simple) |
| **Este trabajo (Modelo 6)** | **U-Net + Tversky + BatchNorm** | **Hospital La Fe (21 casos, DCE-MRI)** | **0.308** |

El Dice más bajo es esperable dado el tamaño del dataset y la mayor complejidad de DCE-MRI respecto a ecografía.
