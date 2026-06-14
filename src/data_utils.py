"""
data_utils.py
-------------
Funciones para cargar, filtrar, ordenar, dividir,
redimensionar y normalizar el dataset de cortes 2D.
"""

import h5py
import numpy as np
import tensorflow as tf


def load_data(file_path: str):
    """Carga perfusión, segmentaciones e índices de caso desde HDF5."""
    with h5py.File(file_path, 'r') as f:
        X            = f['perfusion'][:]
        Y            = f['segmentation'][:]
        case_indices = f['case_indices'][:]
    return X, Y, case_indices


def filter_empty_masks(X, Y, case_indices):
    """
    Descarta cortes donde la máscara de segmentación está completamente vacía.
    Más del 60% de los cortes no tienen lesión y perjudicarían el entrenamiento.
    """
    mask = np.array([np.any(m > 0) for m in Y])
    print(f"Cortes originales:       {X.shape[0]}")
    print(f"Cortes tras filtrar:     {mask.sum()}")
    return X[mask], Y[mask], case_indices[mask]


def sort_data_by_case(X, Y, case_indices):
    """
    Ordena los arrays para que los cortes del mismo paciente sean contiguos.
    Necesario para hacer el split por paciente sin mezclar casos.
    """
    order = np.argsort(case_indices, kind='stable')
    return X[order], Y[order], case_indices[order]


def split_data(X, Y, case_indices, train_frac=0.70, val_frac=0.20):
    """
    Divide los datos en train/val/test por PACIENTE, no por corte individual.

    Dividir por corte individual causaría fuga de datos porque cortes
    consecutivos del mismo paciente son muy similares entre sí.
    """
    unique_cases = np.unique(case_indices)
    n       = len(unique_cases)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)

    train_cases = unique_cases[:n_train]
    val_cases   = unique_cases[n_train:n_train + n_val]
    test_cases  = unique_cases[n_train + n_val:]

    tm = np.isin(case_indices, train_cases)
    vm = np.isin(case_indices, val_cases)
    em = np.isin(case_indices, test_cases)

    print(f"Train:      {tm.sum()} cortes  (casos {train_cases.tolist()})")
    print(f"Validación: {vm.sum()} cortes  (casos {val_cases.tolist()})")
    print(f"Prueba:     {em.sum()} cortes  (casos {test_cases.tolist()})")

    return (X[tm], Y[tm]), (X[vm], Y[vm]), (X[em], Y[em])


def resize_images(X, new_size=(256, 256)):
    """
    Redimensiona un batch de imágenes 2D a new_size.
    Se redujo de 512×512 a 256×256 por limitaciones de hardware.
    """
    if X.ndim == 3:
        X = np.expand_dims(X, axis=-1)
    return np.array(
        [tf.image.resize(img, new_size).numpy() for img in X],
        dtype=np.float32
    )


def normalize_min_max_by_case(X, case_indices):
    """
    Aplica normalización Min-Max de forma independiente por paciente.

    Normalizar globalmente mezclaría las intensidades entre pacientes,
    lo cual es incorrecto en imagen médica donde cada escáner y paciente
    tiene su propio rango de intensidades.

    Fórmula: z = (x - min_caso) / (max_caso - min_caso)
    """
    X_norm = np.zeros_like(X, dtype=np.float32)
    for case in np.unique(case_indices):
        idx     = case_indices == case
        imgs    = X[idx]
        min_val = imgs.min()
        max_val = imgs.max()
        if max_val > min_val:
            X_norm[idx] = (imgs - min_val) / (max_val - min_val)
    return X_norm


def prepare_dataset(h5_path, image_size=(256, 256), train_frac=0.70, val_frac=0.20):
    """
    Pipeline completo: carga → filtra → ordena → divide → redimensiona → normaliza.
    Devuelve (X_train, Y_train), (X_val, Y_val), (X_test, Y_test).
    """
    print("Cargando datos...")
    X, Y, ci = load_data(h5_path)

    print("\nFiltrando máscaras vacías...")
    X, Y, ci = filter_empty_masks(X, Y, ci)

    print("\nOrdenando por paciente...")
    X, Y, ci = sort_data_by_case(X, Y, ci)

    print("\nDividiendo por paciente...")
    (X_tr, Y_tr), (X_v, Y_v), (X_te, Y_te) = split_data(X, Y, ci, train_frac, val_frac)

    # Índices de caso por split (necesarios para normalización por paciente)
    unique_cases = np.unique(ci)
    n       = len(unique_cases)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    ci_tr = ci[np.isin(ci, unique_cases[:n_train])]
    ci_v  = ci[np.isin(ci, unique_cases[n_train:n_train + n_val])]
    ci_te = ci[np.isin(ci, unique_cases[n_train + n_val:])]

    print("\nRedimensionando...")
    X_tr = resize_images(X_tr, image_size);  Y_tr = resize_images(Y_tr, image_size)
    X_v  = resize_images(X_v,  image_size);  Y_v  = resize_images(Y_v,  image_size)
    X_te = resize_images(X_te, image_size);  Y_te = resize_images(Y_te, image_size)

    Y_tr = (Y_tr > 0.5).astype(np.float32)
    Y_v  = (Y_v  > 0.5).astype(np.float32)
    Y_te = (Y_te > 0.5).astype(np.float32)

    print("\nNormalizando por paciente...")
    X_tr = normalize_min_max_by_case(X_tr, ci_tr)
    X_v  = normalize_min_max_by_case(X_v,  ci_v)
    X_te = normalize_min_max_by_case(X_te, ci_te)

    print(f"\nListo — Train: {X_tr.shape}  Val: {X_v.shape}  Test: {X_te.shape}")
    return (X_tr, Y_tr), (X_v, Y_v), (X_te, Y_te)
