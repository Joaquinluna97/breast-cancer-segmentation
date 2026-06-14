"""
preprocessing.py
----------------
Pipeline de preprocesamiento para imágenes DCE-MRI de cáncer de mama.

Pasos:
  1. Conversión DICOM → NIfTI (usando dcm2niix)
  2. Corrección de orientación: flip del eje Y en las segmentaciones
  3. Extracción de la fase 2 de perfusión y guardado en HDF5
  4. Extracción de cortes 2D y almacenamiento en arrays pareados
"""

import os
import subprocess
import argparse
import nibabel as nib
import numpy as np
import h5py


# ─────────────────────────────────────────────────────────────────────────────
# 1. DICOM → NIfTI
# ─────────────────────────────────────────────────────────────────────────────

def dicom_to_nifti(dicom_dir: str) -> None:
    """
    Convierte todos los archivos DICOM de un directorio a un único NIfTI
    usando dcm2niix. Tras la conversión elimina los .dcm originales.
    """
    result = subprocess.run(
        ['dcm2niix', '-o', dicom_dir, '-f', '%p_%t_%s', '-z', 'y', dicom_dir],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print("Conversión NIfTI completada.")
        dicom_files = [f for f in os.listdir(dicom_dir) if f.endswith('.dcm')]
        for f in dicom_files:
            os.remove(os.path.join(dicom_dir, f))
        print(f"Eliminados {len(dicom_files)} archivos DICOM.")
    else:
        print("Error dcm2niix:\n", result.stderr)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Flip eje Y en segmentaciones
# ─────────────────────────────────────────────────────────────────────────────

def flip_single_segmentation(seg_path: str) -> str:
    """
    Voltea una segmentación NIfTI sobre el eje Y y la guarda como nuevo archivo.

    Las segmentaciones manuales fueron creadas con el eje Y invertido respecto
    a las imágenes de perfusión. Esta función corrige ese desalineamiento.
    """
    seg_nii = nib.load(seg_path)
    seg_data = seg_nii.get_fdata()
    seg_flipped = seg_data[:, ::-1, :]
    new_nii = nib.Nifti1Image(seg_flipped, seg_nii.affine, seg_nii.header)
    flipped_path = seg_path.replace('.nii', '_flipped.nii')
    nib.save(new_nii, flipped_path)
    print(f"Segmentación guardada: {flipped_path}")
    return flipped_path


def flip_all_segmentations(base_dir: str) -> None:
    """
    Recorre todo el dataset y aplica el flip a cada archivo ROI .nii encontrado.

    Estructura esperada:
        base_dir/
            RV_01_00002/
                ROI/
                    RV_01_00002_M_2.nii
    """
    for case_folder in os.listdir(base_dir):
        roi_path = os.path.join(base_dir, case_folder, 'ROI')
        if not os.path.isdir(roi_path):
            continue
        nifti_files = [f for f in os.listdir(roi_path)
                       if f.endswith('.nii') and '_flipped' not in f]
        for nf in nifti_files:
            flip_single_segmentation(os.path.join(roi_path, nf))


# ─────────────────────────────────────────────────────────────────────────────
# 3. Extraer fase 2 y guardar cortes 2D en HDF5
# ─────────────────────────────────────────────────────────────────────────────

def process_and_save_2d_slices(base_dir: str, output_file: str,
                                perfusion_phase: int = 1) -> None:
    """
    Extrae cortes 2D individuales de los volúmenes de perfusión (fase 2)
    junto con sus máscaras de segmentación, y los guarda en un HDF5.

    El array 'case_indices' registra a qué paciente pertenece cada corte —
    imprescindible para el split sin fuga de datos entre train/val/test.
    """
    perfusion_slices, segmentation_slices, case_indices = [], [], []

    for case_idx, case_folder in enumerate(sorted(os.listdir(base_dir))):
        case_path = os.path.join(base_dir, case_folder)

        # Localizar carpeta de perfusión
        perf_dir = None
        for d in os.listdir(case_path):
            if 'PERFUSION' in d.upper():
                perf_dir = os.path.join(case_path, d)
                break
        if perf_dir is None:
            continue

        perf_files = [f for f in os.listdir(perf_dir) if f.endswith('.nii')]
        if not perf_files:
            continue
        perf_data = nib.load(os.path.join(perf_dir, perf_files[0])).get_fdata()
        perf_volume = perf_data[:, :, :, perfusion_phase] if perf_data.ndim == 4 else perf_data

        # Localizar segmentación con flip aplicado
        roi_dir = os.path.join(case_path, 'ROI')
        seg_files = [f for f in os.listdir(roi_dir) if f.endswith('_flipped.nii')]
        if not seg_files:
            print(f"  Sin segmentación para {case_folder}, omitiendo.")
            continue
        seg_volume = nib.load(os.path.join(roi_dir, seg_files[0])).get_fdata()

        for z in range(perf_volume.shape[2]):
            perfusion_slices.append(perf_volume[:, :, z])
            segmentation_slices.append(seg_volume[:, :, z])
            case_indices.append(case_idx)

        print(f"  {case_folder}: {perf_volume.shape[2]} cortes añadidos.")

    perf_arr = np.array(perfusion_slices, dtype=np.float32)
    seg_arr  = np.array(segmentation_slices, dtype=np.float32)
    case_arr = np.array(case_indices, dtype=np.int32)

    with h5py.File(output_file, 'w') as f:
        f.create_dataset('perfusion',     data=perf_arr)
        f.create_dataset('segmentation',  data=seg_arr)
        f.create_dataset('case_indices',  data=case_arr)

    print(f"\nHDF5 guardado → {output_file}")
    print(f"  Total cortes: {perf_arr.shape[0]}  |  Tamaño: {perf_arr.shape[1:]}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pipeline de preprocesamiento DCE-MRI')
    parser.add_argument('--base_dir', type=str, required=True)
    parser.add_argument('--output',   type=str,
                        default='data/processed/perfusion_segmentation_2d_data.h5')
    parser.add_argument('--phase',    type=int, default=1)
    parser.add_argument('--flip',     action='store_true')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    if args.flip:
        print("Paso 1 — Flip de segmentaciones...")
        flip_all_segmentations(args.base_dir)

    print("Paso 2 — Extracción de cortes 2D...")
    process_and_save_2d_slices(args.base_dir, args.output, args.phase)
    print("\nPreprocesamiento completado.")
