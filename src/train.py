"""
train.py
--------
Script de entrenamiento para la U-Net de segmentación de cáncer de mama.

Uso:
  # Modelo 6 (mejor configuración):
  python src/train.py --data data/processed/data.h5

  # Modelo 4 (Binary CE, sin BatchNorm):
  python src/train.py --data data/processed/data.h5 \
      --model regularised --loss bce --dropout 0.3 --l2 0.0001 --epochs 150

  # Reanudar desde un checkpoint:
  python src/train.py --data data/processed/data.h5 \
      --resume checkpoints/model_epoch_080.h5
"""

import os
import argparse
import tensorflow as tf

from data_utils import prepare_dataset
from model import build_unet, build_unet_regularised, build_unet_full


def get_callbacks(checkpoint_dir='checkpoints', log_dir='logs', use_reduce_lr=False):
    """
    Callbacks de entrenamiento:

    ModelCheckpoint  — guarda el modelo cada 10 épocas para poder reanudar
                       sin perder progreso (importante con hardware limitado).
    TensorBoard      — visualización en tiempo real de loss y métricas.
    ReduceLROnPlateau— reduce el learning rate cuando val_loss se estanca (Modelo 6).
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, 'model_epoch_{epoch:03d}.h5'),
            save_freq='epoch',
            period=10,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir=log_dir, update_freq='epoch'),
    ]

    if use_reduce_lr:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=10,
                min_lr=1e-7, verbose=1
            )
        )
    return callbacks


def main(args):
    print("=" * 60)
    print("Preparando dataset...")
    (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = prepare_dataset(
        h5_path=args.data,
        image_size=(args.img_size, args.img_size)
    )

    input_shape = (args.img_size, args.img_size, 1)

    print("\nConstruyendo modelo...")
    if args.model == 'baseline':
        model = build_unet(input_shape, learning_rate=args.lr)
    elif args.model == 'regularised':
        model = build_unet_regularised(
            input_shape, dropout_rate=args.dropout, l2_lambda=args.l2,
            learning_rate=args.lr, use_tversky=(args.loss == 'tversky')
        )
    else:  # full (Modelo 6)
        model = build_unet_full(
            input_shape, dropout_rate=args.dropout,
            l2_lambda=args.l2, learning_rate=args.lr
        )

    if args.resume:
        print(f"Cargando pesos desde {args.resume}")
        model.load_weights(args.resume)

    model.summary()

    print("\nEntrenando...")
    model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=get_callbacks(args.checkpoint_dir, args.log_dir, args.reduce_lr),
        verbose=1
    )

    print("\n" + "=" * 60)
    print("Evaluación en conjunto de prueba:")
    results = model.evaluate(X_test, Y_test, batch_size=args.batch_size, verbose=0)
    for name, value in zip(model.metrics_names, results):
        print(f"  {name:25s}: {value:.4f}")

    save_path = os.path.join(args.checkpoint_dir, 'model_final.h5')
    model.save(save_path)
    print(f"\nModelo guardado → {save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Entrenamiento U-Net segmentación mama')
    parser.add_argument('--data',           type=str, required=True)
    parser.add_argument('--img_size',       type=int, default=256)
    parser.add_argument('--model',          type=str, default='full',
                        choices=['baseline', 'regularised', 'full'])
    parser.add_argument('--loss',           type=str, default='tversky',
                        choices=['bce', 'tversky'])
    parser.add_argument('--dropout',        type=float, default=0.5)
    parser.add_argument('--l2',             type=float, default=1e-4)
    parser.add_argument('--epochs',         type=int, default=130)
    parser.add_argument('--batch_size',     type=int, default=4)
    parser.add_argument('--lr',             type=float, default=1e-4)
    parser.add_argument('--reduce_lr',      action='store_true')
    parser.add_argument('--resume',         type=str, default=None)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--log_dir',        type=str, default='logs')
    args = parser.parse_args()
    main(args)
