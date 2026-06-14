"""
model.py
--------
Arquitectura U-Net para segmentación de lesiones de cáncer de mama.

Contiene:
  - dice_coefficient       : métrica de evaluación
  - matthews_correlation   : métrica MCC (robusta a clases desbalanceadas)
  - tversky_loss           : función de pérdida para datos desbalanceados
  - build_unet             : U-Net base (Modelos 1 y 2)
  - build_unet_regularised : U-Net con Dropout + L2 (Modelos 3 y 4)
  - build_unet_full        : U-Net con Dropout + L2 + BatchNorm (Modelos 5 y 6)
"""

import tensorflow as tf
from tensorflow.keras import Model, regularizers
from tensorflow.keras.layers import (
    Input, Conv2D, Conv2DTranspose, MaxPooling2D,
    Dropout, concatenate, BatchNormalization, Activation
)


# ─────────────────────────────────────────────────────────────────────────────
# Métricas
# ─────────────────────────────────────────────────────────────────────────────

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    """
    Coeficiente de Dice — mide el solapamiento entre predicción y ground truth.
    Especialmente útil cuando las clases están desbalanceadas (lesión vs fondo).
    Rango: [0, 1] — 1 es solapamiento perfecto.
    """
    y_true_f = tf.keras.backend.flatten(tf.cast(y_true, tf.float32))
    y_pred_f = tf.keras.backend.flatten(tf.cast(y_pred, tf.float32))
    inter = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2.0 * inter + smooth) / (
        tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth
    )


def matthews_correlation(y_true, y_pred):
    """
    Matthews Correlation Coefficient (MCC).
    Considera los 4 cuadrantes de la matriz de confusión.
    Especialmente útil con clases muy desbalanceadas (píxeles lesión vs fondo).
    Rango: [-1, 1] — 1 es predicción perfecta, 0 es aleatorio.
    """
    y_true = tf.keras.backend.flatten(tf.cast(y_true, tf.float32))
    y_pred = tf.keras.backend.round(
        tf.keras.backend.flatten(tf.cast(y_pred, tf.float32)))

    tp = tf.keras.backend.sum(y_true * y_pred)
    tn = tf.keras.backend.sum((1 - y_true) * (1 - y_pred))
    fp = tf.keras.backend.sum((1 - y_true) * y_pred)
    fn = tf.keras.backend.sum(y_true * (1 - y_pred))

    num = tp * tn - fp * fn
    den = tf.keras.backend.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return num / (den + tf.keras.backend.epsilon())


# ─────────────────────────────────────────────────────────────────────────────
# Función de pérdida
# ─────────────────────────────────────────────────────────────────────────────

def tversky_loss(alpha=0.3, beta=0.7):
    """
    Tversky loss — generalización de Dice y Jaccard.

    Con alpha < beta se penalizan más los falsos negativos (no detectar una lesión)
    que los falsos positivos, lo cual es apropiado en segmentación médica donde
    no detectar un tumor es más grave que una detección spurious.
    """
    def loss(y_true, y_pred):
        smooth = 1e-6
        y_true_f = tf.keras.backend.flatten(tf.cast(y_true, tf.float32))
        y_pred_f = tf.keras.backend.flatten(tf.cast(y_pred, tf.float32))
        tp = tf.keras.backend.sum(y_true_f * y_pred_f)
        fp = tf.keras.backend.sum((1 - y_true_f) * y_pred_f)
        fn = tf.keras.backend.sum(y_true_f * (1 - y_pred_f))
        tversky_index = (tp + smooth) / (tp + alpha*fp + beta*fn + smooth)
        return 1.0 - tversky_index
    loss.__name__ = 'tversky_loss'
    return loss


# ─────────────────────────────────────────────────────────────────────────────
# Bloque convolucional reutilizable
# ─────────────────────────────────────────────────────────────────────────────

def _conv_block(x, filters, dropout_rate=0.0, l2=0.0, batch_norm=False):
    """Dos capas Conv2D con Dropout, regularización L2 y BatchNorm opcionales."""
    reg = regularizers.l2(l2) if l2 > 0 else None
    for _ in range(2):
        x = Conv2D(filters, (3, 3), padding='same', kernel_regularizer=reg)(x)
        if batch_norm:
            x = BatchNormalization()(x)
        x = Activation('relu')(x)
    if dropout_rate > 0:
        x = Dropout(dropout_rate)(x)
    return x


# ─────────────────────────────────────────────────────────────────────────────
# Modelos 1 y 2 — U-Net base
# ─────────────────────────────────────────────────────────────────────────────

def build_unet(input_shape=(256, 256, 1), learning_rate=1e-4):
    """U-Net base sin regularización (Modelos 1 y 2)."""
    inputs = Input(input_shape)
    c1 = _conv_block(inputs, 64);   p1 = MaxPooling2D((2,2))(c1)
    c2 = _conv_block(p1, 128);      p2 = MaxPooling2D((2,2))(c2)
    c3 = _conv_block(p2, 256);      p3 = MaxPooling2D((2,2))(c3)
    c4 = _conv_block(p3, 512);      p4 = MaxPooling2D((2,2))(c4)
    c5 = _conv_block(p4, 1024)
    u6 = Conv2DTranspose(512, (2,2), strides=(2,2), padding='same')(c5)
    u6 = concatenate([u6, c4]);     c6 = _conv_block(u6, 512)
    u7 = Conv2DTranspose(256, (2,2), strides=(2,2), padding='same')(c6)
    u7 = concatenate([u7, c3]);     c7 = _conv_block(u7, 256)
    u8 = Conv2DTranspose(128, (2,2), strides=(2,2), padding='same')(c7)
    u8 = concatenate([u8, c2]);     c8 = _conv_block(u8, 128)
    u9 = Conv2DTranspose(64,  (2,2), strides=(2,2), padding='same')(c8)
    u9 = concatenate([u9, c1]);     c9 = _conv_block(u9, 64)
    outputs = Conv2D(1, (1,1), activation='sigmoid')(c9)
    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy', dice_coefficient]
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Modelos 3 y 4 — U-Net con Dropout + L2
# ─────────────────────────────────────────────────────────────────────────────

def build_unet_regularised(input_shape=(256, 256, 1), dropout_rate=0.3,
                            l2_lambda=1e-4, learning_rate=1e-4, use_tversky=False):
    """U-Net con Dropout y regularización L2 (Modelos 3 y 4)."""
    inputs = Input(input_shape)
    kw = dict(dropout_rate=dropout_rate, l2=l2_lambda)
    c1 = _conv_block(inputs, 64,  **kw);  p1 = MaxPooling2D((2,2))(c1)
    c2 = _conv_block(p1, 128,     **kw);  p2 = MaxPooling2D((2,2))(c2)
    c3 = _conv_block(p2, 256,     **kw);  p3 = MaxPooling2D((2,2))(c3)
    c4 = _conv_block(p3, 512,     **kw);  p4 = MaxPooling2D((2,2))(c4)
    c5 = _conv_block(p4, 1024,    **kw)
    u6 = Conv2DTranspose(512, (2,2), strides=(2,2), padding='same')(c5)
    u6 = concatenate([u6, c4]);  c6 = _conv_block(u6, 512, **kw)
    u7 = Conv2DTranspose(256, (2,2), strides=(2,2), padding='same')(c6)
    u7 = concatenate([u7, c3]);  c7 = _conv_block(u7, 256, **kw)
    u8 = Conv2DTranspose(128, (2,2), strides=(2,2), padding='same')(c7)
    u8 = concatenate([u8, c2]);  c8 = _conv_block(u8, 128, **kw)
    u9 = Conv2DTranspose(64,  (2,2), strides=(2,2), padding='same')(c8)
    u9 = concatenate([u9, c1]);  c9 = _conv_block(u9, 64,  **kw)
    outputs = Conv2D(1, (1,1), activation='sigmoid')(c9)
    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tversky_loss() if use_tversky else 'binary_crossentropy',
        metrics=['accuracy', dice_coefficient, matthews_correlation]
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Modelos 5 y 6 — U-Net completa con BatchNorm (mejor configuración)
# ─────────────────────────────────────────────────────────────────────────────

def build_unet_full(input_shape=(256, 256, 1), dropout_rate=0.5,
                    l2_lambda=1e-4, learning_rate=1e-4):
    """
    U-Net completa: Dropout + L2 + BatchNorm + Tversky loss.
    Configuración usada en los Modelos 5 y 6. Mejor resultado: Dice = 30.8%.
    """
    inputs = Input(input_shape)
    kw = dict(dropout_rate=dropout_rate, l2=l2_lambda, batch_norm=True)
    c1 = _conv_block(inputs, 64,  **kw);  p1 = MaxPooling2D((2,2))(c1)
    c2 = _conv_block(p1, 128,     **kw);  p2 = MaxPooling2D((2,2))(c2)
    c3 = _conv_block(p2, 256,     **kw);  p3 = MaxPooling2D((2,2))(c3)
    c4 = _conv_block(p3, 512,     **kw);  p4 = MaxPooling2D((2,2))(c4)
    c5 = _conv_block(p4, 1024,    **kw)
    u6 = Conv2DTranspose(512, (2,2), strides=(2,2), padding='same')(c5)
    u6 = concatenate([u6, c4]);  c6 = _conv_block(u6, 512, **kw)
    u7 = Conv2DTranspose(256, (2,2), strides=(2,2), padding='same')(c6)
    u7 = concatenate([u7, c3]);  c7 = _conv_block(u7, 256, **kw)
    u8 = Conv2DTranspose(128, (2,2), strides=(2,2), padding='same')(c7)
    u8 = concatenate([u8, c2]);  c8 = _conv_block(u8, 128, **kw)
    u9 = Conv2DTranspose(64,  (2,2), strides=(2,2), padding='same')(c8)
    u9 = concatenate([u9, c1]);  c9 = _conv_block(u9, 64,  **kw)
    outputs = Conv2D(1, (1,1), activation='sigmoid')(c9)
    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tversky_loss(alpha=0.3, beta=0.7),
        metrics=['accuracy', dice_coefficient, matthews_correlation]
    )
    return model
