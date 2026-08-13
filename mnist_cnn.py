import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, classification_report
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import random

# ================================================
# Generar número aleatorio estilo MNIST (0–99)
# ================================================

def generar_numero_estilo_mnist():
    # Número aleatorio entre 0 y 99
    numero = np.random.randint(0, 100)
    texto = str(numero)

    # Imagen más grande (400x400) para reducir pixelación al redimensionar
    img = Image.new('L', (400, 400), color=0)
    draw = ImageDraw.Draw(img)

    # Ajustar tamaño de fuente basado en la longitud del texto para que se parezca más a MNIST (dígitos ocupan espacio similar)
    font_size = 280 if len(texto) == 1 else 200
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()

    # ===========================
    #   Pillow nuevo usa textbbox()
    # ===========================
    bbox = draw.textbbox((0, 0), texto, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    # Centrar texto con variación leve en posición (estilo MNIST, posiciones ligeramente variadas)
    offset_x = random.randint(-10, 10)
    offset_y = random.randint(-10, 10)
    pos = ((400 - w) // 2 + offset_x, (400 - h) // 2 + offset_y)

    # Dibujar número blanco (con antialiasing por defecto en PIL)
    draw.text(pos, texto, fill=255, font=font)

    # Rotación leve estilo MNIST
    angle = random.randint(-20, 20)
    img = img.rotate(angle, expand=False, fillcolor=0)

    # Recorte interno proporcional
    img = img.crop((40, 40, 360, 360))

    # Redimensionar a 28×28 con mejor interpolación (LANCZOS para menos pixelación)
    img = img.resize((28, 28), Image.LANCZOS)

    # Blur reducido estilo MNIST (menos pixelación)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))

    # Convertir a matriz
    img_np = np.array(img)

    return img_np, numero

# ================================================
# Generar dataset sintético estilo MNIST para números 0-99
# ================================================
def generar_dataset_sintetico(num_muestras=60000):
    x_data = []
    y_data = []
    for _ in range(num_muestras):
        img_np, numero = generar_numero_estilo_mnist()
        x_data.append(img_np)
        y_data.append(numero)
    x_data = np.array(x_data)
    y_data = np.array(y_data)
    return x_data, y_data

# ================================================
# Cargar datos sintéticos (en lugar de MNIST real, para números 0-99)
# ================================================
def cargar_datos_sinteticos():
    # Generar datos de entrenamiento y prueba sintéticos
    x_train, y_train = generar_dataset_sintetico(num_muestras=60000)
    x_test, y_test = generar_dataset_sintetico(num_muestras=10000)

    print("Tamaño de x_train:", x_train.shape)
    print("Tamaño de x_test:", x_test.shape)
    print("Tamaño de y_train:", y_train.shape)
    print("Tamaño de y_test:", y_test.shape)

    return (x_train, y_train), (x_test, y_test)

# ================================================
# Preprocesamiento
# ================================================
def preprocesar_datos(x_train, y_train, x_test, y_test, num_clases=100):
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    y_train_cat = keras.utils.to_categorical(y_train, num_clases)
    y_test_cat = keras.utils.to_categorical(y_test, num_clases)

    print("Nueva forma x_train:", x_train.shape)
    print("Nueva forma y_train:", y_train_cat.shape)

    return x_train, y_train_cat, x_test, y_test_cat

# ================================================
# Construir CNN
# ================================================
def construir_modelo_cnn(input_shape=(28, 28, 1), num_clases=100):
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_clases, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()
    return model

# ================================================
# Entrenar modelo
# ================================================
def entrenar_modelo(model, x_train, y_train_cat, epochs=5, batch_size=64):
    history = model.fit(
        x_train,
        y_train_cat,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
    )
    return history

# ================================================
# Evaluar modelo
# ================================================
def evaluar_modelo(model, x_test, y_test, y_test_cat):
    test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Loss en prueba: {test_loss:.4f}")
    print(f"Accuracy en prueba: {test_acc:.4f}")

    y_pred_probs = model.predict(x_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\nReporte de clasificación:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    print("Matriz de confusión:")
    print(cm)

# ================================================
# MAIN
# ================================================
def main():
    # 1. Generar una imagen aleatoria estilo MNIST para mostrar (opcional)
    img_np, numero = generar_numero_estilo_mnist()
    plt.imshow(img_np, cmap="gray")
    plt.title(f"Etiqueta generada: {numero}")
    plt.axis("off")
    plt.show()

    # 2. Cargar datos sintéticos (para números 0-99)
    (x_train, y_train), (x_test, y_test) = cargar_datos_sinteticos()

    # 3. Preprocesar datos
    x_train_p, y_train_cat, x_test_p, y_test_cat = preprocesar_datos(
        x_train, y_train, x_test, y_test, num_clases=100
    )

    # 4. Crear modelo
    model = construir_modelo_cnn(input_shape=(28, 28, 1), num_clases=100)

    # 5. Entrenar
    entrenar_modelo(model, x_train_p, y_train_cat, epochs=5, batch_size=64)

    # 6. Evaluar
    evaluar_modelo(model, x_test_p, y_test, y_test_cat)

if __name__ == "__main__":
    main()