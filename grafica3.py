import matplotlib.pyplot as plt

# Datos de ejemplo
x = [1, 2, 3, 4]
y1 = [10, 20, 15, 25]
y2 = [5, 12, 18, 30]

# Crear la figura con subplots: 1 fila, 2 columnas
plt.figure(figsize=(10, 4))

# --- Subplot 1 ---
plt.subplot(1, 2, 1)
plt.plot(x, y1, marker='o')
plt.title("Gráfica 1")
plt.xlabel("Eje X")
plt.ylabel("Eje Y")
plt.grid()

# --- Subplot 2 ---
plt.subplot(1, 2, 2)
plt.plot(x, y2, marker='o', color='orange')
plt.title("Gráfica 2")
plt.xlabel("Eje X")
plt.ylabel("Eje Y")
plt.grid()

# Mostrar ambas gráficas juntas
plt.tight_layout()
plt.show()
