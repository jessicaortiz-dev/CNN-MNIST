import matplotlib.pyplot as plt

plt.plot([1, 2, 3], [10, 20, 15])
plt.title("Ejemplo de Gráfica")
plt.xlabel("Eje X")
plt.ylabel("Eje Y")

plt.savefig("ejemplo.png", dpi=300)
plt.show()
