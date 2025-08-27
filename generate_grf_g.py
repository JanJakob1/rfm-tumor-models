# import numpy as np

# K_fine = 256
# m = 1024 * 8
# n = 1000

# grf_g = np.random.normal(size=(K_fine, K_fine, m, n))

# np.save('grftheta.npy', grf_g)
#https://www.cs.toronto.edu/~duvenaud/cookbook/


import numpy as np
import os

# --- Konfiguration ---
K_fine = 256
m = 8192
channels = 1
shape = (K_fine, K_fine, m)
filepath = './datasets/27/grftheta_efficient.mmap'

# Wir verwenden float32, um den Speicherplatz zu halbieren (ca. 2 TB statt 4 TB).
# Die Genauigkeit ist für die meisten Anwendungsfälle ausreichend.
dtype = np.float64

# Überprüfen, ob die Datei bereits existiert, um sie nicht versehentlich zu überschreiben
if os.path.exists(filepath):
    print(f"Die Datei '{filepath}' existiert bereits. Bitte löschen oder umbenennen.")
else:
    print(f"Erstelle eine Memory-Mapped-Datei unter '{filepath}' mit der Größe {shape}...")
    
    # 1. Erstelle die leere Datei auf der Festplatte in der Zielgröße (verbraucht keinen RAM)
    grf_g_mmap = np.memmap(filepath, dtype=dtype, mode='w+', shape=shape)

    # 2. Fülle die Datei blockweise. Die Blockgröße ist so gewählt,
    # dass jeder Block bequem in den RAM passt.
    # Wir iterieren hier über die m-Achse.
    chunk_size_m = 1 # Jeder Block ist ca. 262 MB groß (256 * 256 * 1 * 1000 * 4 Bytes)

    print("Beginne mit dem Füllen der Datei in Blöcken. Dies wird einige Zeit dauern...")
    for i in range(m):
        # Definiere die Form des aktuellen Blocks
        chunk_shape = (K_fine, K_fine, 1)
        
        # Erzeuge NUR den aktuellen Block an Zufallszahlen im RAM
        random_chunk = np.random.normal(size=chunk_shape).astype(dtype)
        
        # Schreibe den Block aus dem RAM direkt an die richtige Stelle in der Datei auf der Festplatte
        grf_g_mmap[:, :, i:i+1] = random_chunk
        
        # Fortschrittsanzeige für den Benutzer
        print(f"Block {i+1} von {m} wurde geschrieben.")

    # 3. Stelle sicher, dass alle Daten auf die Festplatte geschrieben werden
    print("Alle Blöcke geschrieben. Spüle die Daten auf die Festplatte...")
    grf_g_mmap.flush()

    print(f"\n✅ Erfolgreich! Das Array wurde in der Datei '{filepath}' gespeichert.")