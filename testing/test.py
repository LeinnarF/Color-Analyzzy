from PIL import Image
import numpy as np
from sklearn.cluster import KMeans

image_path = 'street.jpg'
n_colors = 10

# Load image and convert to RGB
img = Image.open(image_path).convert('RGB')

# Downsample the image for faster processing
img = img.resize((200,200), Image.LANCZOS)

# img.show()

# Turn to numpy array and reshape to (40000, 3)
pixels = np.array(img).reshape(-1, 3)

kmeans = KMeans(
    n_clusters=n_colors,
    init='k-means++',
    n_init=10,
    max_iter=300,
    random_state=42
)

kmeans.fit(pixels)

# Centroids are the dominant colors
centroids = kmeans.cluster_centers_.astype(int)
labels = kmeans.labels_
counts = np.bincount(labels)
orders = np.argsort(counts)[::-1]

palette = [tuple(centroids[i]) for i in orders]

# print("Dominant colors (RGB):", palette)

def rgp_to_hex(rgb):
    return '#{:02x}{:02x}{:02x}'.format(*rgb)

for i, color in enumerate(palette):
    hex_code = rgp_to_hex(color)
    print(f"Hex: {hex_code}")
