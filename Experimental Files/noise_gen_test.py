import numpy as np
from PIL import Image
sqr = 13
num_gen = 1
# Create 28x28 random RGB array
for i in range(0,num_gen):
    random_rgb = np.random.randint(0, 256, size=(sqr, sqr, 3), dtype=np.uint8)

    # Convert to image and save
    image = Image.fromarray(random_rgb, 'RGB')
    #image.save('random_28x28.png')
    image.show()  # Displays the image
