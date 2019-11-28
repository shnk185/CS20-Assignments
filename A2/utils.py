""" Utils needed for the implementation in TensorFlow
of the paper A Neural Algorithm of Artistic Style (Gatys et al., 2016)

Created by Chip Huyen (chiphuyen@cs.stanford.edu)
CS20: "TensorFlow for Deep Learning Research"
cs20.stanford.edu

For more details, please read the assignment handout:
https://docs.google.com/document/d/1FpueD-3mScnD0SJQDtwmOb1FrSwo1NGowkXzMwPoLH4/edit?usp=sharing

"""

import os

# PIL is Python Imaging library
# Image is a module to load and save images
# ImageOps contains some ready made image operations
from PIL import Image, ImageOps
import numpy as np
import scipy.misc
import imageio
# six is the wrapper over the differences in py2 and py3
# urllib is a module that works with urls
from six.moves import urllib

# function to download
def download(download_link, file_name, expected_bytes):
    """ Download the pretrained VGG-19 model if it's not already downloaded """
    # if file already exists, exit
    if os.path.exists(file_name):
        print("VGG-19 pre-trained model is ready")
        return

    print("Downloading the VGG pre-trained model. This might take a while ...")
    # download the file using urllib library
    file_name, _ = urllib.request.urlretrieve(download_link, file_name)
    # gets file status
    file_stat = os.stat(file_name)
    # checks that no of bytes are as expected
    # else raises an exception
    if file_stat.st_size == expected_bytes:
        print('Successfully downloaded VGG-19 pre-trained model', file_name)
    else:
        raise Exception('File ' + file_name +
                        ' might be corrupted. You should try downloading it with a browser.')

# function to resize images to dimensions (height, width)
def get_resized_image(img_path, width, height, save=True):
    # opens the image and creates a Image object of it
    image = Image.open(img_path)
    # PIL is column major so you have to swap the places of width and height
    # resizes and crops input image
    # Image.ANTIALIAS is the resizing method, this method uses a high quality
    # downsampling filter
    image = ImageOps.fit(image, (width, height), Image.ANTIALIAS)
    # if want to save the image also
    if save:
        # split path by separator / (/home/Documents/image1.jpg) becomes ['home','Documents', 'image1.jpg']
        image_dirs = img_path.split('/')
        # replace filename (last element of list), so that list becomes ['home','Documents', 'resized_image1.jpg']
        image_dirs[-1] = 'resized_' + image_dirs[-1]
        # combine list elements with separator / to get path, like home/Documents/resized_image1.jpg
        out_path = '/'.join(image_dirs)
        # if image does not already exist, save it at this path
        if not os.path.exists(out_path):
            image.save(out_path)
    # convert resized image to np_array
    image = np.asarray(image, np.float32)
    # adds one dimension across axis 0
    return np.expand_dims(image, 0)

# function to generate white noise image, of dims width, height
# noise ration controls what fraction of noise is added to the image
def generate_noise_image(content_image, width, height, noise_ratio=0.6):
    # creates a noise image with min value -20, max value 20, of dims 1, height, width, 3
    # with samples drawn uniformly from [low, high)]
    noise_image = np.random.uniform(-20, 20, (1, height, width, 3)).astype(np.float32)
    # note that this is convex combination (coefficients sum to one) of the
    # noise image and the actual content
    return noise_image * noise_ratio + content_image * (1 - noise_ratio)

# utility to save image
# path = location of image
# image = data to be saved
def save_image(path, image):
    # to apply conv, we added the batch size dimension to the image, but we don't need it
    # while saving the image
    image = image[0]
    # sets value lower than lower limit = lower limit
    # higher than upper limit = upper limit
    image = np.clip(image, 0, 255).astype('uint8')
    # save the image
    imageio.imwrite(path, image)

def safe_mkdir(path):
    """ Create a directory if there isn't one already. """
    try:
        os.mkdir(path)
    except OSError:
        pass
