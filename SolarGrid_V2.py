#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 18 09:47:54 2024

@author: aawad
"""
"""
#Please make sure the vertical axes of the images and labels matches
#the selected images have to correspond to the split in the original folder only and not necessarily to the splits of other models
#Please place the labels inside the 'labels' folder in the root directory. the labels must have the same vertical resolution as the images.
"""
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
import glob
from combine_img import *
from generate_labels import generate_label
import pickle

#sudo apt install ttf-mscorefonts-installer # to install time new romans fonts
root_dir = "./"
extension = 'jpg'
save_dir = "./"
selected = ["16_png_jpg.rf.a80b83d233a6e0398c880d4e61e5b0b8.jpg"\
            ,"156_png_jpg.rf.f8dd5671376ad4cd08183d059b2517dd.jpg"\
            ,"204_png_jpg.rf.16131aea75cfc134d759ed2d91c4cbf2.jpg"#\
            #,"P1280991_png.rf.90e7e39b74d836b731bd7239f23da1cc.jpg"#\
            ,"P1280998_png.rf.73f9c5fdb7af2f747675a2a379f3a932.jpg"]
            
#selected = ["160_png_jpg.jpg"\
#            ,"165_png_jpg.jpg"\
#            ,"193_png_jpg.jpg"\
#            ,"P1311085_png.jpg"]

with open('../solar_predictions.pickle', 'rb') as f:
    All_Areas = pickle.load(f)    

#models = ['GT(Anno)', 'OBB', 'OBB(Conf)', 'Seg', 'Seg(Conf)']
#models = ['GT(Anno)', 'OBB', 'OBB(Conf)']
#models = ['GT(Anno)', 'Seg', 'Seg(Conf)']#, 'Seg with Conf', 'Seg']
#models = ['GT(SCP)', 'Approach 1(SCP)','Approach 2(SCP)']#, 'Seg with Conf', 'Seg']
models = ['GT Anno.', 'OBB(2Cls)', 'Seg(2Cls)', 'OBB(1Cls)', 'Seg(1Cls)']#, 'Seg with Conf', 'Seg']

titles_w = 606
titles_h = 100
filler = 60

title = []
title.append(generate_label([""], label_size=(100, 100))[0])
title.append(generate_label(["Sample #1"], label_size=(titles_w, titles_h), fontSize=50, rotation = 90)[0])#, rotation = 90
#title.append(generate_label([""], label_size=(filler, filler))[0])
title.append(generate_label(["Sample #2"], label_size=(titles_w, titles_h), fontSize=50, rotation = 90)[0])
#title.append(generate_label([""], label_size=(filler, filler))[0])
title.append(generate_label(["Sample #3"], label_size=(titles_w, titles_h), fontSize=50, rotation = 90)[0])
#title.append(generate_label([""], label_size=(filler, filler))[0])
title.append(generate_label(["Sample #4"], label_size=(titles_w, titles_h), fontSize=50, rotation = 90)[0])
#title.append(generate_label([""], label_size=(filler, filler))[0])
#title.append(generate_label(["Sample #5"], label_size=(titles_w, titles_h), fontSize=50, rotation = 90)[0])
#title.append(generate_label([""], label_size=(filler, filler))[0])
titles = combine_images(columns=1, space=20, images=title)




#filler = generate_label([""], label_size=(200, 200), fontSize=200)[0]
#full_title = combine_images(columns=2, space=20, images=[filler, titles])

images=[]
#images.append(generate_label(
#    [""], label_size=(full_title.size[1], 200), fontSize=200, rotation=90)[0])

"""
title = []
title.append(generate_label([""], label_size=(100, 100))[0])
title.append(generate_label(["Raw"], label_size=(titles_w, titles_h), fontSize=60, rotation = 90)[0])#, rotation = 90
title.append(generate_label(["GT Anno."], label_size=(titles_w, titles_h), fontSize=60, rotation = 90)[0])
titles = combine_images(columns=1, space=20, images=title)
samples = ['Sample #1', 'Sample #2', 'Sample #3', 'Sample #4']
for sample in samples:
    images.append(generate_label([sample], label_size=(
        titles_w, titles_h), fontSize=50)[0])
for model in models:
    for image in selected:
        images.append(Image.open(f'{root_dir}/{model}/{image}'))

images = combine_images(columns=len(samples), space=20, images = images)


figure = combine_images(columns=2, space=20, images=[titles, images])

"""

ext_title = []

ext_title.append(generate_label([""], label_size=(100, 100))[0])
ext_title.append(generate_label([''], label_size=(
    titles_w, titles_h), fontSize=50)[0])
ext_title.append(generate_label(['Approach 1'], label_size=(
    titles_w*2+20, titles_h), fontSize=60)[0])
ext_title.append(generate_label(['Approach 2'], label_size=(
    titles_w*2+20, titles_h), fontSize=60)[0])

ext_titles = combine_images(columns=4, space=20, images=ext_title)


for model in models:
    images.append(generate_label([model], label_size=(
        titles_w, titles_h), fontSize=50)[0])
for image in selected:
    for model in models:
        images.append(Image.open(f'{root_dir}/{model}/{image}'))

images = combine_images(columns=len(models), space=20, images = images)


figure = combine_images(columns=2, space=20, images=[titles, images])

figure = combine_images(columns=1, space=20, images=[ext_titles, figure])
    

"""
    for model in models:
        if model in All_Areas.keys():
            value = str(round(All_Areas[model][image], 2))
            images.append(generate_label([value], label_size=(
                titles_w, 60), fontSize=50)[0])
        else:
            images.append(generate_label([""], label_size=(
                titles_w, 60), fontSize=50)[0])
    """        



figure = np.asarray(figure)
plt.imsave(f'{save_dir}det_all_v2.jpeg',
           figure, cmap=None, format='jpeg')
