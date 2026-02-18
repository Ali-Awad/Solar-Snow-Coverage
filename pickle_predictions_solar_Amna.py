
import torch
from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np
import supervision as sv
import random
random.seed(10)
from PIL import Image
import os
import pandas as pd
from tqdm import tqdm
import pickle
import matplotlib.pyplot as plt
import time

#GT mode only works with SEG
#show_boxes for OBB should be True

#SUPERVISION DOES NOT LOAD A MATCHING IMAGE AND IMAGE_NAME 
models_names = "OBB_1Class_65ep"

datasets = "./datasets"
checkpoints_dir = "./checkpoints"
save_dir = "./"
extension = '.jpg'
conf = 0.25 #confidence
iou = 0.7
classes = ["SP"]
no_pred_images = 0
#28.924241218401868
#24.402843801805382 @iou0.7 :169 sp
#28.624130894068266 @iou0.3 :126 sp



All_Areas = []

image_path = '/home/aawad/Desktop/Ultralytics_YOLOv11/my_codes/datasets/Seg/test/images'

# Check if the file exists
if not os.path.exists(image_path):
    print("File does not exist:", image_path)
else:
    # Load the YOLOv11 model
    model = YOLO(f'{checkpoints_dir}/{models_names}.pt')  # Load your trained model

    # Run the prediction on the image
    results = model.predict(image_path, conf=0.5, iou=iou)

    # Load the original image
    

    # Extract masks and process them
    for result in results:
        masks = result.masks  # Access the masks if available
        original_image = cv2.imread(result.path)
        original_image = cv2.resize(original_image, (640, 640))
        
        
        
        obbs = result.obb.xywhr.cpu().numpy() 
        if obbs is not None:
            masks_SP=[]
            for obb in obbs:
                if len(obb) == 4:
                    obb.append(0)#set angle to zero in case evaluating for gt instead of obb
                mask = np.zeros((640, 640), dtype=np.uint8)
                rect = ((obb[0], obb[1]), (obb[2], obb[3]), obb[4]*(180/np.pi)) #convert rad to deg angle
                box = cv2.boxPoints(rect)
                box = np.intp(box)
                masks_SP.append(cv2.drawContours(mask, [box], 0, (255), thickness=cv2.FILLED)/255)
    
            
                #for i in range(len(masks_SP)):
                    #mask = masks.data[i].cpu().numpy()  # Get the mask for the i-th object
                for mask in masks_SP:
                    # Ensure the mask is binary (0s and 1s)
                    binary_mask = (mask > 0).astype(np.uint8) * 255  # Convert to binary mask (0s and 255s)
    
                    # Extract the ROI using the binary mask
                    roi = cv2.bitwise_and(original_image, original_image, mask=binary_mask)
    
                    # Convert the ROI to grayscale
                    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
                    # Create a binary mask where intensity is greater than 240
                    intensity_mask = (gray_roi > 180).astype(np.uint8) * 255  # Binary mask for intensity > 240
    
                    # Count the number of white pixels (255 in intensity mask)
                    white_pixel_count = np.sum(intensity_mask == 255)
    
                    # Calculate total number of pixels in the intensity mask
                    total_pixels = np.sum(binary_mask == 255)#binary_mask.size // binary_mask.shape[2] if binary_mask.ndim == 3 else binary_mask.size
    
                    # Calculate the snow ratio
                    snow_ratio = 100 * (white_pixel_count / total_pixels) if total_pixels > 0 else 0
                    
                    All_Areas.append(snow_ratio.tolist())
    """                
        if masks is not None:
            for i in range(len(masks.data)):
                mask = masks.data[i].cpu().numpy()  # Get the mask for the i-th object

                # Ensure the mask is binary (0s and 1s)
                binary_mask = (mask > 0).astype(np.uint8) * 255  # Convert to binary mask (0s and 255s)

                # Extract the ROI using the binary mask
                roi = cv2.bitwise_and(original_image, original_image, mask=binary_mask)

                # Convert the ROI to grayscale
                gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

                # Create a binary mask where intensity is greater than 240
                intensity_mask = (gray_roi > 180).astype(np.uint8) * 255  # Binary mask for intensity > 240

                # Count the number of white pixels (255 in intensity mask)
                white_pixel_count = np.sum(intensity_mask == 255)

                # Calculate total number of pixels in the intensity mask
                total_pixels = np.sum(binary_mask == 255)#binary_mask.size // binary_mask.shape[2] if binary_mask.ndim == 3 else binary_mask.size

                # Calculate the snow ratio
                snow_ratio = 100 * (white_pixel_count / total_pixels) if total_pixels > 0 else 0
                
                All_Areas.append(snow_ratio.tolist())
"""