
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
models_names = ["OBB", "OBB(1Cls)", "GT"] #Seg, OBB, GT OBB_1Class Seg_1Class

datasets = "./datasets"
checkpoints_dir = "./checkpoints"
save_dir = "./"
extension = '.jpg'
conf = 0.25 #confidence
iou = 0.3
classes = ["SP", "USP"]
no_pred_images = 0
selected = ["16_png_jpg.rf.a80b83d233a6e0398c880d4e61e5b0b8.jpg"\
            ,"156_png_jpg.rf.f8dd5671376ad4cd08183d059b2517dd.jpg"\
            ,"204_png_jpg.rf.16131aea75cfc134d759ed2d91c4cbf2.jpg"\
            ,"P1280991_png.rf.90e7e39b74d836b731bd7239f23da1cc.jpg"\
            ,"P1280998_png.rf.73f9c5fdb7af2f747675a2a379f3a932.jpg"]
            #,"P1311088_png.rf.7f3642681740d6b3045181b348a389eb.jpg"]

selected = ["173_png_jpg.rf.eef5c90948328f70ce7b29f75fc62a52.jpg"]
    
annotations_directory_path=f"{datasets}/GT/test/labels"
    
All_Areas = {}


def obb_to_mask(obb):
    if len(obb) == 4:
        obb.append(0)#set angle to zero in case evaluating for gt instead of obb
    mask = np.zeros((image_height, image_width), dtype=np.uint8)
    rect = ((obb[0], obb[1]), (obb[2], obb[3]), obb[4]*(180/np.pi)) #convert rad to deg angle
    box = cv2.boxPoints(rect)
    box = np.intp(box)
    return cv2.drawContours(mask, [box], 0, (255), thickness=cv2.FILLED)/255
      
        
def area_func(mask_SP, masks_USP):
    mask_SP = torch.from_numpy(mask_SP)
    masks_USP = torch.from_numpy(masks_USP)
    intersection = (mask_SP * masks_USP).sum()
    if intersection == 0:
        return 0.0
    #union = torch.logical_or(mask_SP, masks_USP).to(torch.int).sum()
    union = mask_SP.to(torch.int).sum()
    return (intersection / union).cpu().numpy().tolist()

def yolo_masks_to_obbs(masks):

    obbs = []
    
    for mask in masks:
        # Ensure the mask is of dtype uint8
        if mask.dtype != np.uint8:
            mask = (mask * 255).astype(np.uint8)
        
        # Find contours in the mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Fit an oriented bounding box to the contour
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)  # Get the four corners of the bounding box
            box = np.int_(box)        # Convert to integer coordinates
            
            # Flatten the coordinates and append
            obbs.append(box.flatten())
    
    # Convert the list to a NumPy array
    return np.array(obbs, dtype=np.float32)

def Amna_Area(mask, original_image):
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
    snow_ratio = 1 - (white_pixel_count / total_pixels) if total_pixels > 0 else 0
    return snow_ratio.tolist()
        


All_predictions = {}
ALL_gt = {}
All_masks_ious = {}
for model in models_names:
    All_masks=[]
    area = {}
    data = f"{datasets}/{model}"
    data_yaml = f"{data}/data.yaml"

    ds = sv.DetectionDataset.from_yolo(
        images_directory_path=f"{data}/test/images",
        annotations_directory_path=f"{data}/test/labels",
        data_yaml_path=data_yaml,
        force_masks=False
    )
    
    if model != "GT":
        infer_model = YOLO(f"{checkpoints_dir}/{model}.pt")
    
    predictions = {}
    gt = {}
    
    for image_name in tqdm(ds.image_paths): 
        base_image_name = os.path.splitext(os.path.basename(image_name))[0]+extension
        base_label_name = os.path.splitext(os.path.basename(image_name))[0]
        gt_image = cv2.imread(f'{datasets}/GT/test/images/{base_image_name}')
        gt_image = cv2.resize(gt_image, (608, 608))
        #if base_image_name not in selected:
            #continue
        

            
            
        if model != "GT":
            show_boxes=True
            if model == "Seg":
                show_boxes=True
            result = infer_model.predict(image_name, iou=iou, conf=conf, show=False, show_boxes=show_boxes, show_labels=True, save=False)[0] #, show_boxes=True
            
            if model == "OBB" or model == "OBB(1Cls)":
                result_ext = result.cpu().numpy().obb
                image_width = 608#result_ext.orig_shape[0]
                image_height = 608#result_ext.orig_shape[1]
                obbs = result_ext.xywhr
                obbs_list = obbs.tolist()
                classes = result_ext.cls
                classes = [int(clss) for clss in classes.tolist()]
                
            elif model == "Seg":
                result_ext = result.cpu().numpy()
                if result_ext.masks==None:
                    no_pred_images = no_pred_images + 1
                    continue
                image_width = 608#result_ext.orig_shape[0]
                image_height = 608#result_ext.orig_shape[1]
                obbs_list = result_ext.masks.data
                classes = result_ext.boxes.cls
                classes = [int(clss) for clss in classes.tolist()]

        else:
            #gt_image = ds.images[base_image_name]
            #resized_image = sv.resize_image(image=obbs_list, resolution_wh=(608, 608), keep_aspect_ratio=True)
            obbs_list = ds.annotations[image_name].mask
            classes = ds.annotations[image_name].class_id.tolist()
            image_width = 608#ds.images[image_name].shape[0]
            image_height = 608#ds.images[image_name].shape[1]
            
            anno_obbs = yolo_masks_to_obbs(obbs_list)
            anno_obbs = torch.from_numpy(anno_obbs)
            anno_cls = torch.from_numpy(ds.annotations[image_name].class_id)
            #result.obb.xywhr = anno_obbs    
            #result.obb.cls = torch.from_numpy(ds.annotations[image_name].class_id)


        
        
########################function################################################
     
        SP_indices = [i for i, x in enumerate(classes) if x == 0]
        USP_indices = [i for i, x in enumerate(classes) if x == 1]
        SP_obb = [obbs_list[ind] for ind in SP_indices]
        USP_obb = [obbs_list[ind] for ind in USP_indices]
        if model == "Seg" or model == "GT":
            masks_SP = SP_obb
            masks_USP = USP_obb
        elif model == "OBB" or model == "OBB(1Cls)":
            single_SP_mask = np.zeros((image_height, image_width), dtype=np.uint8)
            single_USP_mask = np.zeros((image_height, image_width), dtype=np.uint8)
            masks_SP=[]
            for obb in SP_obb:
                obb_mask = obb_to_mask(obb)
                masks_SP.append(obb_mask)
                single_SP_mask = np.logical_or(single_SP_mask, obb_mask)
                
            masks_USP=[]
            for obb in USP_obb:
                obb_mask = obb_to_mask(obb)
                masks_USP.append(obb_mask)
                single_USP_mask = np.logical_or(single_USP_mask, obb_mask)
########################################################################        
        
        masks_list = []
        masks_ious = []
        for sp_mask in masks_SP:
            #plt.figure()
            #plt.imshow(sp_mask)
            #plt.show() 
            masks = np.zeros((image_height, image_width), dtype=np.uint8)
            for usp_mask in masks_USP:
                mask = sp_mask * usp_mask
                masks = np.logical_or(masks, mask)
            iou_current = area_func(sp_mask, masks)
            if model == 'OBB(1Cls)':
                iou_current = Amna_Area(sp_mask, gt_image)
            masks_ious.append(iou_current)
            masks_list.append(masks)
            
            #plt.figure()
            #plt.imshow(masks)
            #plt.figure()
            #plt.imshow(ds.images[image_name])
            #plt.show() 
            print(iou_current)
            #time.sleep(3)
            plt.close('all')
        All_masks.extend(masks_ious)
        if len(masks_ious) != 0:
            area[base_image_name] = sum(masks_ious) / len(masks_ious)
        else:
            area[base_image_name] = 0
            #masks_ious = None
        
        if model != "GT":
            gt_image = None
            anno_obbs = None
            anno_cls = None
        result.plot(areas=masks_ious, show=False, font_size=30, save = True, filename = f"{model}/{base_image_name}", img=gt_image, anno_cls = anno_cls, anno_obbs=anno_obbs)#font_size=
    All_Areas[model] = area
    All_masks_ious[model] = All_masks
    
print('GT: ', round(sum(All_masks_ious['GT'])/len(All_masks_ious['GT']), 2))
print('OBB: ', round(sum(All_masks_ious['OBB'])/len(All_masks_ious['OBB']), 2))
print('OBB(1Cls): ', round(sum(All_masks_ious['OBB(1Cls)'])/len(All_masks_ious['OBB(1Cls)']), 2))
#print('Seg: ', round(sum(All_masks_ious['Seg'])/len(All_masks_ious['Seg']), 2))

with open(fr'{save_dir}/solar_predictions.pickle', 'wb') as handle:
    pickle.dump(All_Areas, handle, protocol=pickle.HIGHEST_PROTOCOL)
        #result.plot(labels = False, show= True, boxes= False)
        
        #print(iou_current)
        #plt.imshow(ds.images[image_name])
        #plt.show() 
        #plt.imshow(masks_list[0], cmap='gray')
        #plt.show()  
        
        #avg = sum(masks_ious)/len(masks_ious)
        #avg iou nms0.7_obb = 27%
        #avg iou nms0.3_obb = 25%
        
        #avg iou_gt = 23.72%

        
        
        
        
        
"""
        detections = sv.Detections(
            xyxy=result.prediction.bboxes_xyxy,
            confidence=result.prediction.confidence,
            class_id=result.prediction.labels.astype(int)
        )
        gt_per_image = sv.Detections(
            xyxy=ds.annotations[image_name].xyxy,
            class_id= ds.annotations[image_name].class_id
        )
        predictions[image_name] = detections
        gt[image_name] = gt_per_image
    All_predictions[model] = predictions      
    ALL_gt[model] = gt
        
with open(fr'{save_dir}/solar_predictions.pickle', 'wb') as handle:
    pickle.dump(All_predictions, handle, protocol=pickle.HIGHEST_PROTOCOL)
with open(fr'{save_dir}/solar_gt.pickle', 'wb') as handle:
    pickle.dump(ALL_gt, handle, protocol=pickle.HIGHEST_PROTOCOL)
    """

