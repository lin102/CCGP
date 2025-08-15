import torchvision
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import torch.nn as nn
import torch.nn.functional as F

import random, os
import cv2
import os
import pandas as pd
from scipy.spatial import KDTree

import math
from math import radians, cos, sin, asin, sqrt, atan, pi, log, tan, exp, atan2, degrees, fabs
from sklearn.metrics.pairwise import haversine_distances
from tqdm import tqdm

from pyproj import Proj, Transformer
from ast import literal_eval


class GaussianBlur:
    def __init__(self, kernel_size, min=0.1, max=2.0):
        self.min = min
        self.max = max
        self.kernel_size = kernel_size

    def __call__(self, sample):
        sample = np.array(sample)
        prob = np.random.random_sample()
        if prob < 0.5:
            sigma = (self.max - self.min) * np.random.random_sample() + self.min
            sample = cv2.GaussianBlur(sample, (self.kernel_size, self.kernel_size), sigma)
        return sample


def get_spatial_nearest_neighbors(df, query_radius=500):

    df['positive_samples'] = None
    df['positive_sample_distance'] = None

    crs_transformer = Transformer.from_crs("epsg:4326", "epsg:3857")

    points = np.array([literal_eval(_) for _ in df['svi_location']])
    mercator_points = np.array([crs_transformer.transform(lat, lon) for lon, lat in points])

    tree = KDTree(mercator_points)

    all_positive_samples = []
    all_positive_sample_distances = []

    for i, row in tqdm(df.iterrows(), total=len(df)):

        lon, lat = literal_eval(row['svi_location'])
        point = crs_transformer.transform(lat, lon)
        
        indices = tree.query_ball_point(point, r=query_radius)

        positive_sample_idxs = []
        positive_sample_distances = []

        for idx in indices:
            if idx == i:
                continue
            
            distance = sqrt((point[0] - mercator_points[idx][0]) ** 2 + 
                            (point[1] - mercator_points[idx][1]) ** 2)
            
            if distance < query_radius: 
                positive_sample_idxs.append(idx)
                positive_sample_distances.append(distance)

        sorted_pairs = sorted(zip(positive_sample_distances, positive_sample_idxs))
        sorted_distances, sorted_idxs = zip(*sorted_pairs) if sorted_pairs else ([], [])
        
        all_positive_samples.append(list(sorted_idxs))
        all_positive_sample_distances.append(list(sorted_distances))

    df['positive_samples'] = all_positive_samples
    df['positive_sample_distance'] = all_positive_sample_distances

    return df


class TrainDataset(Dataset):

    def __init__(self, csv_file, top_k=1,size=512, mode="train"):

        self.dataframe = pd.read_csv(csv_file)

        self.top_k= int(top_k)
        self.size = size
        self.mode = mode

        self.dataframe = get_spatial_nearest_neighbors(self.dataframe)
            
        s= 1.0
        self.aug_transform = T.Compose([
            T.ToTensor(), 
            T.Resize(size, antialias=True),   
        
            T.RandomResizedCrop(size, antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomApply([torchvision.transforms.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.ToPILImage(), 
            GaussianBlur(kernel_size=65),
            T.ToTensor(),  
    ])

        self.test_transform = T.Compose([
            T.ToTensor(), 
            T.Resize(size, antialias=True),  
    ])
        

    def __getitem__(self, index):

        img_dir = "./data"
    
        anchor_path = self.dataframe.loc[index, "svi_path"]

        anchor_img = Image.open(os.path.join(img_dir, anchor_path)).convert('RGB')  
        anchor_i = self.aug_transform(anchor_img)
        anchor_j = self.aug_transform(anchor_img)
                
        anchors = [anchor_i, anchor_j]
        anchors = torch.stack(anchors) 

        positives= []

        top_k_neighbors = self.dataframe.loc[index, "positive_samples"][:self.top_k]
        neighbor_path = self.dataframe.loc[random.choice(top_k_neighbors), 'svi_path']

        neighbor_img = Image.open(os.path.join(img_dir, neighbor_path)).convert('RGB') 
        neighbor_i = self.aug_transform(neighbor_img)
        positives.append(neighbor_i)

        neighbor_j = self.aug_transform(neighbor_img)
        positives.append(neighbor_j)

        positives = torch.stack(positives) 
    
        if self.mode == "train":
            return anchors, positives

        elif self.mode == "predict":
            image = self.test_transform(anchor_img)
            return image, anchor_path
        
        else:
            raise ValueError("Invalid mode")
        

    def __len__(self):
        return len(self.dataframe)


class TestDataset(Dataset):
    def __init__(self, csv_file, size=512, transform=None):
    
        labelled_df = pd.read_csv(csv_file)
        self.dataframe = labelled_df
        
        self.val_transform = T.Compose([
            T.ToTensor(),  
            T.Resize(size, antialias=True),  
    ])

    def __getitem__(self, index):
        
        img_dir = "./data/"

        anchor_path = self.dataframe.loc[index, "gsv_img"]        
        anchor_img = Image.open(img_dir+anchor_path).convert('RGB')  
        anchor_img = self.val_transform(anchor_img)
        
        mapping = {
            "Residential": 0,
            "Greenfield": 1,
            "Transportation": 2,
            "Commercial": 3,
            "Industrial":4
        }
        
        mapped_landuse = mapping[self.dataframe.loc[index, "label"]]   
        
        return anchor_img, mapped_landuse

    def __len__(self):
        return len(self.dataframe)