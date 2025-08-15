
import os
import random
import argparse

import yaml
import numpy as np
import torch
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from esda.moran import Moran
from libpysal.weights import DistanceBand
from sklearn.metrics import f1_score

from modules import resnet, network
from utils import yaml_config_hook, save_model 
from torch.utils.data import DataLoader
from datasets.SVI import TrainDataset, TestDataset
from evaluation.evaluation import get_y_preds_mapping, evaluate

from tqdm import tqdm
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.geometry import Point, Polygon
import contextily as ctx
from matplotlib.colors import ListedColormap
import matplotlib.cm as cm


def calculate_moran_index(df, coord_field='svi_location', label_field='adjusted_pred_label', threshold_distance_m=100):

        df['coordinates'] = df[coord_field].apply(eval)  
        df['geometry'] = df['coordinates'].apply(lambda x: Point(x[0], x[1]))  
        
        gdf = gpd.GeoDataFrame(df, geometry='geometry')
        
        gdf = gdf.set_crs("EPSG:4326")  # WGS84
        gdf = gdf.to_crs("EPSG:3857")  # Pseudo-Mercator
        
        weights_matrix = DistanceBand.from_dataframe(gdf, threshold=threshold_distance_m, alpha=-1, binary=False) 
        
        no_neighbors = sum(1 for neighbors in weights_matrix.weights.values() if len(neighbors) == 0)
        total_points = len(gdf)

        unique_labels = df[label_field].unique()
        moran_indices = []
        category_weights = []
        results = {}
        for label in unique_labels:
            gdf[label] = (gdf[label_field] == label).astype(int)  
            moran = Moran(gdf[label], weights_matrix)
            moran_indices.append(moran.I)
            label_weight = len(gdf[gdf[label_field] == label]) / total_points
            category_weights.append(label_weight)
        
        weighted_average_moran_I = np.average(moran_indices, weights=category_weights)
        
        results["Weighted Average Moran's I"] = weighted_average_moran_I
        
        return results


def meters_to_degrees(meters, lat):
    earth_radius = 6378137  
    lat_rad = np.radians(lat)
    deg_per_meter = 1 / ((2 * np.pi / 360) * earth_radius * np.cos(lat_rad))
    return meters * deg_per_meter

def create_grid(min_coord, max_coord, grid_size):
    min_lon, min_lat = min_coord
    max_lon, max_lat = max_coord

    grid_size_lon = meters_to_degrees(grid_size, (min_lat + max_lat) / 2)
    grid_size_lat = meters_to_degrees(grid_size, 0)
    x_grid = np.arange(min_lon, max_lon, grid_size_lon)
    y_grid = np.arange(min_lat, max_lat, grid_size_lat)
    polygons = []
    for x in x_grid:
        for y in y_grid:
            polygons.append(Polygon([(x, y), (x + grid_size_lon, y), (x + grid_size_lon, y + grid_size_lat), (x, y + grid_size_lat)]))
    grid = gpd.GeoDataFrame({'geometry': polygons})
    grid.set_crs(epsg=4326, inplace=True)  
    return grid

def assign_points_to_grid(df, grid):
    df['geometry'] = df['svi_location'].apply(lambda loc: Point(eval(loc)))
    gdf = gpd.GeoDataFrame(df, geometry='geometry')
    gdf.set_crs(epsg=4326, inplace=True)  
    joined = gpd.sjoin(gdf, grid, how='left', predicate='within')
    return joined

def classify_grid(joined, grid):
    mode_class = joined.groupby('index_right')['adjusted_pred_label'].agg(lambda x: x.mode()[0] if not x.mode().empty else np.nan)
    grid['adjusted_pred_label'] = mode_class
    grid = grid.dropna(subset=['adjusted_pred_label'])
    return grid

def plot_grid(grid, min_coord, max_coord, output_file='grid_map_plot_.png'):
    fig, ax = plt.subplots(figsize=(20, 20))
    cmap = ListedColormap(['#FFFFBE', '#B4D79E', '#E1E1E1', '#FF7F7F', '#C29ED7'])

    grid.plot(column='adjusted_pred_label', cmap=cmap, categorical=True, legend=True, alpha=1, ax=ax,
              legend_kwds={'bbox_to_anchor': (1, 1), 'loc': 'upper left'})
    
    ctx.add_basemap(ax, crs=grid.crs.to_string(), source=ctx.providers.CartoDB.Voyager)
    
    plt.xlim(min_coord[0], max_coord[0])
    plt.ylim(min_coord[1], max_coord[1])
    plt.savefig(output_file)
    plt.show()

def visualize_class_distribution(df, min_coord, max_coord, grid_size=100):
    grid = create_grid(min_coord, max_coord, grid_size)
    joined = assign_points_to_grid(df, grid)
    classified_grid = classify_grid(joined, grid)
    plot_grid(classified_grid, min_coord, max_coord)


if __name__ == "__main__":

    # params
    batch_size = 256
    num_workers = 8
    class_num = 5

    model_fp = '/path/to/your/trained/CCGP/modelFile'


    csv_path = "./datasets/svi_dataset_example.csv"
    train_dataset = TrainDataset(csv_path, mode = "predict")
    dataloader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True, shuffle=False, drop_last=False)

    test_csv_path = "./datasets/test_dataset_example.csv"

    parser = argparse.ArgumentParser()
    config = yaml_config_hook("config/config.yaml")

    for k, v in config.items():
        parser.add_argument(f"--{k}", default=v, type=type(v))

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    res = resnet.get_resnet(args.resnet)
    model = network.Network(res, args.feature_dim, class_num)

    model.load_state_dict(torch.load(model_fp, map_location=device.type)['net'])
    model.to(device)

    results = []

    total_steps = len(dataloader)

    print("total_steps: ", total_steps)

    for step, (x, img_paths) in enumerate(tqdm(dataloader, total=total_steps, desc="Processing Batches")):
        with torch.no_grad():
            x = x.to(device)
            c = model.forward_cluster(x)

            c = c.cpu().numpy()

            soft_label = model.forward_cluster_softlabel(x).detach().cpu().numpy()

            for img_path, pred_class, soft_l in zip(img_paths, c, soft_label.tolist()):
                results.append((img_path, pred_class, soft_l))

            torch.cuda.empty_cache()

    df = pd.DataFrame(results, columns=['img_path', 'predicted_class', 'soft_label'])

    test_df = pd.read_csv(test_csv_path) 

    mapping = {
            "Residential": 0,
            "Greenfield": 1,
            "Transportation": 2,
            "Commercial": 3,
            "Industrial":4
        }

    test_df['relabelled_class'] = [ mapping[_] for _ in test_df['relabelled']]

    ajusted_label_df = pd.merge(test_df, df[['img_path', 'predicted_class']], left_on='gsv_img', right_on='img_path').drop(columns = ["img_path"])
    adjust_mapping_dict = {int(k): int(v) for k, v in zip(list(range(0, 5)), get_y_preds_mapping(ajusted_label_df['relabelled_class'], ajusted_label_df['predicted_class'], 5))}
    data_all = pd.read_csv(csv_path)

    prediction_loc = pd.merge(df, data_all[['svi_path', 'svi_location']], left_on='img_path', right_on='svi_path').drop(columns = ["img_path"])
    prediction_loc['adjusted_pred_label'] = [ adjust_mapping_dict[_] for _ in prediction_loc['predicted_class']]


    # Moran'I 
    moran_index_res = calculate_moran_index(prediction_loc, label_field='adjusted_pred_label', threshold_distance_m=100)
    print(moran_index_res, flush =True)

    # Map Generation
    # Milan
    min_coord = (9.11869, 45.42468)
    max_coord = (9.25855, 45.51633)
    visualize_class_distribution(prediction_loc, min_coord, max_coord, grid_size=100)
    print("done")