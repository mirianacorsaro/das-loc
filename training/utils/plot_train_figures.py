import matplotlib.pyplot as plt
import numpy as np
import os
from pyproj import Transformer
import contextily as cx
from matplotlib.ticker import FuncFormatter


def visualize_all_predictions(preds, targets, epoch, save_path, uncerts):

    os.makedirs(save_path, exist_ok=True)

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    n_points = len(preds)
    colors = plt.cm.viridis(np.linspace(0, 1, n_points))

    for i in range(n_points):
        lat_true, lon_true, dp_true = targets[i, :3]
        lat_true = lat_true / 1000
        lon_true = lon_true / 1000

        lat_pred, lon_pred, dp_pred = preds[i, :3]
        lat_pred = lat_pred / 1000
        lon_pred = lon_pred / 1000

        ax.scatter(lat_true, lon_true, dp_true,
                   color=colors[i], s=40, edgecolors='none', label='True' if i == 0 else "")

        ax.scatter(lat_pred, lon_pred, dp_pred,
                   color=colors[i], s=80, edgecolors='black', linewidth=0.8, label='Predicted' if i == 0 else "")

        ax.plot([lat_true, lat_pred],
                [lon_true, lon_pred],
                [dp_true, dp_pred],
                color=colors[i], linestyle='--', linewidth=1, alpha=0.6)

    ax.set_xlabel('Latitude [km]')
    ax.set_ylabel('Longitude [km]')
    ax.set_zlabel('Depth [km]')
    ax.set_title(f'Validation Predictions - Epoch {epoch}')
    ax.legend()
    ax.invert_zaxis() 
    plt.tight_layout()
    plt.savefig(f"{save_path}/preds_epoch_{epoch+1}.png")
    plt.close()

def plot_individual_predictions(preds, targets, uncerts, rms, save_path, epoch, ids = None):
    """
    preds, targets, uncerts, rms: array-like [N, 5]
    - uncerts: deviazioni standard (positive)
    - rms:pred-target
    """

    sigma_lat_km   = uncerts[:, 0] / 1000.0
    sigma_lon_km   = uncerts[:, 1] / 1000.0
    sigma_depth_km = uncerts[:, 2]           
    sigma_mg       = uncerts[:, 3]
    sigma_time_sec = uncerts[:, 4]

    all_values = [sigma_lat_km, sigma_lon_km, sigma_depth_km, sigma_mg, sigma_time_sec]

    residuals = preds - targets  # [N, 5]
    rmse_lat_km   = np.sqrt(np.mean((residuals[:, 0] / 1000.0) ** 2))
    rmse_lon_km   = np.sqrt(np.mean((residuals[:, 1] / 1000.0) ** 2))
    rmse_depth_km = np.sqrt(np.mean((residuals[:, 2]) ** 2))
    rmse_mg       = np.sqrt(np.mean((residuals[:, 3]) ** 2))
    rmse_time_sec = np.sqrt(np.mean((residuals[:, 4]) ** 2))
    all_rmse = [rmse_lat_km, rmse_lon_km, rmse_depth_km, rmse_mg, rmse_time_sec]

    labels   = ['Latitude', 'Longitude', 'Depth', 'Magnitude', 'Time']
    labels_x = ['[km]', '[km]', '[km]', '', 's']

    fig, axs = plt.subplots(3, len(labels), figsize=(20, 14))

    targets[:, 0] = targets[:, 0] / 1000.0  
    targets[:, 1] = targets[:, 1] / 1000.0
    preds[:, 0]   = preds[:, 0] / 1000.0
    preds[:, 1]   = preds[:, 1] / 1000.0
    
    for i, label in enumerate(labels):
        axs[0, i].scatter(targets[:, i], preds[:, i], alpha=0.6, s=10, color='#AF3030')
        mn = min(targets[:, i].min(), preds[:, i].min())
        mx = max(targets[:, i].max(), preds[:, i].max())
        axs[0, i].plot([mn, mx], [mn, mx], linestyle='--', linewidth=1)
        axs[0, i].set_title(label)
        axs[0, i].set_xlabel('True')
        axs[0, i].set_ylabel('Predicted')
        axs[0, i].grid(True)

    for i, label in enumerate(labels):
        axs[1, i].hist(all_values[i], bins=30, edgecolor='black', color='#AF3030')
        axs[1, i].set_title(f'{label} σ')
        axs[1, i].set_xlabel(f'Uncertainty {labels_x[i]}')
        axs[1, i].set_ylabel('Frequency')
        axs[1, i].grid(True)
        
    for i, label in enumerate(labels):
        res_i = residuals[:, i]
        if i in (0, 1):
            res_i = res_i / 1000.0
        axs[2, i].hist(res_i, bins=30, edgecolor='black', color='#AF3030')
        axs[2, i].axvline(0.0, color='black', linestyle='--', linewidth=1)
        axs[2, i].set_title(f'{label} residuals')
        axs[2, i].set_xlabel(f'Residual {labels_x[i]}')
        axs[2, i].set_ylabel('Frequency')
        axs[2, i].grid(True)

    plt.suptitle(f'Prediction vs True – Epoch {epoch}')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, f'pred_vs_true_epoch_{epoch+1}.png'))
    plt.close()

    return all_values, all_rmse


def plot_map_events(geoms, mags):

    inv_transformer = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    
    def format_lon(x, pos):
        lon, _ = inv_transformer.transform(x, 0)
        return f"{lon:.3f}°"

    def format_lat(y, pos):
        _, lat = inv_transformer.transform(0, y)
        return f"{lat:.3f}°"


    min_lon, max_lon = 14.04, 14.19
    min_lat, max_lat = 40.77, 40.85

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    XMIN, YMIN = transformer.transform(min_lon, min_lat)
    XMAX, YMAX = transformer.transform(max_lon, max_lat)

    lons = [g[0] for g in geoms]
    lats = [g[1] for g in geoms]

    xs, ys = transformer.transform(lons, lats)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(YMIN, YMAX)
    ax.set_aspect('equal')

    cx.add_basemap(ax, crs="EPSG:3857", source=cx.providers.OpenStreetMap.Mapnik)

    ax.xaxis.set_major_formatter(FuncFormatter(format_lon))
    ax.yaxis.set_major_formatter(FuncFormatter(format_lat))

    mags_arr = np.array(mags)

    m_min = np.nanmin(mags_arr)
    m_max = np.nanmax(mags_arr)
    size_min = 30   
    size_max = 400   

    if m_max > m_min:
        sizes = size_min + (mags_arr - m_min) * (size_max - size_min) / (m_max - m_min)
    else:
        sizes = np.full_like(mags_arr, (size_min + size_max) / 2.0)

    sc = ax.scatter(
        xs,
        ys,
        c=mags_arr,
        cmap="viridis",
        s=sizes,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.5
    )

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Magnitude")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Earthquake Locations")

    plt.show()