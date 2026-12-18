from ConditionalFlowMatching import CFM
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from pymap3d import geodetic2ned, ned2geodetic
import folium
import colorsys

input_folder = "Output Trajectories"
n_training_samples = 20000

# Number between 1 and 1000
evaluation_trajectory_index = 25

# User flags
# To load training data and extract 120 second trajectories from the ADS-B data, set load_training_data = True.
load_training_data = False
# To run the main CFM training loop, set train = True.
train = False
# To validate the kinematic residual implementatoin against training data, set to True
check_kinematic_residual = False
# To plot the training trajectories on a satellite map, set to True
plot_training_trajectories = False
# To transform the full training trajectory base into local coordinates (lat/lon to NED), set to True.
transform_training_trajectories = False
# To evaluate the model on withheld data, set to True.
evaluate_withheld = False
# Number of time steps to predict (must match what was used for training)
num_time_steps = 12

center_lat = 33.76945
center_lon = -118.16689
m2ft = 3.28084
ms2knots = 1.94384
m2nmi = 0.000539957
    
def kinematic_loss(z_hat, t, c=None, debug=False):
    z_hat = z_hat.view(-1, num_time_steps, 7)  # Reshape to (batch_size, sequence_length, features)

    if c is not None:
        c = c.view(-1, 6)
        t0 = torch.zeros_like(c[:, :1])            
        first = torch.cat([t0, c], dim=1)            
        z_hat = torch.cat([first.unsqueeze(1), z_hat], dim=1) 
    
    data_t = z_hat[:, :, 0]
    data_x = z_hat[:, :, 1]
    data_y = z_hat[:, :, 2]
    data_h = z_hat[:, :, 3]
    data_vel = z_hat[:, :, 4]
    data_heading = z_hat[:, :, 5]
    data_vv = z_hat[:, :, 6]
    
    dx = torch.diff(data_x, dim=1) / m2nmi
    dy = torch.diff(data_y, dim=1) / m2nmi
    dz = torch.diff(data_h, dim=1) / m2ft
    dt = torch.diff(data_t, dim=1)
    
    # Average the other quantities
    data_vel = 0.5 * (data_vel[:, :-1] + data_vel[:, 1:]) / ms2knots
    data_vv = 0.5 * (data_vv[:, :-1] + data_vv[:, 1:]) / m2ft / 60
    
    dpsi = torch.remainder(data_heading[:, 1:] - data_heading[:, :-1] + 180, 360) - 180
    data_heading = data_heading[:, :-1] + 0.5 * dpsi
    
    R_x = dx - data_vel * torch.sin(torch.deg2rad(data_heading)) * dt
    R_y = dy - data_vel * torch.cos(torch.deg2rad(data_heading)) * dt
    R_z = dz - data_vv * dt
    
    if debug:
        print(f"Velocity:")
        print(f"R_x: {R_x}")
        print(f"R_y: {R_y}")
        print(f"R_z: {R_z}")
        print(f"dx: {dx}")
        print(f"kinematic dx: {data_vel * torch.sin(torch.deg2rad(data_heading)) * dt}")
    
    residual_squared_norm = torch.pow(R_x, 2) + torch.pow(R_y, 2) + torch.pow(R_z, 2)
        
    c_scale = 10
    weight_t = 0.5 * c_scale * t
    
    R_kinematic = weight_t * residual_squared_norm
    return torch.mean(R_kinematic)

directory = Path(__file__).resolve().parent

if transform_training_trajectories:
    input_folder = directory / "Output Trajectories"
    output_folder = directory / "Training Trajectories"
    output_folder.mkdir(parents=True, exist_ok=True)
    file_count = sum(1 for path in input_folder.glob("*.csv") if path.is_file())
    files = sorted(input_folder.glob("*.csv"))
    for ind in range(file_count):
        traj_full = pd.read_csv(files[ind])
        t = traj_full["time"]
        lat = traj_full["lat"]
        lon = traj_full["lon"]
        vel = traj_full["velocity"] * ms2knots
        heading = traj_full["heading"]
        vertrate = traj_full["vertrate"] * m2ft * 60 # fpm
        alt = traj_full["baroaltitude"] * m2ft
        y, x, _ = geodetic2ned(lat, lon, alt / m2ft, center_lat, center_lon, 0)
        y = y * m2nmi
        x = x * m2nmi
        
        traj = np.array([[t[j] - t[0], x[j], y[j], alt[j], vel[j], heading[j], vertrate[j]] for j in range(len(t))])
        output_path = output_folder / files[ind].name

        
if load_training_data:
    num_trajectories = 21000
    folder = directory / "Output Trajectories"
    file_count = sum(1 for path in folder.glob("*.csv") if path.is_file())
    files = sorted(folder.glob("*.csv"))

    trajectories = []
    traj_context = []
    valid_files = 0
    while (valid_files < num_trajectories):
        traj_length = 0
        while (traj_length < num_time_steps+1):
            file_ind = np.random.randint(0, file_count)
            traj_full = pd.read_csv(files[file_ind])
            traj_length = len(traj_full["time"])
        
        t = traj_full["time"]
        lat = traj_full["lat"]
        lon = traj_full["lon"]
        vel = traj_full["velocity"] * ms2knots
        heading = traj_full["heading"]
        vertrate = traj_full["vertrate"] * m2ft * 60 # fpm
        alt = traj_full["baroaltitude"] * m2ft
        y, x, _ = geodetic2ned(lat, lon, alt / m2ft, center_lat, center_lon, 0)
        y = y * m2nmi
        x = x * m2nmi
        
        start_ind = np.random.randint(0, traj_length - num_time_steps)
        context = np.array([x[start_ind], y[start_ind], alt[start_ind], vel[start_ind], heading[start_ind], vertrate[start_ind]])
        traj = np.array([[t[j] - t[start_ind], x[j], y[j], alt[j], vel[j], heading[j], vertrate[j]] for j in range(start_ind + 1, start_ind + num_time_steps + 1)])
        
        valid = True
        for i in range(1, num_time_steps+1):
            # Check that all times are 10 seconds apart (no missing ADS-B data)
            if t[i + start_ind] - t[start_ind] != i * 10:
                valid = False
                break
            # Check that position actually moves (remove bad data)
            if np.abs(x[i + start_ind] - x[i - 1 + start_ind]) / m2nmi < 1e-1:
                valid = False
                break
        if valid:
            traj_context.append(context)
            trajectories.append(traj)
            valid_files = valid_files + 1
            
        percent_done = 100 * valid_files / num_trajectories
        print(f"\rTrajectories parsed: {percent_done:6.0f}% ({valid_files}/{num_trajectories})",
        end="", flush=True)
        
    print()    
    # Save the training data
    trajectory_array = np.asarray(trajectories).reshape(num_trajectories, -1)
    pd.DataFrame(traj_context).to_csv(f"{directory}/training_context.csv", index=False, header=False)
    pd.DataFrame(trajectory_array).to_csv(f"{directory}/training_trajectories.csv", index=False, header=False)
    
df = pd.read_csv(f"{directory}/training_trajectories.csv", header=None, dtype=np.float32)
cf = pd.read_csv(f"{directory}/training_context.csv", header=None, dtype=np.float32)
training_data = torch.as_tensor(df.values[:n_training_samples, :], dtype=torch.float32)
conditioning_data = torch.as_tensor(cf.values[:n_training_samples, :], dtype=torch.float32)


if check_kinematic_residual:
    for index in range(0, n_training_samples):
        z_hat = training_data[index, :]
        c = conditioning_data[index, :]
        R_kinematic = kinematic_loss(z_hat, 1, c, debug=False)
        if R_kinematic > 1e5:
            print(f"Index: {index}:")
            #kinematic_loss(z_hat, 1, None, debug=True)
        
if plot_training_trajectories:
    satellite_map = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles=None )
    folium.TileLayer(
        tiles=("https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}"), attr="Esri World Imagery",
        name="Satellite", overlay=False, control=True).add_to(satellite_map)


    for i in range(n_training_samples):
        track = training_data[i, :]

        x = track[1::7] / m2nmi
        y = track[2::7] / m2nmi
        h = track[3::7] / m2ft
        
        lat, lon, alt = ned2geodetic(y, x, -h, center_lat, center_lon, 0)

        coordinates = [[lat[j], lon[j]] for j in range(0, num_time_steps)]

        red, green, blue = colorsys.hsv_to_rgb(i / n_training_samples, 0.85, 0.95)
        track_color = "#{:02x}{:02x}{:02x}".format(round(red * 255), round(green * 255), round(blue * 255))

        folium.PolyLine(locations=coordinates, color=track_color,
            weight=3, opacity=0.8).add_to(satellite_map)

        for point_number, coordinate in enumerate(coordinates, start=1):
            folium.CircleMarker(location=coordinate, radius=4, color=track_color, fill=True,
                fill_color=track_color, fill_opacity=0.9).add_to(satellite_map)

    folium.LayerControl().add_to(satellite_map)

    satellite_map.save(f"{directory}/training_trajectories.html")
    print("Map saved to training_trajectories.html")
    
    
dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on {dev}.")
model = CFM(h=512, output_path=f"{directory}/flight_trajectory_generation.pt", device=dev, n_param=0, n_feat=7)

epochs = 40000
if train:
    model.train(training_data, conditioning_data=conditioning_data, kinematic_loss_func=kinematic_loss, kinematic_weight=1e-8, 
                epochs=epochs, lambda_function=None, lambda_call_interval=1000, kinematic_loss_warmup=5000)

# Sample
n_samples = 20
model = CFM(h=512, output_path=f"{directory}/flight_trajectory_generation.pt", device=dev, n_param=0, n_feat=7)
model.model_init(training_data.shape[1], 6, 1e-3)
model.loadParameters(f"{directory}/flight_trajectory_generation.pt")

trajs = np.zeros((n_samples, 7*num_time_steps))

df = pd.read_csv(f"{directory}/training_trajectories.csv", header=None, dtype=np.float32)
cf = pd.read_csv(f"{directory}/training_context.csv", header=None, dtype=np.float32)
training_data = torch.as_tensor(df.values, dtype=torch.float32)
conditioning_data = torch.as_tensor(cf.values, dtype=torch.float32)
index = evaluation_trajectory_index + n_training_samples
c = conditioning_data[index:index + 1, :]

# Arbitrary initial condition
'''lat0 = 33.75
lon0 = -118.19000
h = 2000
V = 110
vv = 200
heading = 150
y, x, _ = geodetic2ned(lat0, lon0, h / m2ft, center_lat, center_lon, 0)
y = y * m2nmi
x = x * m2nmi
c = torch.tensor([[x, y, h, V, heading, vv]], dtype=torch.float32)'''

for i in range(n_samples):
    x = torch.randn(1, 7*num_time_steps)
    trajs[i, :] = model.sample(x, c).cpu()
    print(f"\rSampled trajectory: {i+1}/{n_samples}",
        end="", flush=True)

df = pd.DataFrame(
    np.concatenate([trajs, training_data[index, :].unsqueeze(0).cpu().numpy()], axis=0)
)
df.to_csv(f"{directory}/Generated Trajectories/test{index}.csv", index=False, header=False)
    
if evaluate_withheld:
    n_withheld_samples = 1000
    n_start = n_training_samples
    
    df = pd.read_csv(f"{directory}/training_trajectories.csv", header=None, dtype=np.float32)
    cf = pd.read_csv(f"{directory}/training_context.csv", header=None, dtype=np.float32)
    training_data = torch.as_tensor(df.values, dtype=torch.float32)
    conditioning_data = torch.as_tensor(cf.values, dtype=torch.float32)
    
    error_1_ave = np.zeros((n_withheld_samples, 1))
    error_5_ave = np.zeros((n_withheld_samples, 1))
    error_10_ave = np.zeros((n_withheld_samples, 1))
   
    error_1_best = np.zeros((n_withheld_samples, 1))
    error_5_best = np.zeros((n_withheld_samples, 1))
    error_10_best = np.zeros((n_withheld_samples, 1)) 
    for index in range(n_start, n_start + n_withheld_samples):
        c = conditioning_data[index:index + 1, :]
        traj = training_data[index, :]
        trajs = torch.zeros((10, 7*num_time_steps))
        for i in range(10):
            x = torch.randn(1, 7*num_time_steps)
            trajs[i, :] = model.sample(x, c).cpu()

        target = traj[-6:-4]
        error_1_ave[index - n_start] = torch.sqrt(torch.sum((trajs[0, -6:-4] - target) ** 2)).item()
        error_5_ave[index - n_start] = torch.sqrt(torch.sum((trajs[:5, -6:-4] - target) ** 2) / 5).item()
        error_10_ave[index - n_start] = torch.sqrt(torch.sum((trajs[:, -6:-4] - target) ** 2) / 10).item()
        
        sample_errors = torch.linalg.vector_norm(trajs[:, -6:-4] - target, dim=1)
        error_1_best[index - n_start] = sample_errors[:1].min().item()
        error_5_best[index - n_start] = sample_errors[:5].min().item()
        error_10_best[index - n_start] = sample_errors.min().item()
        
        print(index)
        
    df = pd.DataFrame(
        np.array([np.mean(error_1_ave), np.mean(error_5_ave), np.mean(error_10_ave),
                  np.mean(error_1_best), np.mean(error_5_best), np.mean(error_10_best), 
                  np.std(error_1_ave), np.std(error_5_ave), np.std(error_10_ave),
                  np.std(error_1_best), np.std(error_5_best), np.std(error_10_best)]).reshape(1, -1)
    )
    df.to_csv(f"{directory}/Generated Trajectories/withheld_evaluation.csv", index=False, header=False)
    
