from ConditionalFlowMatching import CFM
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from pymap3d import geodetic2ned, ned2geodetic

directory = Path(__file__).resolve().parent
dev = "cuda" if torch.cuda.is_available() else "cpu"

center_lat = 33.76945
center_lon = -118.16689
m2ft = 3.28084
ms2knots = 1.94384
m2nmi = 0.000539957

tau_factor = 1

def main():
    scenario_file = "Evaluation Scenarios/IFRIFR3.xlsx"
    output_path = "Evaluation Scenarios/IFRIFR3_results.csv"
    model = CFM(h=512, output_path=f"{directory}/flight_trajectory_generation.pt", device=dev, n_param=0, n_feat=7)
    model.model_init(84, 6, 1e-3)
    model.loadParameters(f"{directory}/flight_trajectory_generation.pt")

    # Simulate TCAS vs. CFM model
    data = pd.read_excel(f"{directory}/{scenario_file}", header=None)
    length = len(data)
    alert1 = [None] * length
    alert2 = [None] * length
    tau = [None] * length
    slantRange = [None] * length
    alert1_cfm = [None] * length
    alert2_cfm = [None] * length
    for i in range(length):
        row = data.iloc[i, 1:14]
        a1, a2, t, sr = TCAS(*row.tolist())
        alert1[i] = a1
        alert2[i] = a2
        tau[i] = t
        slantRange[i] = sr
        
        a1_cfm, a2_cfm = CFM_tcas(*row.tolist(), model)
        alert1_cfm[i] = a1_cfm
        alert2_cfm[i] = a2_cfm
        print(i)

    transformed = pd.DataFrame(data)
    transformed["alert1"] = alert1
    transformed["alert2"] = alert2
    transformed["tau"] = tau
    transformed["slantRange"] = slantRange
    transformed["alert1_cfm"] = alert1_cfm
    transformed["alert2_cfm"] = alert2_cfm
    transformed.to_csv(f"{directory}/{output_path}", index=False, header=False)
    
def CFM_tcas(x1, y1, h1, V1, head1, vv1, x2, y2, h2, V2, head2, vv2, model, n_samples=10):
    c1 = torch.tensor([[x1, y1, h1, V1, head1, vv1]], dtype=torch.float32)
    c2 = torch.tensor([[x2, y2, h2, V2, head2, vv2]], dtype=torch.float32)
    trajs1 = np.zeros((n_samples, 7*12))
    trajs2 = np.zeros((n_samples, 7*12))

    for i in range(n_samples):
        x = torch.randn(1, 7*12)
        trajs1[i, :] = model.sample(x, c1).cpu()
        x = torch.randn(1, 7*12)
        trajs2[i, :] = model.sample(x, c2).cpu()
    
    # For each pair of trajectories, compute chance of NMAC:
    minHorDistances = np.zeros((n_samples, n_samples))
    minVertDistances = np.zeros((n_samples, n_samples))

    taus = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in range(n_samples):
            x_1 = np.array([trajs1[i, 7*k+1] for k in range(12)])
            x_1 = np.concatenate((np.array([x1]), x_1))
            y_1 = np.array([trajs1[i, 7*k+2] for k in range(12)])
            y_1 = np.concatenate((np.array([y1]), y_1))
            h_1 = np.array([trajs1[i, 7*k+3] for k in range(12)]) / m2ft * m2nmi
            h_1 = np.concatenate((np.array([h1 / m2ft * m2nmi]), h_1))
            x_2 = np.array([trajs2[j, 7*k+1] for k in range(12)])
            x_2 = np.concatenate((np.array([x2]), x_2))
            y_2 = np.array([trajs2[j, 7*k+2] for k in range(12)])
            y_2 = np.concatenate((np.array([y2]), y_2))
            h_2 = np.array([trajs2[j, 7*k+3] for k in range(12)]) / m2ft * m2nmi
            h_2 = np.concatenate((np.array([h2 / m2ft * m2nmi]), h_2))

            
            dist = np.sqrt((x_1 - x_2)**2 + (y_1 - y_2)**2 + (h_1 - h_2)**2)
            min_index = np.argmin(dist)
            minHorDistances[i, j] = np.sqrt((x_1[min_index] - x_2[min_index] )**2 + (y_1[min_index] - y_2[min_index] )**2)
            minVertDistances[i, j] = np.sqrt((h_1[min_index]  - h_2[min_index] )**2) * m2ft / m2nmi
            taus[i, j] = np.argmin(dist) * 10
            
    alert1 = "CoC"
    alert2 = "CoC"
    # Alert for Aircraft 1
    threshhold = 50
    taus = taus / tau_factor
    if h1 < 1000:
        if np.count_nonzero((minHorDistances[taus <= 20] <= 0.3) & (minVertDistances[taus <= 20] <= 850)) >= threshhold:
            alert1 = "TA"
    elif h1 < 2350:
        if np.count_nonzero((minHorDistances[taus <= 25] <= 0.33) & (minVertDistances[taus <= 25] <= 850)) >= threshhold:
            alert1 = "TA"
        if np.count_nonzero((minHorDistances[taus <= 15] <= 0.2) & (minVertDistances[taus <= 15] <= 600)) >= threshhold:
            alert1 = "RA"   
    elif h1 < 5000:
        if np.count_nonzero((minHorDistances[taus <= 30] <= 0.48) & (minVertDistances[taus <= 30] <= 850)) >= threshhold:
            alert1 = "TA"
        if np.count_nonzero((minHorDistances[taus <= 20] <= 0.35) & (minVertDistances[taus <= 20] <= 600)) >= threshhold:
            alert1 = "RA"   
    elif h1 < 10000:
        if np.count_nonzero((minHorDistances[taus <= 40] <= 0.75) & (minVertDistances[taus <= 40] <= 850)) >= threshhold:
            alert1 = "TA"
        if np.count_nonzero((minHorDistances[taus <= 25] <= 0.55) & (minVertDistances[taus <= 25] <= 600)) >= threshhold:
            alert1 = "RA"   
    elif h1 < 20000:
        if np.count_nonzero((minHorDistances[taus <= 45] <= 1) & (minVertDistances[taus <= 45] <= 850)) >= threshhold:
            alert1 = "TA"
        if np.count_nonzero((minHorDistances[taus <= 30] <= 0.8) & (minVertDistances[taus <= 30] <= 600)) >= threshhold:
            alert1 = "RA"         
    # Alert for Aircraft 2
    if h2 < 1000:
        if np.count_nonzero((minHorDistances[taus <= 20] <= 0.3) & (minVertDistances[taus <= 20] <= 850)) >= threshhold:
            alert2 = "TA"
    elif h2 < 2350:
        if np.count_nonzero((minHorDistances[taus <= 25] <= 0.33) & (minVertDistances[taus <= 25] <= 850)) >= threshhold:
            alert2 = "TA"
        if np.count_nonzero((minHorDistances[taus <= 15] <= 0.2) & (minVertDistances[taus <= 15] <= 600)) >= threshhold:
            alert2 = "RA"   
    elif h2 < 5000:
        if np.count_nonzero((minHorDistances[taus <= 30] <= 0.48) & (minVertDistances[taus <= 30] <= 850)) >= threshhold:
            alert2 = "TA"
        if np.count_nonzero((minHorDistances[taus <= 20] <= 0.35) & (minVertDistances[taus <= 20] <= 600)) >= threshhold:
            alert2 = "RA"   
    elif h2 < 10000:
        if np.count_nonzero((minHorDistances[taus <= 40] <= 0.75) & (minVertDistances[taus <= 40] <= 850)) >= threshhold:
            alert2 = "TA"
        if np.count_nonzero((minHorDistances[taus <= 25] <= 0.55) & (minVertDistances[taus <= 25] <= 600)) >= threshhold:
            alert2 = "RA"   
    elif h2 < 20000:
        if np.count_nonzero((minHorDistances[taus <= 45] <= 1) & (minVertDistances[taus <= 45] <= 850)) >= threshhold:
            alert2 = "TA"
        if np.count_nonzero((minHorDistances[taus <= 30] <= 0.8) & (minVertDistances[taus <= 30] <= 600)) >= threshhold:
            alert2 = "RA" 
    return alert1, alert2
    
def TCAS(x1, y1, h1, V1, head1, vv1, x2, y2, h2, V2, head2, vv2):
    plane1 = np.array([y1, x1, -h1 / m2ft * m2nmi])
    plane2 = np.array([y2, x2, -h2 / m2ft * m2nmi])

    slantRangeVector = plane1 - plane2
    slantRangeNMI = np.linalg.norm(slantRangeVector)
    head1 = np.deg2rad(head1)
    head2 = np.deg2rad(head2)
    V1_vec = np.array([V1 * np.cos(head1), V1 * np.sin(head1), -vv1 / 60 / m2ft * ms2knots])
    V2_vec = np.array([V2 * np.cos(head2), V2 * np.sin(head2), -vv2 / 60 / m2ft * ms2knots])

    closureRateKts = (np.dot(V2_vec, slantRangeVector) - np.dot(V1_vec, slantRangeVector)) / slantRangeNMI
    tau = slantRangeNMI / closureRateKts * 3600

    
    dr = slantRangeVector     
    dv = V1_vec - V2_vec         

    dv_h2 = np.dot(dv[:2], dv[:2])
    t_cpa = max(0.0, -np.dot(dr[:2], dv[:2]) / dv_h2) if dv_h2 > 1e-9 else 0.0

    sep = dr + dv * t_cpa          
    minHorizontalSeparationNMI = np.linalg.norm(sep[:2])
    minVerticalSeparationFT = abs(sep[2]) / m2nmi * m2ft
    
    alert1 = "CoC"
    alert2 = "CoC"
    # Alert for Aircraft 1
    tau = tau / tau_factor
    if tau < 0:
        return alert1, alert2, tau, slantRangeNMI
    if h1 < 1000:
        if minHorizontalSeparationNMI <= 0.3 and minVerticalSeparationFT <= 850 and tau <= 20:
            alert1 = "TA"
    elif h1 < 2350:
        if minHorizontalSeparationNMI <= 0.33 and minVerticalSeparationFT <= 850 and tau <= 25:
            alert1 = "TA" 
        if minHorizontalSeparationNMI <= 0.2 and minVerticalSeparationFT <= 600 and tau <= 15:
            alert1 = "RA"         
    elif h1 < 5000:
        if minHorizontalSeparationNMI <= 0.48 and minVerticalSeparationFT <= 850 and tau <= 30:
            alert1 = "TA" 
        if minHorizontalSeparationNMI <= 0.35 and minVerticalSeparationFT <= 600 and tau <= 20:
            alert1 = "RA"  
    elif h1 < 10000:
        if minHorizontalSeparationNMI <= 0.75 and minVerticalSeparationFT <= 850 and tau <= 40:
            alert1 = "TA" 
        if minHorizontalSeparationNMI <= 0.55 and minVerticalSeparationFT <= 600 and tau <= 25:
            alert1 = "RA"          
    elif h1 < 20000:
        if minHorizontalSeparationNMI <= 1 and minVerticalSeparationFT <= 850 and tau <= 45:
            alert1 = "TA" 
        if minHorizontalSeparationNMI <= 0.8 and minVerticalSeparationFT <= 600 and tau <= 30:
            alert1 = "RA"  
    # Alert for Aircraft 2
    if h2 < 1000:
        if minHorizontalSeparationNMI <= 0.3 and minVerticalSeparationFT <= 850 and tau <= 20:
            alert2 = "TA"
    elif h2 < 2350:
        if minHorizontalSeparationNMI <= 0.33 and minVerticalSeparationFT <= 850 and tau <= 25:
            alert2 = "TA" 
        if minHorizontalSeparationNMI <= 0.2 and minVerticalSeparationFT <= 600 and tau <= 15:
            alert2 = "RA"         
    elif h2 < 5000:
        if minHorizontalSeparationNMI <= 0.48 and minVerticalSeparationFT <= 850 and tau <= 30:
            alert2 = "TA" 
        if minHorizontalSeparationNMI <= 0.35 and minVerticalSeparationFT <= 600 and tau <= 20:
            alert2 = "RA"  
    elif h2 < 10000:
        if minHorizontalSeparationNMI <= 0.75 and minVerticalSeparationFT <= 850 and tau <= 40:
            alert2 = "TA" 
        if minHorizontalSeparationNMI <= 0.55 and minVerticalSeparationFT <= 600 and tau <= 25:
            alert2 = "RA"          
    elif h2 < 20000:
        if minHorizontalSeparationNMI <= 1 and minVerticalSeparationFT <= 850 and tau <= 45:
            alert2 = "TA" 
        if minHorizontalSeparationNMI <= 0.8 and minVerticalSeparationFT <= 600 and tau <= 30:
            alert2 = "RA" 
    return alert1, alert2, tau, slantRangeNMI

if __name__ == "__main__":
    main()