# CFM-based-Collision-Avoidance
AEROSP 552 Final Project Fall 2026
Nicholas Lototsky

The code for this project was implemented in Python so I could leverage code from my current research (ConditionalFlowMatching.py).

## Requirements:
The following packages are necessary to run this code (latest version for all):

torch

numpy

pandas

pymap3d

folium

## Files:
ConditionalFlowMatching.py : my existing implementation of CFM

training.py : training script (with several data validation options available through booleans set by the user)

evaluation.py : the TCAS and CFM-augmented TCAS model implementations

parser.py : an ADS-B data parsing script to extract training trajectories

PlottingScript.m : MATLAB script to generate plots for the paper

training_context.csv and training_trajectories.csv: the training data

The neural network trained parameters are excluded from this GitHub repo because they exceed the 100 MB file limit.
