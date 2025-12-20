import torch
from attention_net import AttentionNet
from parameters import *
from worker import Worker
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

groundtruth_path = "/home/luvenn/RL_path/Dataset/gain/IRT2/641_9.png"
obstacle_path    = "/home/luvenn/RL_path/Dataset/png/buildings_complete/641.png"
tx_path          = "/home/luvenn/RL_path/Dataset/png/antennas/666_1.png"
checkpoint_path  = f"{model_path}/checkpoint.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AttentionNet(INPUT_DIM, EMBEDDING_DIM).to(device)

checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint["model"])
model.eval()

worker = Worker(
    metaAgentID     = 1,
    localNetwork    = model,
    global_step     = 0,
    budget_range    = (1.3, 1.5),
    sample_length   = SAMPLE_LENGTH,
    device          = device,
    greedy          = True,               
    save_image      = True,              
    obstacle_path   = obstacle_path,
    ground_truth_path = groundtruth_path,
    tx_path         = tx_path
)

worker.run_episode(0)