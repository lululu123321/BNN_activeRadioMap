import torch
import numpy as np
import ray
import os
from attention_net import AttentionNet
from worker import Worker
from parameters import *
# os.environ["CUDA_VISIBLE_DEVICES"] = '2'

class Runner(object):
    """Actor object to start running simulation on workers.
    Gradient computation is also executed on this object."""

    def __init__(self, metaAgentID, groundtruth_path=None, tx_path=None, obstacle_path=None):
        self.groundtruth_path = groundtruth_path
        self.tx_path = tx_path
        self.obstacle_path = obstacle_path
        self.metaAgentID = metaAgentID
        self.device = torch.device('cuda') if USE_GPU else torch.device('cpu')
        self.localNetwork = AttentionNet(INPUT_DIM, EMBEDDING_DIM)
        self.localNetwork.to(self.device)

    def get_weights(self):
        return self.localNetwork.state_dict()

    def set_weights(self, weights):
        self.localNetwork.load_state_dict(weights)

    def singleThreadedJob(self, episodeNumber, budget_range, sample_size, sample_length):
        save_img = True if (SAVE_IMG_GAP != 0 and episodeNumber % SAVE_IMG_GAP == 0) else False
        #save_img = False
        worker = Worker(self.metaAgentID, self.localNetwork, episodeNumber, budget_range, sample_size, sample_length, self.device, save_image=save_img, greedy=False,
                        ground_truth_path=self.groundtruth_path, tx_path=self.tx_path, obstacle_path=self.obstacle_path)
        worker.work(episodeNumber)

        jobResults = worker.experience
        perf_metrics = worker.perf_metrics
        return jobResults, perf_metrics

    def job(self, global_weights, episodeNumber, budget_range, sample_size=SAMPLE_SIZE, sample_length=None):
        print("starting episode {} on metaAgent {}".format(episodeNumber, self.metaAgentID))
        # set the local weights to the global weight values from the master network
        self.set_weights(global_weights)

        jobResults, metrics = self.singleThreadedJob(episodeNumber, budget_range, sample_size, sample_length)

        info = {
            "id": self.metaAgentID,
            "episode_number": episodeNumber,
        }

        return jobResults, metrics, info

  
@ray.remote(num_cpus=3, num_gpus=0.125)
class RLRunner(Runner):
    def __init__(self, metaAgentID, groundtruth_path=None, tx_path=None, obstacle_path=None):
        super().__init__(metaAgentID, groundtruth_path, tx_path, obstacle_path)


if __name__=='__main__':
    ray.init()
    groundtruth_path = "/home/luvenn/RL_path/Dataset/gain/IRT2/666_1.png"
    obstacle_path = "/home/luvenn/RL_path/Dataset/png/buildings_complete/666.png"
    tx_path = "/home/luvenn/RL_path/Dataset/png/antennas/666_1.png"
    runner = RLRunner.remote(0, groundtruth_path, tx_path, obstacle_path)
    job_id = runner.singleThreadedJob.remote(1, BUDGET_RANGE, SAMPLE_SIZE, SAMPLE_LENGTH)
    out = ray.get(job_id)
    print(out[1])
