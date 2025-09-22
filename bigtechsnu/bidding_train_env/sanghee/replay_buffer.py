import random
from collections import namedtuple
import numpy as np
import torch
import pandas as pd
from copy import deepcopy
from operator import itemgetter 


Experience = namedtuple("Experience", field_names=["category","timestep","state", "result", "action", "reward", "done"])


class ReplayBuffer:
    """
    Reinforcement learning replay buffer for training data
    """

    def __init__(self):
        self.memory = []
        self.trj_idx=[]

    def push(self, category, timestep, state, result, action, reward, done):
        """saving an experience tuple"""
        experience = Experience(category, timestep, state, result, action, reward,  done)
        if timestep==1:
            self.trj_idx.append(len(self.memory))
        self.memory.append(experience)


    def sample_trj(self, trj_batch_size):
        start_ids = random.sample(self.trj_idx, trj_batch_size)
        cats=[]
        results=[]
        end_ids=[]
        for idx in start_ids:
            first=deepcopy(self.memory[idx].result)
            res=[np.zeros_like(first) for _ in range(48)]
            res[0]=first
            i=idx+1
            while self.memory[i].timestep>1 and self.memory[i].timestep<48 and self.memory[i].done==0:
                res[i-idx]=deepcopy(self.memory[i].result)
                i+=1
            cats.extend([self.memory[idx].category for _ in range(48)]) # [ batch*48 ]
            results.append(res) # [bat, 48, res]
            end_ids.append(i-1)
        cats=torch.FloatTensor(cats)
        # results=torch.FloatTensor(np.stack(results)).reshape(trj_batch_size*6, 8,len(first)) 
        results=torch.FloatTensor(np.stack(results)) # for whole-trajectory of 48
        return cats, results, start_ids, end_ids

    def sample_sar(self,trj_batch_size):
        """randomly sampling a batch of experiences"""
        _, results_48, starts, ends= self.sample_trj(trj_batch_size)
        ids=[]
        epi_ids=[]
        for i in range(len(starts)):
            epi_ids.append(len(ids))
            ids.extend(list(range(starts[i],ends[i]+1)))
        epi_ids.append(len(ids))
        
        tem = itemgetter(*ids)(self.memory)
        _, _, states, results, actions, rewards, dones = zip(*tem)
        states, results, actions, rewards,  dones = np.stack(states),np.stack(results), np.stack(actions), np.stack(rewards), np.stack(dones)
        states, results, actions, rewards,  dones = torch.FloatTensor(states),torch.FloatTensor(results), torch.FloatTensor(
            actions), torch.FloatTensor(rewards), torch.FloatTensor(dones)
        return states, results_48, actions, rewards, dones, epi_ids # result_48:[batch,48,res] vs [batch*npoints,dim]
    
    def save_buffer(self, path):
        df = pd.DataFrame.from_records(self.memory,
                columns=Experience._fields)
        df.to_csv(path,header=True,index=False)
    
    def change_done(self, state):
        if self.memory:
            self.memory[-1]=self.memory[-1]._replace(**{"next_state":state, "done":[0]})            
        else: pass

    def __len__(self):
        """return the length of replay buffer"""
        return len(self.memory)


if __name__ == '__main__':
    buffer = ReplayBuffer()
    for i in range(1000):
        buffer.push(np.array([1, 2, 3]), np.array(4), np.array(5), np.array([6, 7, 8]), np.array(0))
    print(buffer.sample(20))
