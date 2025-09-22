import torch.nn as nn
import torch
import torch.nn.functional as F
from torch.optim import Adam
import numpy as np
import torch
from copy import deepcopy
import os

class GRU(nn.Module):
    '''
    GRU for auction info
    '''

    def __init__(self, dim_observation, dim_hidden=[32, 8, 4]):
        super(GRU, self).__init__()
        self.dim_observation = dim_observation
        self.dim_hidden=dim_hidden

        self.gru1=nn.GRU(self.dim_observation,dim_hidden[0],batch_first=True)
        self.gru2=nn.GRU(dim_hidden[0] ,dim_hidden[1],batch_first=True)
        self.gru3=nn.GRU(dim_hidden[1],dim_hidden[2],batch_first=True)

    # obs: batch_size * obs_dim
    def forward(self, res):

        out1, _ =self.gru1(res)
        out2, _ =self.gru2(out1)
        out3, h3=self.gru3(out2)
            
        return out3, h3
    
    def get_single_hiddens(self, res, h):

        out1, _=self.gru1(res, h[0])
        out2, _ = self.gru2(out1, h[1])
        out3, _ = self.gru3(out2, h[2])

        return out1.detach(), out2.detach(), out3.detach()

class Classifier(nn.Module):
    '''
    Classifier of Category
    '''

    def __init__(self,  dim_observation, dim_hidden=[32, 8, 4]):
        super(Classifier, self).__init__()
        self.dim_observation = dim_observation
        self.dim_hidden=dim_hidden

        self.gru=GRU(self.dim_observation,self.dim_hidden)
        self.fc=nn.Linear(self.dim_hidden[2],6)

    def export_GRU(self):
        return deepcopy(self.gru)
    
    def forward(self, res):
        # if not h:
        #     h=[torch.zeros((res.size(0),res.size(1),dim_h)) for dim_h in self.dim_hidden]
        #     print(len(h),h[0].size(), res.size())
        out_gru, _ = self.gru(res) # [batch*6, 8, hidden] or [batch, 48, hidden]
        bat, seq, hid= out_gru.size()
        out_gru=out_gru.reshape(bat*seq,hid)
        out_lin = self.fc(out_gru)
        pred=nn.Softmax(dim=1)(out_lin)
        
        return pred
    
class Q(nn.Module):

    def __init__(self, dim_observation, dim_hidden, dim_action):
        super(Q, self).__init__()
        self.dim_observation = dim_observation
        self.dim_hidden= dim_hidden
        self.dim_action=dim_action

        self.obs_FC = nn.Linear(self.dim_observation+self.dim_hidden, 100)
        self.FC1 = nn.Linear(100+self.dim_action, 100)
        self.FC2 = nn.Linear(100, 10)
        self.FC3 = nn.Linear(10, 1)

    # obs: batch_size * obs_dim
    def forward(self, obs, hid, acts):
        state=torch.cat([obs, hid], dim=-1)
        obs_embedding = self.obs_FC(state)
        embedding = torch.cat([obs_embedding, acts], dim=-1)
        q = self.FC3(F.relu(self.FC2(F.relu(self.FC1(embedding)))))
        return q

class Actor(nn.Module):

    def __init__(self, dim_observation, dim_hidden):
        super(Actor, self).__init__()
        self.dim_observation = dim_observation
        self.dim_hidden= dim_hidden
        self.obs_FC = nn.Linear(self.dim_observation+self.dim_hidden, 100)
        self.FC1 = nn.Linear(100, 50)
        self.FC2 = nn.Linear(50, 10)
        self.FC3 = nn.Linear(10, 1)

    # obs: batch_size * obs_dim
    def forward(self, obs, hid):
        state=torch.cat([obs, hid], dim=-1)
        obs_embedding = self.obs_FC(state)
        a = self.FC3(F.relu(self.FC2(F.relu(self.FC1(obs_embedding)))))
        action=torch.tanh(a)
        return action

class Model(nn.Module):
    def __init__(self, dim_obs=6, dim_result=13, dim_actions=1, dim_hidden=[32,8,4], cls_lr=1e-4, q_lr=1e-4, a_lr=1e-5,
                 random_seed=1):
        super().__init__()
        self.obs_dim=dim_obs
        self.res_dim=dim_result
        self.act_dim=dim_actions
        self.hidden_dim=dim_hidden

        self.cls_lr=cls_lr
        self.q_lr=q_lr
        self.a_lr=a_lr

        self.random_seed=random_seed
        torch.random.manual_seed(self.random_seed)

        self.classifier=Classifier(self.res_dim, self.hidden_dim)
        self.critic=Q(self.obs_dim,self.hidden_dim[-1], self.act_dim)
        self.actor=Actor(self.obs_dim, self.hidden_dim[-1])

        self.cls_optimizer = Adam(self.classifier.parameters(), lr=self.cls_lr)
        self.critic_optimizer = Adam(self.critic.parameters(), lr=self.q_lr)
        self.actor_optimizer = Adam(self.actor.parameters(), lr=self.a_lr)
        
        self.device='cpu'
        self.use_cuda = torch.cuda.is_available()
        if self.use_cuda:
            self.classifier.cuda()
            self.critic.cuda()
            self.actor.cuda()
            self.device=torch.device('cuda')
        print("DEVICE:", self.device)

    def cls_step(self, cats, trjs):
        # [bat, seq, res]
        criterion=nn.CrossEntropyLoss()
        cat_pred=self.classifier(trjs.to(self.device)) # [bat*6*8, ncat]
        
        bat, seq, res= trjs.size()
        trjs_flat=trjs.reshape(bat*seq, res)
        zero_ids=torch.all(trjs_flat==0, dim=1)

        cats=cats[~zero_ids].long().to(self.device)
        cat_pred=cat_pred[~zero_ids]
        loss=criterion(cat_pred, cats)

        self.cls_optimizer.zero_grad()
        loss.backward()
        self.cls_optimizer.step()

        return loss.cpu().detach().numpy()
    
    def rl_step(self, states, hiddens, actions, rewards, dones, batch_size, mstep_num):
        
        xact_ids=(actions==999).squeeze()
        states=states[~xact_ids]
        hiddens=hiddens[~xact_ids]
        actions=actions[~xact_ids]
        rewards=rewards[~xact_ids]
        critic_criterion=nn.MSELoss()
        qloss_sum, aloss_sum=0, 0
        for _ in range(mstep_num):
            sample_idx= np.random.randint(0,states.size(0),size=batch_size)
            sample_s, sample_h, sample_a, sample_r = states[sample_idx], hiddens[sample_idx], actions[sample_idx], rewards[sample_idx]
            
            ret_pred=self.critic(sample_s, sample_h, sample_a)
            self.critic_optimizer.zero_grad()
            qloss=critic_criterion(ret_pred, sample_r)
            qloss.backward()
            self.critic_optimizer.step()
            qloss_sum+=qloss.cpu().detach().numpy()


            act_pred=self.actor(sample_s, sample_h)
            act_pred=torch.clamp(act_pred,-0.3, 0.3)
            self.actor_optimizer.zero_grad()
            aloss=-self.critic(sample_s, sample_h, act_pred).mean()
            aloss.backward()
            self.actor_optimizer.step()
            aloss_sum+=aloss.cpu().detach().numpy()

        return qloss_sum/mstep_num, aloss_sum/mstep_num





    def save_model(self, save_path, only_cls=True):
        '''
        save model
        '''
        if not os.path.isdir(save_path):
            os.makedirs(save_path)
        if only_cls:
            torch.save(self.classifier, save_path + "/classifier" + ".pkl")
        else:
            torch.save(self.critic, save_path + "/critic" + ".pkl")
            torch.save(self.actor, save_path + "/actor" + ".pkl")

    def load_model(self, load_path="saved_model/1012_gru", only_cls=False):
        '''
        load model
        '''
        if os.path.isfile(load_path + "/classifier.pkl"):
            self.classifier = torch.load(load_path + "/classifier.pkl", map_location=self.device)
            self.cls_optimizer = Adam(self.classifier.parameters(), lr=self.cls_lr)

            if not only_cls:
                self.critic = torch.load(load_path + "/critic.pkl", map_location=self.device)
                self.actor = torch.load(load_path + "/actor.pkl", map_location=self.device)
                self.critic_optimizer = Adam(self.critic.parameters(), lr=self.q_lr)
                self.actor_optimizer = Adam(self.actor.parameters(), lr=self.a_lr)
        else:
            raise Exception("NO Classifier!")

