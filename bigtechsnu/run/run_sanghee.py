
import torch
from copy import deepcopy
from bidding_train_env.sanghee.Model import Model
import numpy as np
import pandas as pd
from bidding_train_env.sanghee.replay_buffer import ReplayBuffer
import ast
import sys
import os
import logging

np.set_printoptions(suppress=True, precision=4)
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] [%(name)s] [%(filename)s(%(lineno)d)] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

STATUS_DIM = 6
RESULT_DIM = 13
ACTION_DIM = 1
HIDDEN_DIM = [32, 8, 4]


def train_offline(data_path):
    train_data_path = "bidding_train_env/sanghee/data/"+data_path+"/training_data_all-rlData.csv"
    training_data = pd.read_csv(train_data_path)
    save_path="bidding_train_env/sanghee/saved_model/"+data_path
    os.makedirs(save_path, exist_ok=True)

    def safe_literal_eval(val):
        if pd.isna(val):
            return val
        try:
            return ast.literal_eval(val)
        except (ValueError, SyntaxError):
            print(ValueError)
            return val

    training_data["state"] = training_data["state"].apply(safe_literal_eval)
    training_data["result"] = training_data["result"].apply(safe_literal_eval)

    # Build replay buffer
    replay_buffer = ReplayBuffer()
    add_to_replay_buffer(replay_buffer, training_data)
    print("# Training data:",len(replay_buffer.memory))

    # Train model
    model = Model(dim_obs=STATUS_DIM, dim_result=RESULT_DIM, dim_actions=ACTION_DIM, dim_hidden=HIDDEN_DIM,\
                  cls_lr=1e-3, q_lr=1e-7, a_lr=1e-6 ) # 8 -> 1e-2, 48 -> 5e-3
    
    train_classifier(model, replay_buffer,step_num=60000,batch_size=32)
    model.save_model(save_path, only_cls=True)
    test_classifier(model, replay_buffer)

    # model.load_model(save_path, only_cls=True) # XXX for test
    # model.load_model(save_path, only_cls=False) # XXX for test

    # train_qa(model, replay_buffer, step_num=60000, trj_batch_size=16, sar_batch_size=64)
    # model.save_model(save_path, only_cls=False)

    # test_qa(model, replay_buffer)



        
def add_to_replay_buffer(replay_buffer, training_data):
    for row in training_data.itertuples():
        category, timestep, state, result, action, reward, done = row.advertiserCategoryIndex, row.timeStepIndex, row.state, row.result, row.action, row.reward_continuous, row.done

        replay_buffer.push(category, timestep, np.array(state), np.array(result), np.array([action]), np.array([reward]),
                               np.array([done]))

def train_classifier(model, buffer, step_num=10000, batch_size=4):
    for i in range(step_num):
        cats, trjs, _, _= buffer.sample_trj(batch_size)
        cls_loss = model.cls_step(cats, trjs)
        if i%1000==0:
            logger.info(f'Step: {i} Classifier loss {cls_loss}')

def train_qa(model, buffer, step_num=10000, trj_batch_size=16, sar_batch_size=64):
    device=model.device
    for i in range(step_num):
        states, results_48, actions, rewards, dones, epi_ids = buffer.sample_sar(trj_batch_size)

        hiddens, _ =model.classifier.gru(results_48.to(device)) # [batch, 48, hid]
        hiddens=hiddens.clone().detach().reshape(hiddens.size(0)*hiddens.size(1),hiddens.size(2))
        inc_idx=[]
        for b in range(len(epi_ids)-1):
            inc_idx.extend(list(range(b*48,b*48+(epi_ids[b+1]-epi_ids[b]))))
        hiddens=hiddens[inc_idx]
        # print("SIZE: ", len(epi_ids), hiddens.size(),states.size())
        q_loss, a_loss= model.rl_step(states.to(device), hiddens.to(device), actions.to(device), rewards.to(device), dones.to(device), sar_batch_size, mstep_num=(2*trj_batch_size*48)//sar_batch_size)

        if i%1000==0:
            logger.info(f'Step: {i} Q_loss {q_loss}, A_loss {a_loss}')
            test_qa(model,buffer)

            


def test_classifier(model, buffer):
    device=model.device
    cats, trjs, _, _= buffer.sample_trj(10)
    preds=model.classifier(trjs.to(device))

    bat, seq, res= trjs.size()
    trjs_flat=trjs.reshape(bat*seq, res)
    zero_ids=torch.all(trjs_flat==0, dim=1)
    cats=cats[~zero_ids]
    preds=preds[~zero_ids]

    _, cat_preds= torch.max(preds.cpu().data, 1)
    correct=(cats==cat_preds).sum().item()
    print("Classifier TEST:", correct,"/",len(cats),"=",round(correct/len(cats),5))

def test_qa(model, buffer):
    device=model.device
    states, results_48, actions, rewards, dones, epi_ids = buffer.sample_sar(1)
    xact_ids=(actions==999).squeeze()
    hiddens, _ =model.classifier.gru(results_48.to(device)) # [batch, 48, hid]
    hiddens=hiddens.clone().detach().reshape(hiddens.size(0)*hiddens.size(1),hiddens.size(2))
    inc_idx=[]
    for b in range(len(epi_ids)-1):
        inc_idx.extend(list(range(b*48,b*48+(epi_ids[b+1]-epi_ids[b]))))
    hiddens=hiddens[inc_idx]

    states, hiddens, actions=states[~xact_ids], hiddens[~xact_ids], actions[~xact_ids]
    

    pred_actions = model.actor(states.to(device), hiddens.to(device))
    actions = actions.cpu().detach().numpy()
    tem = np.mean(pred_actions.cpu().detach().numpy())
    # tem = np.concatenate((actions, pred_actions.cpu().detach().numpy()), axis=1)
    print("Mean Pred action:", tem)

if __name__ == '__main__':
    path=input("Data path:")
    train_offline(path)
        

