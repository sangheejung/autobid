import numpy as np
import logging
from bidding_train_env.common.utils import normalize_state, normalize_reward, save_normalize_dict, save_rew_minmax
from bidding_train_env.baseline.iql.replay_buffer import ReplayBuffer
from bidding_train_env.baseline.iql.iql import IQL
import sys
import pandas as pd
import ast
import os

np.set_printoptions(suppress=True, precision=4)
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] [%(name)s] [%(filename)s(%(lineno)d)] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

STATE_DIM = 18


def train_iql_model(path):
    """
    Train the IQL model.
    """
    train_data_path = "./data/traffic/"+path+"/training_data_all-rlData.csv"
    training_data = pd.read_csv(train_data_path)
    save_path="saved_model/iql_"+path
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
    training_data["next_state"] = training_data["next_state"].apply(safe_literal_eval)
    is_normalize = True


        
    if is_normalize:
        normalize_dic = normalize_state(training_data, STATE_DIM, normalize_indices=[15, 16, 17])
        save_normalize_dict(normalize_dic, save_path)

        # select use continuous reward
        save_rew_minmax(training_data["reward"],save_path)
        training_data['reward'] = normalize_reward(training_data, "reward_continuous")
        # select use sparse reward
        # training_data['reward'] = normalize_reward(training_data, "reward")
        

    # Build replay buffer
    replay_buffer = ReplayBuffer()
    add_to_replay_buffer(replay_buffer, training_data, is_normalize)
    print("# Training data:",len(replay_buffer.memory))

    # Train model
    model = IQL(dim_obs=STATE_DIM,V_lr=1e-7, critic_lr=1e-6, actor_lr=5e-4, expectile=0.7, temperature=3, tau=0.01 )
    train_model_steps(model, replay_buffer,step_num=30000,batch_size=64)

    # Save model
    model.save_jit(save_path)
    model.save_net(save_path)

    # Test trained model
    test_trained_model(model, replay_buffer)


def add_to_replay_buffer(replay_buffer, training_data, is_normalize):
    for row in training_data.itertuples():
        state, action, reward, next_state, done = row.state if not is_normalize else row.normalize_state, row.action, row.reward if not is_normalize else row.normalize_reward, row.next_state if not is_normalize else row.normalize_nextstate, row.done
        # ! 去掉了所有的done==1的数据
        if done != 1:
            replay_buffer.push(np.array(state), np.array([action]), np.array([reward]), np.array(next_state),
                               np.array([done]))
        else:
            replay_buffer.push(np.array(state), np.array([action]), np.array([reward]), np.zeros_like(state),
                               np.array([done]))


def train_model_steps(model, replay_buffer, step_num=20000, batch_size=100):
    device=model.device
    for i in range(step_num):
        states, actions, rewards, next_states, terminals = replay_buffer.sample(batch_size)
        q_loss, v_loss, a_loss = model.step(states.to(device), actions.to(device), rewards.to(device), next_states.to(device), terminals.to(device))
        # if i%1000==0:
            # logger.info(f'Step: {i} Q_loss: {q_loss} V_loss: {v_loss} A_loss: {a_loss}')


def test_trained_model(model, replay_buffer):
    states, actions, rewards, next_states, terminals = replay_buffer.sample(100)
    pred_actions = model.take_actions(states.to(model.device))
    actions = actions.cpu().detach().numpy()
    tem = np.concatenate((actions, pred_actions), axis=1)
    print("action VS pred action:", tem)


def run_iql(path):
    print(sys.path)
    """
    Run IQL model training and evaluation.
    """
    train_iql_model(path)


if __name__ == '__main__':
    path=input("Data path:")
    run_iql(path)
