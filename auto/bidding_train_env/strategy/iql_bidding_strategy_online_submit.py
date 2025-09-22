import numpy as np
import torch
import pickle
from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy
import os
import pandas as pd
from bidding_train_env.baseline.iql.train_iql import STATE_DIM, add_to_replay_buffer, IQL, ReplayBuffer, train_model_steps
import ast
import re

saved_path="iql_0909_fix2"
saved_buffer='online.csv' # DELETE BEFORE SUBMIT!!!!!
base_itr, batch_size =200, 16
# dim_obs=STATE_DIM,V_lr=1e-6, critic_lr=1e-5, actor_lr=5e-3, expectile=0.7, temperature=3, tau=0.01

class IqlBiddingStrategy(BaseBiddingStrategy):
    """
    IQL Strategy
    """

    def __init__(self, budget=100, name="Iql-PlayerStrategy", cpa=2, category=1):
        super().__init__(budget, name, cpa, category)

        file_name = os.path.dirname(os.path.realpath(__file__))
        dir_name = os.path.dirname(file_name)
        dir_name = os.path.dirname(dir_name)
        self.model_path = os.path.join(dir_name,"saved_model",saved_path)
        dict_path = os.path.join(dir_name,"saved_model",saved_path,"normalize_dict.pkl")
        self.buffer_path = os.path.join(dir_name,"saved_model",saved_path,saved_buffer)
        
        
        # self.model = torch.jit.load(model_path)
        def add_comma(match):
            return match.group(0) + ','

        def safe_literal_eval(val):
            if pd.isna(val):
                return val
            try:
                val = re.sub(r'([0-9\.]+)', add_comma, val)
                return ast.literal_eval(val)
            except (ValueError, SyntaxError):
                print(ValueError)
                return val
        
        with open(os.path.join(self.model_path,"normalize_reward.txt")) as f:
            mm=f.readline().split(",")
            self.rewmin, self.rewmax=float(mm[0]), float(mm[1])

        self.online_buffer=ReplayBuffer()
        if os.path.isfile(self.buffer_path):
            buffer_df=pd.read_csv(self.buffer_path)
            buffer_df['state']=buffer_df['state'].apply(safe_literal_eval)
            buffer_df['action']=buffer_df['action'].apply(ast.literal_eval).apply(np.squeeze)
            buffer_df['reward']=buffer_df['reward'].apply(ast.literal_eval).apply(np.squeeze)
            buffer_df['next_state']=buffer_df['next_state'].apply(safe_literal_eval)
            buffer_df['done']=buffer_df['done'].apply(ast.literal_eval).apply(np.squeeze)
            # print(buffer_df['state'].head(),buffer_df['action'].head())
            add_to_replay_buffer(self.online_buffer,buffer_df,is_normalize=False)

        self.model=IQL(dim_obs=STATE_DIM,V_lr=1e-6, critic_lr=1e-5, actor_lr=1e-3, expectile=0.7, temperature=3, tau=0.01)
        self.device=self.model.device
        self.model.load_net(self.model_path)
        self.base_itr, self.batch_size= base_itr,batch_size

        with open(dict_path, 'rb') as file:
            self.normalize_dict = pickle.load(file)
        
        self.cum_cost=0
        self.cum_conv=0
        self.before_sa=None

    def reset(self):
        self.remaining_budget = self.budget

    def bidding(self, timeStepIndex, pValues, pValueSigmas, historyPValueInfo, historyBid,
                historyAuctionResult, historyImpressionResult, historyLeastWinningCost):
        """
        Bids for all the opportunities in a delivery period

        parameters:
         @timeStepIndex: the index of the current decision time step.
         @pValues: the conversion action probability.
         @pValueSigmas: the prediction probability uncertainty.
         @historyPValueInfo: the history predicted value and uncertainty for each opportunity.
         @historyBid: the advertiser's history bids for each opportunity.
         @historyAuctionResult: the history auction results for each opportunity.
         @historyImpressionResult: the history impression result for each opportunity.
         @historyLeastWinningCosts: the history least wining costs for each opportunity.

        return:
            Return the bids for all the opportunities in the delivery period.
        """
        time_left = (48 - timeStepIndex) / 48
        budget_left = self.remaining_budget / self.budget if self.budget > 0 else 0
        history_xi = [result[:, 0] for result in historyAuctionResult]
        history_pValue = [result[:, 0] for result in historyPValueInfo]
        history_conversion = [result[:, 1] for result in historyImpressionResult]
        history_cost = [result[:, 2] for result in historyAuctionResult]
        history_exposed=[result[:, 0] for result in historyImpressionResult]

        historical_xi_mean = np.mean([np.mean(xi) for xi in history_xi]) if history_xi else 0

        historical_conversion_mean = np.mean(
            [np.mean(reward) for reward in history_conversion]) if history_conversion else 0

        historical_LeastWinningCost_mean = np.mean(
            [np.mean(price) for price in historyLeastWinningCost]) if historyLeastWinningCost else 0

        historical_pValues_mean = np.mean([np.mean(value) for value in history_pValue]) if history_pValue else 0

        historical_bid_mean = np.mean([np.mean(bid) for bid in historyBid]) if historyBid else 0

        def mean_of_last_n_elements(history, n, timestep):
            last_three_data = history[max(0, timestep - n):timestep]
            if len(last_three_data) == 0:
                return 0
            else:
                return np.mean([np.mean(data) for data in last_three_data])

        last_three_xi_mean = mean_of_last_n_elements(history_xi, 3,timeStepIndex)
        last_three_conversion_mean = mean_of_last_n_elements(history_conversion, 3,timeStepIndex)
        last_three_LeastWinningCost_mean = mean_of_last_n_elements(historyLeastWinningCost, 3,timeStepIndex)
        last_three_pValues_mean = mean_of_last_n_elements(history_pValue, 3,timeStepIndex)
        last_three_bid_mean = mean_of_last_n_elements(historyBid, 3,timeStepIndex)

        current_pValues_mean = np.mean(pValues)
        current_pv_num = len(pValues)

        historical_pv_num_total = sum(len(bids) for bids in historyBid) if historyBid else 0
        # last_three_ticks = slice(max(0, timeStepIndex - 3), timeStepIndex)
        last_three_pv_num_total = sum(
            [len(historyBid[i]) for i in range(max(0, timeStepIndex - 3), timeStepIndex)]) if historyBid else 0

        test_state = np.array([
            time_left, budget_left, historical_bid_mean, last_three_bid_mean,
            historical_LeastWinningCost_mean, historical_pValues_mean, historical_conversion_mean,
            historical_xi_mean, last_three_LeastWinningCost_mean, last_three_pValues_mean,
            last_three_conversion_mean, last_three_xi_mean,
            current_pValues_mean, current_pv_num, last_three_pv_num_total,
            historical_pv_num_total
        ])
        
        def normalize(value, min_value, max_value):
            return (value - min_value) / (max_value - min_value) if max_value > min_value else 0

        for key, value in self.normalize_dict.items():
            test_state[key] = normalize(test_state[key], value["min"], value["max"])
        
        next_state=test_state.copy()
        test_state = torch.tensor(test_state, dtype=torch.float)


        if self.before_sa:
            last_cost=np.sum(history_cost[-1]) if history_cost else 0
            last_conv=np.sum(history_conversion[-1]) if history_conversion else 0
            self.cum_cost+=last_cost
            self.cum_conv+=last_conv

            if self.cum_conv>0 and history_exposed and history_pValue:
                penalty=min((self.cum_cost/self.cum_conv)**2,1)
                reward=penalty*((np.array(history_exposed[-1])*np.array(history_pValue[-1])).sum())
            else:
                reward=0
            reward=normalize(reward,self.rewmin,self.rewmax)
            done= int(self.remaining_budget<0.1)
            if done:
                next_state=np.zeros_like(self.before_sa[0])
            self.online_buffer.push(self.before_sa[0],self.before_sa[1],[reward],next_state,[done] )
        
        if len(self.online_buffer)>=self.batch_size and (timeStepIndex%4==0):
            itrs=self.base_itr*min(50,len(self.online_buffer)//self.batch_size)
            train_model_steps(self.model,self.online_buffer,itrs,self.batch_size)
            # print(timeStepIndex, end= "  ")
        
        alpha = self.model(test_state.to(self.device))
        alpha = alpha.cpu().numpy()
        self.before_sa=[next_state,alpha.copy()]
        if timeStepIndex==47 or timeStepIndex==24:
            self.model.save_net(self.model_path)
            self.online_buffer.save_buffer(self.buffer_path)
            # print("===>", end=" ")


        bids = alpha * pValues

        return bids
