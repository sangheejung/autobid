import time
import numpy as np
import os
import psutil
from bidding_train_env.sanghee.Model import Model
from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy
# from run.run_sanghee import STATUS_DIM, RESULT_DIM, HIDDEN_DIM, ACTION_DIM
import torch

STATUS_DIM, RESULT_DIM, HIDDEN_DIM, ACTION_DIM = 6,13,[32,8,4],1
saved_path="1016_gru copy"
class PlayerBiddingStrategy(BaseBiddingStrategy):
    """
    Simple Strategy example for bidding.
    """

    def __init__(self, budget=4000, name="PlayerStrategy", cpa=40, category=1):
        """
        Initialize the bidding Strategy.
        parameters:
            @budget: the advertiser's budget for a delivery period.
            @cpa: the CPA constraint of the advertiser.
            @category: the index of advertiser's industry category.

        """
        super().__init__(budget, name, cpa, category)

        file_name = os.path.dirname(os.path.realpath(__file__))
        dir_name = os.path.dirname(file_name)
        dir_name = os.path.dirname(dir_name)
        self.model_path = os.path.join(dir_name,"bidding_train_env/sanghee/saved_model",saved_path)

        self.model = Model(dim_obs=STATUS_DIM, dim_result=RESULT_DIM, dim_actions=ACTION_DIM, dim_hidden=HIDDEN_DIM,\
                  cls_lr=3e-3, q_lr=3e-7, a_lr=5e-6 ) 
        self.model.load_model(self.model_path)
        self.device=self.model.device
        
        self.h1, self.h2, self.h3=torch.zeros((1,HIDDEN_DIM[0]),dtype=torch.float32),torch.zeros((1,HIDDEN_DIM[1]),dtype=torch.float32),torch.zeros((1,HIDDEN_DIM[2]), dtype=torch.float32)
        self.cumcostvol, self.cuminvvol=0, 0
        self.currcost ,self.currconv=0, 0
        self.alpha=999
    


    def reset(self):
        """
        Reset remaining budget to initial state.
        """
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
         @historyBids: the advertiser's history bids for each opportunity.
         @historyAuctionResult: the history auction results for each opportunity.
         @historyImpressionResult: the history impression result for each opportunity.
         @historyLeastWinningCosts: the history least wining costs for each opportunity.

        return:
            Return the bids for all the opportunities in the delivery period.
        """

        if timeStepIndex==0:
            self.alpha=np.sqrt(np.log(8))
            self.h1, self.h2, self.h3=torch.zeros((1,HIDDEN_DIM[0]),dtype=torch.float32),torch.zeros((1,HIDDEN_DIM[1]),dtype=torch.float32),torch.zeros((1,HIDDEN_DIM[2]), dtype=torch.float32)
            self.cumcostvol, self.cuminvvol= 0, 0
            self.currcost ,self.currconv=0, 0


        else:
            currvol, currwins=len(historyPValueInfo[-1][:,0]), np.sum(historyAuctionResult[-1][:,0])
            instconv=np.sum(historyImpressionResult[-1][:, 1])
            self.currcost+=np.sum(historyAuctionResult[-1][:,2])
            self.currconv+=instconv
            self.currcpa=self.currcost/self.currconv if self.currconv>0 else 0
            self.cumcostvol+=np.sum(historyAuctionResult[-1][:,2])/currvol
            self.cuminvvol+=1/currvol
            slot_ids=[[],[],[],[]]
            exposed=historyImpressionResult[-1][:,0]
            for i, s in enumerate(historyAuctionResult[-1][:, 1]):
                if s==0:
                    slot_ids[0].append(i)
                if exposed[i]==1:
                    if s==1:
                        slot_ids[1].append(i)
                    elif s==2:
                        slot_ids[2].append(i)
                    elif s==3:
                        slot_ids[3].append(i)
            avgslot=(len(slot_ids[1])+0.8*len(slot_ids[2])+0.5*len(slot_ids[3]))/currvol
            pvmean, pvstd, psmean, pvstd=np.mean(historyPValueInfo[-1][:,0]), np.std(historyPValueInfo[-1][:,0]), np.mean(historyPValueInfo[-1][:,1]),np.std(historyPValueInfo[-1][:,1])
            winrate=currwins/currvol
            second_alp=[]
            instcpa=np.sum(historyAuctionResult[-1][:,2])/instconv if instconv>0 else 0
            for s in range(1,4):
                if len(slot_ids[s])>0:
                    second_alp.append((np.array(historyAuctionResult[-1][:,2])[slot_ids[s]]/(np.array(historyPValueInfo[-1][:,1])[slot_ids[s]]*self.cpa)).mean())
                else: second_alp.append(0)
            lost=[np.array(historyPValueInfo[-1][:,1])[slot_ids[0]], np.array(historyLeastWinningCost[-1])[slot_ids[0]]]
            lost_ids=np.where(lost[0]>0)
            lost=[lost[0][lost_ids], lost[1][lost_ids]]
            if len(lost_ids)==0: 
                lost_alp10, lost_alp30= 0, 0
            else:
                lost_alp=lost[1]/(lost[0]*self.cpa)
                lost_alp=np.sort(lost_alp)
                lost_alp10, lost_alp30 = lost_alp[int(len(lost_alp)*0.1)], lost_alp[int(len(lost)*0.3)] 
            
            # print(timeStepIndex, winrate, self.alpha)
            result=torch.tensor([[pvmean, pvstd, psmean, pvstd, instcpa/self.cpa, winrate, avgslot, currvol/100000,  second_alp[0], second_alp[1], second_alp[2],lost_alp10,lost_alp30]], dtype=torch.float32 )

            timeStepIndexNum = 48
            
            timeleft = (timeStepIndexNum - timeStepIndex) / timeStepIndexNum
            bgtleft = self.remaining_budget / self.budget if self.budget > 0 else 0
            spend_speed=self.cumcostvol/self.cuminvvol/self.budget
            absbgtleft=self.remaining_budget/30000

            status = torch.tensor([[
                timeleft, bgtleft, absbgtleft,
                self.currcpa/self.cpa, spend_speed, self.alpha
            ]], dtype=torch.float32)
            
            self.h1, self.h2, self.h3=self.model.classifier.gru.get_single_hiddens(result.to(self.device), [self.h1.to(self.device), self.h2.to(self.device), self.h3.to(self.device)])
            action=self.model.actor(status.to(self.device),self.h3.to(self.device)).detach().cpu().numpy()
            self.alpha+=np.clip(action[0,0],-0.3,0.3)
            print(action)

    
        return self.alpha*self.cpa * pValues
