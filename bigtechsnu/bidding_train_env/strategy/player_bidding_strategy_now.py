import pandas as pd
import os
import numpy as np

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy
from scipy.stats import lognorm


class PlayerBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """

    def __init__(self, budget=7000, name="NaiveBiddingStrategy", cpa=40, category=1):
        super().__init__(budget, name, cpa, category)
        file_name = os.path.dirname(os.path.realpath(__file__))
        dir_name = os.path.dirname(file_name)
        dir_name = os.path.dirname(dir_name)

        self.solution=pd.read_csv(dir_name+"/bidding_train_env/strategy/solution1420.csv")
        unique=self.solution[['advertiserNumber','budget','CPAConstraint']][:48]
        unique['buddiff']=np.abs(unique['budget']-self.budget)
        unique['cpadiff']=np.abs(unique['CPAConstraint']-self.cpa)

        candidates=unique[unique.index.isin(unique.sort_values(by='buddiff')[:10].index)]
        final=candidates.sort_values(by="cpadiff")
        final=final[final.cpadiff==final.cpadiff.min()]
        final=final.sort_values(by="buddiff").iloc[0]
        adv_sim=final.advertiserNumber
        self.alpha, self.beta= self.solution[self.solution.advertiserNumber==adv_sim].alpha.mean(),self.solution[self.solution.advertiserNumber==adv_sim].beta.mean()
        # print("PARAMS:", self.alpha, self.beta)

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
        bids=1/(self.alpha+self.beta)*pValues + self.beta/(self.alpha+self.beta)*self.cpa*pValues

        return bids
    

      
# zero_bids=bid_data.iloc[cut_idx:]
# if timeStepIndex>12:
#     if self.sum_conv==0:
#     #     if self.sum_pv>0:
    
#     #         for i, (_, opp) in enumerate(zero_bids.iterrows()):
#     #             if opp['pValue']>0:
#     #                 pv, c=opp['pValue'], opp['bid']
#     #                 if c<self.sum_cost*(((self.sum_pv+pv)/self.sum_pv)**1.5-1):
#     #                     final_bids[cut_idx+i]=opp['bid']
#     #                 else:
#     #                     # print("STOP1", i, len(zero_bids))
#     #                     break
#     #             # if i==len(zero_bids)-1: 
#     #             #     print("ALL1", len(zero_bids), (self.sum_cost)/(self.sum_pv), self.cpa )
#         pass
#     else:
#         curr_pv, curr_c = 0, 0

#         if realcpa> self.cpa:
        
#             # for i, (_, opp) in enumerate(zero_bids.iterrows()):
#             #     if opp['pValue']>0:
#             #         pv, c=opp['pValue'], opp['bid']
#             #         curr_pv += pv
#             #         curr_c += c
#             #         if curr_c<self.sum_cost*(((self.sum_conv+curr_pv)/self.sum_conv)**1.5-1):
#             #             final_bids[cut_idx+i]=opp['bid']

#             #         else:
#             #             # print("STOP2", i, len(zero_bids), realcpa, self.cpa)
#             #             break
#                 # if i==len(zero_bids)-1: 
#                 #     print("ALL2", len(zero_bids),len(idx), realcpa, self.cpa )
#             pass
#         else:
#             for i, (_, opp) in enumerate(zero_bids.iterrows()):
#                 if opp['pValue']>0:
#                     curr_pv+=opp['pValue']
#                     curr_c+=opp['bid']
#                     if (self.sum_cost+curr_c)/(self.sum_conv+curr_pv) <=self.cpa:
#                         final_bids[cut_idx+i]=opp['bid']
#                     else:
#                         # print("STOP3", i, len(zero_bids), realcpa, self.cpa)
#                         break
#                 # if i==len(zero_bids)-1: 
#                 #     print("ALL3", len(zero_bids),(curr_c+self.sum_cost)/(curr_pv+self.sum_conv), realcpa, self.cpa )


