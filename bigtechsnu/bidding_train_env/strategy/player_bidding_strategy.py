import pandas as pd
import os
import numpy as np

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy
from scipy.stats import lognorm


class PlayerBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """

    def __init__(self, budget=7000, name="NaiveBiddingStrategy", cpa=100, category=1):
        super().__init__(budget, name, cpa, category)
        file_name = os.path.dirname(os.path.realpath(__file__))
        dir_name = os.path.dirname(file_name)
        dir_name = os.path.dirname(dir_name)
        self.ratio_data=pd.read_csv(dir_name+"/bidding_train_env/strategy/ratio-all.csv").sort_values(by="pvmean")
        self.solution1=pd.read_csv(dir_name+"/bidding_train_env/strategy/solution1-all.csv")
        self.solution3=pd.read_csv(dir_name+"/bidding_train_env/strategy/solution3-all.csv")
        
        a1, b1=self.getab(self.solution1)
        a3, b3=self.getab(self.solution3)
        self.ab=[[a1,b1], [0,0],[a3,b3]]

        print("PARAMS:",  (1 + self.ab[0][1] * self.cpa) / ( self.ab[0][0]+ self.ab[0][1]), (1 + self.ab[2][1] * self.cpa) / ( self.ab[2][0]+ self.ab[2][1]))
    
    def getab(self, sol):
        unique=sol.groupby(by="advertiserNumber").agg({"budget":"mean", "CPAConstraint":"mean", "category":"mean", "alpha":"mean", "beta":"mean"})
        unique['buddiff']=np.abs(unique['budget']-self.budget)
        unique['cpadiff']=np.abs(unique['CPAConstraint']-self.cpa)

        candidates=unique[unique.index.isin(unique.sort_values(by='buddiff').iloc[:10].index)]
        final=candidates.sort_values(by="cpadiff")
        final=final[final.cpadiff==final.cpadiff.min()]
        final=final.sort_values(by="buddiff")
        final=final[final.buddiff==final.buddiff.min()]
        if len(final)>1:
            final_cat=final[final.category==self.category]
            if len(final_cat)==0:
                alpha, beta= final.alpha.mean(), final.beta.mean()
            else:
                alpha, beta=final_cat.alpha.mean(), final_cat.beta.mean()
        else:
            alpha, beta=final.alpha.mean(), final.beta.mean()

        return alpha,beta
    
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

        pvs = np.array(pValues)
        pvmean = np.mean(pvs)
        bid_data = pd.DataFrame({'pValue': pvs})
        bid_data = bid_data.sort_values(by="pValue", ascending=False)
        
        # Find the closest value in ratio_data's pvmean column with pvmean variable and get the whole row
        closest_row = self.ratio_data.iloc[(self.ratio_data['pvmean'] - pvmean).abs().argsort()[:5]]
        
        ratio1 = closest_row['slot1'].mean()
        ratio2 = closest_row['slot2'].mean()
        ratio3 = closest_row['slot3'].mean()
        ratio4 = closest_row['slot4'].mean()
        bid_rate=1-ratio4
        if ratio4<0.97:
            bid_rate*=3
            bid_rate=min(1,bid_rate)
            print(timeStepIndex, (ratio1, ratio2 ,ratio3, ratio4))
        else:
            return np.zeros_like(pValues)

        final_bids = np.zeros_like(pValues)
        
        # Calculate probabilities for each ratio
        total_ratio = ratio1 + ratio2 + ratio3
        probabilities = [ratio1 / total_ratio, ratio2 / total_ratio, ratio3 / total_ratio]
        
        bid_ids = np.random.choice(3, int(len(pvs) * bid_rate), p=probabilities)
        trunc_bids=np.zeros(int(len(pvs) * bid_rate))
        
        for slot in range(3):
            mask = bid_ids == slot
            
            if slot==0 or slot== 2:

                first_bid = 1.2*(1 + self.ab[slot][1] * self.cpa) / ( self.ab[slot][0]+ self.ab[slot][1]) * (bid_data.iloc[:int(len(pvs) * bid_rate)]['pValue'].to_numpy())[mask]
            else:
                first_bid= 1.2*1.1*((1 + self.ab[2][1] * self.cpa) / ( self.ab[2][0]+ self.ab[2][1]) * (bid_data.iloc[:int(len(pvs) * bid_rate)]['pValue'].to_numpy())[mask])
            trunc_bids[mask] = first_bid
        final_bids[:int(len(pvs) * bid_rate)]=trunc_bids
        bid_data['bid'] = final_bids
        bids = bid_data.sort_index()['bid'].to_numpy()
        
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


