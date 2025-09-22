import pandas as pd
import os
import numpy as np

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy
from scipy.stats import lognorm

class Landscape_quant:
    def __init__(self, budget, len_list=3):
        self.len_list = len_list
        self.quantiles=[   0.0,  938.1858214 , 1589.60139145, 2163.35734038, 3071.89528295, 999999]
        self.len_quant=len(self.quantiles)-1
        self.q=None
        self.setQ(budget)
        
        self.u_k = np.array([1.0,0.8,0.5])
        assert len(self.u_k) == self.len_list
        np_s = []
        self.mus = np.array([[-4.61736224, -4.57074314, -4.50827023, -4.47431439, -4.47016564],\
        [-4.79002829, -4.71334799, -4.65315436, -4.62937989, -4.61511133],\
        [-4.89482692, -4.819559  , -4.75040691, -4.73081724,-4.71376281]])
            
                             
        self.sigmas =np.array([[ 0.50489874,  0.49016842,  0.50917887,  0.50983988, 0.52166585],\
        [ 0.46735751,  0.49582669,  0.48468177,  0.50488225, 0.51365977],\
        [ 0.43381087,  0.45605262,  0.45142257,  0.48655373,0.48255233]])
    
        self.scales = np.array([[ 0.00987882,  0.01035027,  0.0110175 ,  0.01139803,0.01144542],\
        [ 0.00831222,  0.00897468,  0.00953149,  0.00976081,0.00990108],\
        [ 0.0074852 ,  0.00807035,  0.00864818,  0.00881926, 0.00897096]])

        self.Phi_list = self.getPhi_FP(np.linspace(0.00001, 0.05, 10000))
        (self.f_list, self.F_list, self.f2_list, self.Phi_list) = self._get3dist(np.linspace(0.00001, 0.05, 10000))
    
    def setQ(self, remaining_budget):
        for q in range(self.len_quant):
            if remaining_budget >= self.quantiles[q] and remaining_budget < self.quantiles[q+1]:
                self.q=q
                break
            
    
    def _getPdfDrv(self, k, q, score):
        return np.exp(-(np.log(score) - self.mus[k,q]) ** 2 / (2 * self.sigmas[k,q] ** 2)) \
                / (-score * score * self.sigmas[k,q] * np.sqrt(2 * np.pi)) *\
               (1 + (np.log(score) - self.mus[k,q]) / self.sigmas[k,q] ** 2)

    def getWinRate(self, k, q, score):
        if k == 0:
            return lognorm.cdf(score, self.sigmas[k,q], scale=self.scales[k,q])
        return lognorm.cdf(score, self.sigmas[k,q], scale=self.scales[k,q]) \
            - lognorm.cdf(score, self.sigmas[k - 1,q], scale=self.scales[k - 1,q])

    def getWinRateDrv(self, k, q, score):
        if k == 0:
            return lognorm.pdf(score, self.sigmas[k,q], scale=self.scales[k,q])
        return (lognorm.pdf(score, self.sigmas[k,q], scale=self.scales[k,q])
                      - lognorm.pdf(score, self.sigmas[k - 1,q], scale=self.scales[k - 1,q]))

    def getPhi_FP(self, score):
        nume = np.zeros((self.len_quant, len(score)))
        deno = np.zeros((self.len_quant, len(score)))
        for k in range(self.len_list):
            for q in range(self.len_quant):
                nume[q] += self.u_k[k] * self.getWinRate(k, q, score)
                deno[q] += self.u_k[k] * self.getWinRateDrv(k, q, score)
        return nume / deno

    def _get3dist(self, score):
        F, f, f2 = np.zeros((self.len_quant, len(score))), np.zeros((self.len_quant, len(score))), np.zeros((self.len_quant, len(score)))
        for k in range(1, self.len_list):
            for q in range(self.len_quant):
                F[q] += (self.u_k[k-1] - self.u_k[k]) * lognorm.cdf(score, self.sigmas[k-1,q], scale=self.scales[k-1,q])
                f[q] += (self.u_k[k-1] - self.u_k[k]) * lognorm.pdf(score, self.sigmas[k-1,q], scale=self.scales[k-1,q])
                f2[q] += (self.u_k[k-1] - self.u_k[k]) * self._getPdfDrv(k-1, q, score)
        
        for q in range(self.len_quant):
            F[q] += self.u_k[-1] * lognorm.cdf(score, self.sigmas[-1,q], scale=self.scales[-1,q])
            f[q] += self.u_k[-1] * lognorm.pdf(score, self.sigmas[-1,q], scale=self.scales[-1,q])
            f2[q] += self.u_k[-1] * self._getPdfDrv(-1, q, score)
        return (f, F, f2, F / f)

    def getNewtonBid(self, val, r, lda):
        max_it = 0
        b = val
        b0 = b
        while True:
            if b * r >= 0.05:
                b0 = b * 0.5
            else:
                f = self.f_list[self.q, int(b * r / 0.05 * 10000)]
                F = self.F_list[self.q, int(b * r / 0.05 * 10000)]
                f2 = self.f2_list[self.q, int(b * r / 0.05 * 10000)]
                nume = (val - b * lda) * r - lda * F / f
                deno = lda * r * (f2 * F / f ** 2 - 2)
                if deno == 0:
                    break
                b0 = b - nume / deno
                if b0 < 0:
                    b0 = b * 1.2
            if abs(b0 - b) < 0.00001 or max_it >= 100:
                break
            b = b0
            max_it += 1
        return (b0 + b) / 2, max_it
    
class PlayerBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """

    def __init__(self, budget=7000, name="NaiveBiddingStrategy", cpa=40, category=1):
        super().__init__(budget, name, cpa, category)
        file_name = os.path.dirname(os.path.realpath(__file__))
        dir_name = os.path.dirname(file_name)
        dir_name = os.path.dirname(dir_name)
        self.category = category
        self.landscape=Landscape_quant(self.budget)
        self.sum_pv, self.sum_cost, self.sum_conv=0, 0, 0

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
        self.landscape.setQ(self.remaining_budget)
        if timeStepIndex==0:
            self.sum_pv, self.sum_cost, self.sum_conv=0, 0, 0
            
        else:
            self.sum_pv+=np.sum(np.array(historyImpressionResult[-1])[:,0]*np.array(historyPValueInfo[-1])[:,0])
            self.sum_cost+=np.sum(np.array(historyAuctionResult[-1])[:,2])
            self.sum_conv+=np.sum(np.array(historyImpressionResult[-1])[:,1])
            realcpa=self.sum_cost/self.sum_conv if self.sum_conv>0 else 0

        if timeStepIndex%8 ==0:
            # if timeStepIndex==0: 
            bids=0.8*self.cpa*pValues
            # else:
            #     lwc=np.mean(historyLeastWinningCost[-1])
            #     bids=[]
            #     for pv in pValues:
            #         if pv==0:
            #             bids.append(0)
            #         else:
            #             bid=self.landscape.getNewtonBid(pv,1,1/(1.5*self.cpa))
            #             bids.append(bid[0])
            #     bids=np.array(bids)

        else:
            lwc=np.mean(historyLeastWinningCost[-1])
            pv_m=np.mean(pValues)
            
            alphas=0.1*np.array(range(5,21))
            b_diff=[]
            for alp in alphas:
                b=self.landscape.getNewtonBid(pv_m,lwc,1/(alp*self.cpa))[0]
                b_diff.append(abs(b-lwc))
            alpha= alphas[int(np.argmin(b_diff))]

            bids=[]
            for pv in pValues:
                if pv==0:
                    bids.append(0)
                else:
                    bid=self.landscape.getNewtonBid(pv,lwc,1/(alpha*self.cpa))
                    bids.append(bid[0])
            
            
            # bids=np.array(bids)
            # pvs=np.array(pValues)
            # bid_data=pd.DataFrame({'pValue':pvs})
            # bid_data=bid_data.sort_values(by="pValue", ascending=False)
            
            # final_bids=np.zeros_like(pValues)
            # ratio4 # from self.ratio csv
            # bid_ids=np.random.choice(3,int(len(pvs)*(1-ratio4)),probability) # probability from ratio 1 2 3

            # for slot in range(3):                    
            #     a1, b1 # 상희 given
            #     first_bid=(1+b1*cpa)/(a1+b1)*pvs[bid_ids==0]
            #     final_bids[bid_ids==0]=first_bid
            # bid_data['bid']=final_bids
            # bids=bid_data.sort_index()['bid'].to_numpy()



            portion=1.3/alpha

            cut_idx=int(min(1,portion)*len(pv))
            final_bids[:cut_idx]=bid_data['bid'].to_numpy()[:cut_idx]
            overbid=1.05

            if alpha<=1.3: final_bids*=overbid

            zero_bids=bid_data.iloc[cut_idx:]
            if timeStepIndex>16:
                if self.sum_conv==0:
                    final_bids*=overbid
                    if self.sum_pv>0:
                
                        for i, (_, opp) in enumerate(zero_bids.iterrows()):
                            if opp['pValue']>0:
                                pv, c=opp['pValue'],opp['bid']
                                if (c/pv+self.sum_cost)<1.5*self.cpa:
                                    final_bids[cut_idx+i]=overbid*opp['bid']
                                else:
                                    break
                            # if i==len(zero_bids)-1: 
                            #     print("ALL1", len(zero_bids), (self.sum_cost)/(self.sum_pv), self.cpa )
                    # pass
                else:

                    for i, (_, opp) in enumerate(zero_bids.iterrows()):
                        if opp['pValue']>0:
                            pv, c=opp['pValue'], opp['bid']

                            if (self.sum_cost+c/pv)/(self.sum_conv+1) <=1.2*self.cpa:
                                final_bids[cut_idx+i]=opp['bid']
                                

                        # if i==len(zero_bids)-1: 
                        #     print("ALL3",  len(zero_bids), realcpa, self.cpa )



            if final_bids.sum()>self.remaining_budget:
                cumbids=final_bids.cumsum()
                excess_idx=len(cumbids[cumbids<=self.remaining_budget])
                final_bids[excess_idx:]=0
            
            bid_data['fbids']=final_bids
            bid_data=bid_data.sort_index()

            bids=bid_data['fbids'].to_numpy()
            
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


