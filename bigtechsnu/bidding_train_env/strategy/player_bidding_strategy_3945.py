import pandas as pd
import os
import numpy as np

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy
from scipy.stats import lognorm

class Landscape:
    def __init__(self, len_list=3):
        self.len_list = len_list

        self.u_k = np.array([1.0,0.8,0.5])
        assert len(self.u_k) == self.len_list
        np_s = []
        
        self.mus, self.sigmas, self.scales = [-4.5286828604180736,-4.679841487761919 ,-4.781271343222324], \
            [ 0.5132828315465198, 0.5024009466419112,0.4719037346859861],\
        [0.010794885083489447, 0.00928048484090217, 0.008385331553518567]

        self.Phi_list = self.getPhi_FP(np.linspace(0.00001, 0.05, 10000))
        (self.f_list, self.F_list, self.f2_list, self.Phi_list) = self._get3dist(np.linspace(0.00001, 0.05, 10000))

    def _getPdfDrv(self, k, score):
        return np.exp(-(np.log(score) - self.mus[k]) ** 2 / (2 * self.sigmas[k] ** 2)) \
                / (-score * score * self.sigmas[k] * np.sqrt(2 * np.pi)) *\
               (1 + (np.log(score) - self.mus[k]) / self.sigmas[k] ** 2)

    def getWinRate(self, k, score):
        if k == 0:
            return lognorm.cdf(score, self.sigmas[k], scale=self.scales[k])
        return lognorm.cdf(score, self.sigmas[k], scale=self.scales[k]) \
            - lognorm.cdf(score, self.sigmas[k - 1], scale=self.scales[k - 1])

    def getWinRateDrv(self, k, score):
        if k == 0:
            return lognorm.pdf(score, self.sigmas[k], scale=self.scales[k])
        return (lognorm.pdf(score, self.sigmas[k], scale=self.scales[k])
                      - lognorm.pdf(score, self.sigmas[k - 1], scale=self.scales[k - 1]))

    def getPhi_FP(self, score):
        nume = 0
        deno = 0
        for k in range(self.len_list):
            nume += self.u_k[k] * self.getWinRate(k, score)
            deno += self.u_k[k] * self.getWinRateDrv(k, score)
        return nume / deno

    def _get3dist(self, score):
        F, f, f2 = 0, 0, 0
        for k in range(1, self.len_list):
            F += (self.u_k[k-1] - self.u_k[k]) * lognorm.cdf(score, self.sigmas[k-1], scale=self.scales[k-1])
            f += (self.u_k[k-1] - self.u_k[k]) * lognorm.pdf(score, self.sigmas[k-1], scale=self.scales[k-1])
            f2 += (self.u_k[k-1] - self.u_k[k]) * self._getPdfDrv(k-1, score)
        F += self.u_k[-1] * lognorm.cdf(score, self.sigmas[-1], scale=self.scales[-1])
        f += self.u_k[-1] * lognorm.pdf(score, self.sigmas[-1], scale=self.scales[-1])
        f2 += self.u_k[-1] * self._getPdfDrv(-1, score)
        return (f, F, f2, F / f)

    def getNewtonBid(self, val, r, lda):
        max_it = 0
        b = val
        b0 = b
        while True:
            if b * r >= 0.05:
                b0 = b * 0.5
            else:
                f = self.f_list[int(b * r / 0.05 * 10000)]
                F = self.F_list[int(b * r / 0.05 * 10000)]
                f2 = self.f2_list[int(b * r / 0.05 * 10000)]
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
        self.landscape=Landscape()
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
        if timeStepIndex==0:
            self.sum_pv, self.sum_cost, self.sum_conv=0, 0, 0
            
        else:
            self.sum_pv+=np.sum(np.array(historyImpressionResult[-1])[:,0]*np.array(historyPValueInfo[-1])[:,0])
            self.sum_cost+=np.sum(np.array(historyAuctionResult[-1])[:,2])
            self.sum_conv+=np.sum(np.array(historyImpressionResult[-1])[:,1])
            realcpa=self.sum_cost/self.sum_conv if self.sum_conv>0 else 0

        if timeStepIndex%8 ==0:
            bids=0.8*self.cpa*pValues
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
            bids=np.array(bids)
            pvs=np.array(pValues)
            bid_data=pd.DataFrame({'pValue':pvs, 'bid': bids})
            bid_data=bid_data.sort_values(by="pValue", ascending=False)
            
            final_bids=np.zeros_like(pValues)
            cut_idx=int(min(1,1.5/alpha)*len(pvs))
            final_bids[:cut_idx]=bid_data['bid'].to_numpy()[:cut_idx]
            # print(expcpa, self.cpa, self.sum_exp)
            
            zero_bids=bid_data.iloc[cut_idx:]
            if timeStepIndex>16:
                if self.sum_conv==0:
                    if self.sum_pv>0:
                        for i, (_, opp) in enumerate(zero_bids.iterrows()):
                            if opp['pValue']>0:
                                pv, c=opp['pValue'], opp['bid']
                                if c<self.sum_cost*(((self.sum_pv+pv)/self.sum_pv)**1.5-1):
                                    final_bids[cut_idx+i]=opp['bid']
                                else:
                                    print("STOP1", i, len(zero_bids))
                                    break
                            if i==len(zero_bids)-1: 
                                print("ALL1", len(zero_bids), (self.sum_cost)/(self.sum_pv), self.cpa )
                else:
                    curr_pv, curr_c = 0, 0

                    if realcpa> self.cpa:

                        for i, (_, opp) in enumerate(zero_bids.iterrows()):
                            if opp['pValue']>0:
                                pv, c=opp['pValue'], opp['bid']
                                curr_pv += pv
                                curr_c += c
                                if curr_c<self.sum_cost*(((self.sum_conv+curr_pv)/self.sum_conv)**1.5-1):
                                    final_bids[cut_idx+i]=opp['bid']

                                else:
                                    print("STOP2", i, len(zero_bids), realcpa, self.cpa)
                                    break
                            if i==len(zero_bids)-1: 
                                print("ALL2", len(zero_bids),(self.sum_cost+curr_c)/(self.sum_conv+curr_pv), realcpa, self.cpa )
                    else:
                        for i, (_, opp) in enumerate(zero_bids.iterrows()):
                            if opp['pValue']>0:
                                curr_pv+=opp['pValue']
                                curr_c+=0.9*opp['bid']
                                if (self.sum_cost+curr_c)/(self.sum_conv+curr_pv) <=self.cpa:
                                    final_bids[cut_idx+i]=opp['bid']
                                else:
                                    print("STOP3", i, len(zero_bids), realcpa, self.cpa)
                                    break
                            if i==len(zero_bids)-1: 
                                print("ALL3", len(zero_bids),(curr_c+self.sum_cost)/(curr_pv+self.sum_conv), realcpa, self.cpa )
                
            


            if final_bids.sum()>self.remaining_budget:
                cumbids=final_bids.cumsum()
                excess_idx=len(cumbids[cumbids<=self.remaining_budget])
                final_bids[excess_idx:]=0
            
            bid_data['fbids']=final_bids
            bid_data=bid_data.sort_index()

            bids=bid_data['fbids'].to_numpy()
            
            # print(round(sum_bid/(sum_pv*self.cpa),3),round(self.remaining_budget/self.budget,3))
        return bids
