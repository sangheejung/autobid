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
        
        self.mus, self.sigmas, self.scales =[-4.5286828604180736,-4.679841487761919 ,-4.781271343222324], \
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

    def __init__(self, budget=3000, name="NaiveBiddingStrategy", cpa=100, category=1):
        super().__init__(budget, name, cpa, category)
        file_name = os.path.dirname(os.path.realpath(__file__))
        dir_name = os.path.dirname(file_name)
        dir_name = os.path.dirname(dir_name)
        self.category = category
        self.landscape=Landscape()
        self.budget_before = budget
        self.lda = 1/(self.cpa)

    def reset(self):
        self.remaining_budget = self.budget

    def solve_lambda(self, exp_cost, cost, timeStepIndex):
        
        update = 0.5 ** (timeStepIndex)
        if exp_cost > cost:
            self.lda -= update / (self.cpa) 
        else:
            self.lda += update / (self.cpa) 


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

        if timeStepIndex%8 ==0:
            bids=0.8*self.cpa*pValues
        else:
            lwc=np.mean(historyLeastWinningCost[-1])
            pv_m=np.mean(pValues)
            
            alphas=0.1*np.array(range(5,21))
            b_diff=[]
            for alp in alphas:
                b=self.landscape.getNewtonBid(pv_m,lwc, alp*self.lda)[0]
                b_diff.append(abs(b-lwc))
            alpha= alphas[max(int(np.argmin(b_diff))-1,0)]

            bids=[]
            for pv in pValues:
                if pv==0:
                    bids.append(0)
                else:
                    bid=self.landscape.getNewtonBid(pv,lwc, alp*self.lda)
                    bids.append(bid[0])
            bids=np.array(bids)
            pvs=np.array(pValues)
            bid_data=pd.DataFrame({'pValue':pvs, 'bid': bids})
            bid_data=bid_data.sort_values(by="pValue", ascending=False)
            
            final_bids=np.zeros_like(pValues)
            cut_idx=int(min(1,1.4/alpha)*len(pvs))
            final_bids[:cut_idx]=bid_data['bid'].to_numpy()[:cut_idx]
            bid_data['fbids']=final_bids
            bid_data=bid_data.sort_index()

            bids=bid_data['fbids'].to_numpy()            
            
            _, winProb, _, _ = self.landscape._get3dist(historyBid[timeStepIndex-1] * historyLeastWinningCost[timeStepIndex-1])
            expected_bid_cost = 0.9 * np.sum(historyBid[timeStepIndex-1] * winProb)
            print(self.lda)
            self.solve_lambda(expected_bid_cost, self.budget_before-self.remaining_budget, timeStepIndex)    

    
        self.budget_before = self.remaining_budget
        return bids